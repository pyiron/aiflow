"""The node library the assistant composes workflows from — whichever it is.

``aiflow.ai`` does not depend on any particular node library.  A library is
described by a :class:`NodeLibrary`: where its source tree is, what it is
imported as, and optionally a guide and a few words for the prompts.  It is
found by :func:`resolve_library`, from

1. an explicit directory (the GUI passes the widget's ``nodes_path``), or
2. a plugin registered under the :data:`ENTRY_POINT_GROUP` entry point, e.g.
   in a plugin's ``pyproject.toml``::

       [project.entry-points."aiflow.node_libraries"]
       my_nodes = "my_plugin.library:library"

   where ``library`` is a :class:`NodeLibrary` or a zero-argument callable
   returning one (or ``None`` when the library is not installed).

With neither, the assistant still works — it writes every node itself.

The library is never imported to describe it: :func:`build_node_index` parses
its sources with :mod:`ast`, so a heavy or partly broken library costs nothing
until a workflow actually uses one of its nodes.
"""

from __future__ import annotations

import ast
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

#: Entry-point group under which node-library plugins register themselves.
ENTRY_POINT_GROUP = "aiflow.node_libraries"

#: The group's name before pyiron_ai became aiflow.ai; still read so that plugins
#: registered under it keep working.  legacy core shim: drop with the shim.
LEGACY_ENTRY_POINT_GROUP = "pyiron_ai.node_libraries"

#: Directories never worth indexing, in any library.
DEFAULT_EXCLUDE = ("__pycache__", ".git", ".ipynb_checkpoints", "tests")


@dataclass(frozen=True)
class NodeLibrary:
    """Everything the assistant needs to know about one node library.

    Attributes
    ----------
    name :
        Import name of the package, e.g. ``"my_nodes"``.
    root :
        Its source directory (the package directory itself).
    description :
        A few words on what the library covers, for the prompts.
    guide :
        A library-specific guide handed to the agent next to the aiflow guide.
    example_import :
        One import line shown in ``NODE_INDEX.md``; derived from the first
        indexed node when empty.
    exclude :
        Directory or file names under *root* left out of the index, on top of
        :data:`DEFAULT_EXCLUDE`.
    writable :
        Whether the assistant may append new nodes to the library.
    """

    name: str
    root: Path
    description: str = ""
    guide: Optional[Path] = None
    example_import: str = ""
    exclude: tuple[str, ...] = ()
    writable: bool = True

    def __post_init__(self):
        object.__setattr__(self, "root", Path(self.root))
        if self.guide is not None:
            object.__setattr__(self, "guide", Path(self.guide))
        object.__setattr__(self, "exclude", tuple(self.exclude))

    def index(self) -> str:
        """:func:`build_node_index` for this library."""
        return build_node_index(
            self.root,
            exclude=self.exclude,
            example_import=self.example_import,
            name=self.name,
        )

    def write_index(self, workdir: str | Path) -> Path:
        """Drop :meth:`index` into *workdir* as :data:`NODE_INDEX_NAME`."""
        return write_node_index(
            self.root,
            workdir,
            exclude=self.exclude,
            example_import=self.example_import,
            name=self.name,
        )


def registered_libraries() -> list[NodeLibrary]:
    """The libraries installed plugins provide, in entry-point order.

    A plugin that fails to load, or reports its library as not installed, is
    skipped: a broken plugin must not take the assistant down with it.
    """
    from importlib.metadata import entry_points

    libraries: list[NodeLibrary] = []
    eps = [
        *entry_points(group=ENTRY_POINT_GROUP),
        *entry_points(group=LEGACY_ENTRY_POINT_GROUP),
    ]
    for ep in eps:
        try:
            obj = ep.load()
            library = obj if isinstance(obj, NodeLibrary) else obj()
        except Exception:
            continue
        if isinstance(library, NodeLibrary) and library.root.is_dir():
            libraries.append(library)
    return libraries


def resolve_library(nodes_path: str | Path | None = None) -> Optional[NodeLibrary]:
    """The node library to work with, or ``None`` when there is none.

    An existing *nodes_path* directory wins.  If a registered plugin describes
    that same directory its richer description is used, otherwise a plain one
    is built from the directory.  Without a usable *nodes_path* the first
    registered plugin is used.
    """
    libraries = registered_libraries()
    if nodes_path:
        root = Path(nodes_path).expanduser()
        if root.is_dir():
            root = root.resolve()
            for library in libraries:
                if library.root.resolve() == root:
                    return library
            return NodeLibrary(name=root.name, root=root)
    return libraries[0] if libraries else None


# --------------------------------------------------------------------------- #
#  Node index — the library as one readable page                               #
# --------------------------------------------------------------------------- #

#: Filename of the generated catalogue, dropped into the agent's working
#: directory so it is readable without an extra ``--add-dir``.
NODE_INDEX_NAME = "NODE_INDEX.md"

#: Decorators that mark a callable as a node.  Same set the GUI's tree view
#: recognises, plus ``group_node``.
NODE_DECORATORS = (
    "as_function_node",
    "as_macro_node",
    "as_inp_dataclass_node",
    "as_out_dataclass_node",
    "group_node",
)

#: Rendered indices.  Building one parses every file of the library, and an
#: agent run asks for it once per turn.
_NODE_INDEX_CACHE: dict[tuple, str] = {}


def _decorator_name(deco: ast.expr) -> str:
    """``@as_function_node`` / ``@as_function_node("x")`` / ``@mod.deco`` → name."""
    if isinstance(deco, ast.Call):
        deco = deco.func
    if isinstance(deco, ast.Attribute):
        return deco.attr
    if isinstance(deco, ast.Name):
        return deco.id
    return ""


def _decorator_labels(deco: ast.expr) -> list[str]:
    """Output labels named in the decorator call, e.g. ``@as_function_node("a", "b")``."""
    if not isinstance(deco, ast.Call):
        return []
    labels: list[str] = []
    for arg in deco.args:
        if isinstance(arg, ast.Constant) and isinstance(arg.value, str):
            labels.append(arg.value)
        elif isinstance(arg, (ast.List, ast.Tuple)):
            labels += [
                e.value
                for e in arg.elts
                if isinstance(e, ast.Constant) and isinstance(e.value, str)
            ]
    return labels


def _return_labels(func: ast.AST) -> list[str]:
    """Output port names inferred from the ``return`` statement, as aiflow does.

    ``return a, b`` → ``["a", "b"]``; anything that is not a plain identifier is
    reported as ``?`` so the index never claims a name the engine would reject.
    """
    # Walk only the function's own body: a nested helper's ``return`` is not
    # the node's output and would otherwise win as the "last" return.
    returns: list[ast.Return] = []
    stack = list(getattr(func, "body", []))
    while stack:
        node = stack.pop(0)
        if isinstance(
            node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda, ast.ClassDef)
        ):
            continue
        if isinstance(node, ast.Return) and node.value:
            returns.append(node)
        stack.extend(ast.iter_child_nodes(node))
    if not returns:
        return []
    value = returns[-1].value
    elements = value.elts if isinstance(value, ast.Tuple) else [value]
    return [e.id if isinstance(e, ast.Name) else "?" for e in elements]


#: A handful of nodes annotate a port with a 20-option ``Literal``, which would
#: otherwise dominate the index.  Keep the first few options and elide the rest.
_LONG_LITERAL = re.compile(r"Literal\[([^\]]{40,})\]")


def _shorten_signature(signature: str, max_len: int = 240) -> str:
    """Keep an index line readable without hiding the ports that matter."""
    signature = _LONG_LITERAL.sub(
        lambda m: "Literal[" + ", ".join(m.group(1).split(", ")[:3]) + ", …]",
        signature,
    )
    return signature if len(signature) <= max_len else signature[: max_len - 1] + "…"


def _first_doc_line(node: ast.AST, max_len: int = 100) -> str:
    """First non-empty line of the docstring, squeezed onto one line."""
    doc = ast.get_docstring(node) or ""
    for line in doc.splitlines():
        line = line.strip()
        if line:
            return line if len(line) <= max_len else line[: max_len - 1] + "…"
    return ""


def _module_nodes(path: Path) -> list[str]:
    """One index line per node defined in *path*; ``[]`` if it holds none."""
    try:
        tree = ast.parse(path.read_text(encoding="utf-8", errors="replace"))
    except (SyntaxError, OSError):
        return []

    lines = []
    for item in tree.body:  # top level only — nodes never nest
        if not isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            continue
        for deco in item.decorator_list:
            name = _decorator_name(deco)
            if name not in NODE_DECORATORS:
                continue
            if isinstance(item, ast.ClassDef):
                signature, outputs = "", []
            else:
                signature = _shorten_signature(ast.unparse(item.args))
                outputs = _decorator_labels(deco) or _return_labels(item)
            kind = " [group]" if name == "group_node" else ""
            if isinstance(item, ast.ClassDef):
                kind = " [dataclass]"
            out = f" -> {', '.join(outputs)}" if outputs else ""
            doc = _first_doc_line(item)
            lines.append(
                f"- `{item.name}({signature})`{out}{kind}"
                + (f" — {doc}" if doc else "")
            )
            break  # one decorator is enough
    return lines


def build_node_index(
    lib_dir: str | Path,
    exclude: tuple[str, ...] = (),
    example_import: str = "",
    name: str = "",
) -> str:
    """Render every node in *lib_dir* as a single markdown page.

    Parsing is pure :mod:`ast`: nothing in the library is imported, so a module
    whose third-party dependency drifted (or is not installed at all) still
    contributes its nodes instead of taking the index down with it.

    The page exists because the alternative — telling the agent to ``Grep`` a
    large library tree — is what made agents run out of wall clock before they
    wrote anything.

    Parameters
    ----------
    exclude :
        Directory or file names left out, on top of :data:`DEFAULT_EXCLUDE`.
    example_import :
        The import line shown as an example; derived from the first node found
        when empty.
    name :
        Import name of the package; the directory name when empty.
    """
    lib_dir = Path(lib_dir).resolve()
    skip = set(DEFAULT_EXCLUDE) | set(exclude)
    files = [
        path
        for path in sorted(lib_dir.rglob("*.py"))
        if path.name != "__init__.py"
        and not any(p in skip for p in path.relative_to(lib_dir).parts)
    ]
    # Keyed on the newest file as well, so a node written into the library
    # (``create_node_in_library``) shows up in the very next index.
    try:
        newest = max((f.stat().st_mtime_ns for f in files), default=0)
    except OSError:
        newest = -1
    key = (str(lib_dir), tuple(sorted(skip)), example_import, name, len(files), newest)
    if key in _NODE_INDEX_CACHE:
        return _NODE_INDEX_CACHE[key]

    package = name or lib_dir.name
    sections: list[tuple[str, list[str]]] = []
    total = 0
    for path in files:
        parts = path.relative_to(lib_dir).parts
        entries = _module_nodes(path)
        if not entries:
            continue
        module = ".".join((package, *parts[:-1], path.stem))
        sections.append((module, entries))
        total += len(entries)

    if not example_import and sections:
        module, entries = sections[0]
        node = entries[0][len("- `") :].split("(", 1)[0]
        example_import = f"from {module} import {node}"

    body = "\n\n".join(
        f"## {module}\n" + "\n".join(entries) for module, entries in sections
    )
    text = f"""\
# {package} node index

Every node in the library — {total} nodes across {len(sections)} modules.
This list is complete: if a node is not here, it does not exist.

Each entry is `NodeName(input ports) -> output ports`. Import a node from the
module heading above it, e.g.

    {example_import}

The source of module `{package}.a.b` is the file `{lib_dir}/a/b.py`.

`[group]` marks a `@group_node` factory, `[dataclass]` an input/output dataclass
node. `?` as an output name means the label could not be read statically — open
that node's source to check it.

Read the source of a node only once you have decided to use it.

{body}
"""
    _NODE_INDEX_CACHE[key] = text
    return text


def write_node_index(
    lib_dir: str | Path,
    workdir: str | Path,
    exclude: tuple[str, ...] = (),
    example_import: str = "",
    name: str = "",
) -> Path:
    """Drop :func:`build_node_index` into *workdir* as ``NODE_INDEX.md``.

    The agent's own working directory is used rather than the library, so the
    library never gets a generated file written into it.
    """
    workdir = Path(workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    target = workdir / NODE_INDEX_NAME
    target.write_text(
        build_node_index(
            lib_dir, exclude=exclude, example_import=example_import, name=name
        ),
        encoding="utf-8",
    )
    return target
