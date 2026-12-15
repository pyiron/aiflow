"""
Rename/migration utilities for aiflow workflow files and the database.

Public functions
----------------
rename_node_type(old_path, new_path, targets=None, db=None, dry_run=False)
    Rename a node class everywhere it is referenced in workflow files and the DB.

rename_port(node_path, old_port, new_port, is_input=True, targets=None, db=None, dry_run=False)
    Rename a port on a specific node type in workflow files and the DB.

Both functions return a MigrationReport listing every change made (or that
would be made when dry_run=True), one record per changed file or row.

Workflow ``.py`` files are edited in place through :mod:`ast`: names are
resolved through the file's imports, and only the source spans of the
references to the renamed node or port are replaced, so comments and
formatting elsewhere stay as they are.  Saved documents (``.json`` files and
the database's ``definition`` column) are brought to the current version by
:func:`aiflow.core.graph_format.upgrade` and transformed as dicts.
"""

from __future__ import annotations

import ast
import copy
import json
import keyword
import re
import unicodedata
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Any

# ─── Report types ────────────────────────────────────────────────────────────


@dataclass
class ChangeRecord:
    file: str
    description: str
    old: str
    new: str

    def __str__(self) -> str:
        return f"{self.file}: {self.description}"


@dataclass
class MigrationReport:
    changes: list[ChangeRecord] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)

    def __str__(self) -> str:
        parts = []
        if self.changes:
            parts.append(f"{len(self.changes)} change(s):")
            for c in self.changes:
                parts.append(f"  {c}")
        else:
            parts.append("No changes.")
        for e in self.errors:
            parts.append(f"  ERROR: {e}")
        return "\n".join(parts)


# ─── Helpers ──────────────────────────────────────────────────────────────────


def _split_path(dotted_path: str) -> tuple[str, str]:
    """Split 'a.b.ClassName' → ('a.b', 'ClassName')."""
    module, _, qualname = dotted_path.rpartition(".")
    if not module:
        raise ValueError(
            f"Expected 'module.ClassName', got {dotted_path!r}. "
            "Provide the fully-qualified dotted path."
        )
    return module, qualname


_SKIP_DIRS = frozenset(
    {"__pycache__", ".venv", "venv", "site-packages", ".git", "node_modules"}
)
_SUFFIXES = (".py", ".json")


def _discover_targets(targets: list[str | Path] | None) -> list[Path]:
    """Collect .py and .json files from *targets* (or cwd when None)."""

    def _walk(root: Path) -> list[Path]:
        return [
            p
            for p in sorted(root.rglob("*"))
            if p.suffix in _SUFFIXES
            and p.is_file()
            and not any(part in _SKIP_DIRS for part in p.parts)
        ]

    if targets is None:
        return _walk(Path.cwd())

    result = []
    for t in targets:
        p = Path(t)
        if p.is_dir():
            result.extend(_walk(p))
        elif p.suffix in _SUFFIXES:
            result.append(p)
    return result


# ─── Python files: names resolved through imports, spans spliced ─────────────

Edit = tuple[int, int, str]


class _Source:
    """A source text addressed the way :mod:`ast` positions are: line numbers
    and UTF-8 byte columns."""

    def __init__(self, text: str):
        self.data = text.encode("utf-8")
        self._line_starts = [0]
        for line in self.data.splitlines(keepends=True):
            self._line_starts.append(self._line_starts[-1] + len(line))

    def start(self, node: ast.AST) -> int:
        return self._line_starts[node.lineno - 1] + node.col_offset

    def end(self, node: ast.AST) -> int:
        return self._line_starts[node.end_lineno - 1] + node.end_col_offset

    def segment(self, node: ast.AST) -> str:
        return self.data[self.start(node) : self.end(node)].decode("utf-8")

    def line_start(self, node: ast.AST) -> int:
        return self._line_starts[node.lineno - 1]

    def insert_line_after(self, node: ast.AST, line: str) -> Edit:
        """The edit that puts *line* after the last line of *node*, past any
        trailing comment, indented like the line *node* starts on."""
        first = self.data[self.line_start(node) : self.start(node)].decode("utf-8")
        indent = first[: len(first) - len(first.lstrip())]
        at = self._line_starts[node.end_lineno]
        before = "" if self.data[:at].endswith((b"\n", b"\r")) else "\n"
        return (at, at, f"{before}{indent}{line}\n")

    def apply(self, edits: list[Edit]) -> str:
        """The text with each ``(start, end, replacement)`` byte span replaced.

        Applied from the end backwards so earlier offsets stay valid.
        """
        data = self.data
        bound = len(data)
        for start, end, text in sorted(edits, reverse=True):
            assert end <= bound, "overlapping edits"
            data = data[:start] + text.encode("utf-8") + data[end:]
            bound = start
        return data.decode("utf-8")


class _Imports:
    """What each name a file imports stands for, as a dotted path."""

    def __init__(self, tree: ast.Module):
        #: bound name → dotted path of the module or object it is bound to
        self.paths: dict[str, str] = {}
        #: the statement that binds each name
        self.statements: dict[str, ast.Import | ast.ImportFrom] = {}
        #: names that ``from m import x`` binds without ``as``
        self.plain_from: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                for a in node.names:
                    if a.name != "*":
                        self._bind(a.asname or a.name, f"{node.module}.{a.name}", node)
                        if a.asname is None:
                            self.plain_from.add(a.name)
            elif isinstance(node, ast.Import):
                for a in node.names:
                    if a.asname:
                        self._bind(a.asname, a.name, node)
                    else:  # `import a.b` binds `a`
                        top = a.name.partition(".")[0]
                        self._bind(top, top, node)

    def _bind(self, name: str, path: str, statement) -> None:
        self.paths[name] = path
        self.statements[name] = statement

    def resolve(self, expr: ast.AST) -> str | None:
        """The dotted path a name or attribute chain refers to, if imported."""
        if isinstance(expr, ast.Name):
            return self.paths.get(expr.id)
        if isinstance(expr, ast.Attribute):
            base = self.resolve(expr.value)
            return None if base is None else f"{base}.{expr.attr}"
        return None

    def name_for(self, path: str) -> str | None:
        """A name already bound to *path*, if there is one."""
        return next((n for n, p in self.paths.items() if p == path), None)


def _from_import_edits(
    src: _Source, stmt: ast.ImportFrom, old_path: str, new_path: str
) -> list[Edit]:
    """Edits that make *stmt* import *new_path* where it imported *old_path*;
    the statement is split when other names stay."""
    moving = [a for a in stmt.names if f"{stmt.module}.{a.name}" == old_path]
    if not moving:
        return []
    old_name = _split_path(old_path)[1]
    new_module, new_name = _split_path(new_path)
    edits = []
    if new_name != old_name:
        for a in moving:
            start = src.start(a)
            edits.append((start, start + len(old_name.encode()), new_name))
    if new_module == stmt.module:
        return edits

    if len(moving) == len(stmt.names):
        # Everything moves: only the module (and maybe the names) change, and
        # the statement keeps its layout and comments.
        segment = src.segment(stmt)
        prefix = re.match(r"from\s+", segment).group()
        if not segment[len(prefix) :].startswith(stmt.module):
            # `from a . b import x`, spaced out: written anew.
            return [(src.start(stmt), src.end(stmt), _import_from(new_path, moving))]
        start = src.start(stmt) + len(prefix.encode())
        return [*edits, (start, start + len(stmt.module.encode()), new_module)]

    # Some names stay: cut the moving ones out of the statement, and import
    # them from the new module on the next line.
    edits = [_cut_alias(src, stmt.names, i, moving) for i in range(len(stmt.names))]
    edits = [edit for edit in edits if edit is not None]
    edits.append(src.insert_line_after(stmt, _import_from(new_path, moving)))
    return edits


def _cut_alias(
    src: _Source, names: list[ast.alias], i: int, moving: list[ast.alias]
) -> Edit | None:
    """The edit that removes ``names[i]`` from its import, if it is moving."""
    a = names[i]
    if a not in moving:
        return None
    line_start, start, end = src.line_start(a), src.start(a), src.end(a)
    # Alone on its line (a parenthesised import): the line goes, with its
    # comment, which is about this name.
    rest = re.match(rb"[ \t]*,?[ \t]*(#[^\r\n]*)?(\r\n|\n|\r)", src.data[end:])
    continued = src.data[:line_start].rstrip(b"\r\n").endswith(b"\\")
    alone = not continued and not src.data[line_start:start].strip()
    if rest and alone:
        return (line_start, end + rest.end(), "")
    # Otherwise with its separator: the one after it, or the one before it if
    # only moving names follow (they are cut the same way).
    if any(b not in moving for b in names[i + 1 :]):
        return (start, src.start(names[i + 1]), "")
    if alone:
        # Last, before the closing parenthesis on its line: the comma left
        # after the name before is valid there, and so is that name's comment.
        return (line_start, end, "")
    return (src.end(names[i - 1]), end, "")


def _import_from(path: str, aliases: list[ast.alias]) -> str:
    module, name = _split_path(path)
    names = ", ".join(
        name if a.asname is None else f"{name} as {a.asname}" for a in aliases
    )
    return f"from {module} import {names}"


def _retype_source(text: str, old_path: str, new_path: str) -> str:
    """*text* with every reference to the node class *old_path* made one to
    *new_path*."""
    tree = ast.parse(text)
    src = _Source(text)
    imports = _Imports(tree)
    old_name = _split_path(old_path)[1]
    new_module, new_name = _split_path(new_path)
    edits: list[Edit] = []
    added_import = False

    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            edits += _from_import_edits(src, node, old_path, new_path)
        elif not isinstance(getattr(node, "ctx", None), ast.Load):
            continue
        elif isinstance(node, ast.Name) and imports.resolve(node) == old_path:
            # Bound by `from m import Old`: the reference follows the name;
            # an alias (`as B`) stays as it is.
            if node.id in imports.plain_from and new_name != old_name:
                edits.append((src.start(node), src.end(node), new_name))
        elif isinstance(node, ast.Attribute) and imports.resolve(node) == old_path:
            if imports.resolve(node.value) == new_module:
                # `m.Old` → `m.New`
                edits.append((src.end(node.value), src.end(node), f".{new_name}"))
                continue
            # The class moved to another module: refer to it through that
            # module, imported after the import the old reference went through.
            module_ref = imports.name_for(new_module)
            if module_ref is None:
                module_ref = new_module
                if not added_import:
                    added_import = True
                    stmt = imports.statements[_dotted(node).partition(".")[0]]
                    edits.append(src.insert_line_after(stmt, f"import {new_module}"))
            edits.append((src.start(node), src.end(node), f"{module_ref}.{new_name}"))
    return src.apply(edits)


def _dotted(expr: ast.AST) -> str | None:
    """``wf.calc`` for a chain of names, ``None`` for any other expression."""
    if isinstance(expr, ast.Name):
        return expr.id
    if isinstance(expr, ast.Attribute):
        base = _dotted(expr.value)
        return None if base is None else f"{base}.{expr.attr}"
    return None


def _keyword_argument(name: str) -> bool:
    """Whether *name* can be passed as ``name=value`` in a call."""
    return (
        name.isidentifier()
        and not keyword.iskeyword(name)
        and unicodedata.normalize("NFKC", name) == name
    )


class _PortReferences(ast.NodeVisitor):
    """Collects the edits that rename one port of the nodes of one class.

    A node is a call of the class, or an expression (``wf.calc``, ``calc``)
    that the same function, or the module, last assigned such a call to.
    """

    def __init__(self, src, imports, node_path, old, new, is_input):
        self.src = src
        self.imports = imports
        self.node_path = node_path
        self.old = old
        self.new = new
        self.direction = "inputs" if is_input else "outputs"
        self.scopes: list[set[str]] = [set()]
        self.edits: list[Edit] = []

    def _is_node_call(self, expr: ast.AST) -> bool:
        return (
            isinstance(expr, ast.Call)
            and self.imports.resolve(expr.func) == self.node_path
        )

    def _is_node(self, expr: ast.AST) -> bool:
        return self._is_node_call(expr) or _dotted(expr) in self.scopes[-1]

    def _is_ports(self, expr: ast.AST) -> bool:
        """Whether *expr* is ``<node>.inputs`` (or ``.outputs``)."""
        return (
            isinstance(expr, ast.Attribute)
            and expr.attr == self.direction
            and self._is_node(expr.value)
        )

    # Scopes and bindings

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        for expr in [*node.decorator_list, node.args, node.returns]:
            if expr is not None:
                self.visit(expr)
        self.scopes.append(set())
        for stmt in node.body:
            self.visit(stmt)
        self.scopes.pop()

    visit_AsyncFunctionDef = visit_FunctionDef

    def visit_Assign(self, node: ast.Assign) -> None:
        self.visit(node.value)
        is_node = self._is_node_call(node.value)
        bound = self.scopes[-1]
        for target in node.targets:
            self.visit(target)
            name = _dotted(target)
            if name is None:
                continue
            # Rebinding `wf` also rebinds everything reached through it.
            bound -= {b for b in bound if b == name or b.startswith(f"{name}.")}
            if is_node:
                bound.add(name)

    # References

    def visit_Call(self, node: ast.Call) -> None:
        if self.direction == "inputs" and self._is_node_call(node):
            for kw in node.keywords:
                if kw.arg == self.old:
                    self._rename_keyword(kw)
        func = node.func
        if (
            isinstance(func, ast.Attribute)
            and self._is_ports(func.value)
            and node.args
            and isinstance(node.args[0], ast.Constant)
            and node.args[0].value == self.old
        ):
            # `wf.calc.inputs.set_port_list("old", [...])` and the like
            from .values import string_literal

            arg = node.args[0]
            self.edits.append(
                (self.src.start(arg), self.src.end(arg), string_literal(self.new))
            )
        self.generic_visit(node)

    def _rename_keyword(self, kw: ast.keyword) -> None:
        start = self.src.start(kw)
        if _keyword_argument(self.new):
            self.edits.append((start, start + len(self.old.encode()), self.new))
            return
        # `class` can't be written as `class=...`
        from .values import string_literal

        value_end = self.src.end(kw.value)
        self.edits.append(
            (start, self.src.start(kw.value), f"**{{{string_literal(self.new)}: ")
        )
        self.edits.append((value_end, value_end, "}"))

    def _rename_reference(self, node: ast.Attribute | ast.Subscript) -> None:
        from .graph_to_workflow import port_reference

        base_end = self.src.end(node.value.value)
        tail = port_reference("", self.direction, self.new)
        if isinstance(node.ctx, ast.Store) and tail.endswith("]"):
            # `n.inputs.x = v` sets the port's value; the collection has no
            # `n.inputs["x"] = v`.
            tail += ".value"
        self.edits.append((base_end, self.src.end(node), tail))

    def visit_Attribute(self, node: ast.Attribute) -> None:
        # `n.inputs.items` is the collection's method, never a port of that name.
        from .graph_to_workflow import port_reference

        is_port = port_reference("", self.direction, self.old).endswith(f".{self.old}")
        if is_port and node.attr == self.old and self._is_ports(node.value):
            self._rename_reference(node)
        self.generic_visit(node)

    def visit_Subscript(self, node: ast.Subscript) -> None:
        if (
            isinstance(node.slice, ast.Constant)
            and node.slice.value == self.old
            and self._is_ports(node.value)
        ):
            self._rename_reference(node)
        self.generic_visit(node)


def _rename_port_in_source(
    text: str, node_path: str, old: str, new: str, is_input: bool
) -> str:
    """*text* with every reference to port *old* of the nodes of class
    *node_path* made one to port *new*."""
    tree = ast.parse(text)
    src = _Source(text)
    visitor = _PortReferences(src, _Imports(tree), node_path, old, new, is_input)
    visitor.visit(tree)
    return src.apply(visitor.edits)


# ─── Documents: dict transforms ──────────────────────────────────────────────


def _retype_document(doc: dict, old_path: str, new_path: str) -> dict:
    """A copy of *doc* (current version) with node class *old_path* renamed
    *new_path*: node types and group factories."""
    old_factory = _split_path(old_path)
    new_module, new_name = _split_path(new_path)

    def entry(e: dict) -> None:
        if e.get("type") == old_path:
            e["type"] = new_path
        if "subgraph" in e:
            if (e.get("factory_module"), e.get("factory_name")) == old_factory:
                e["factory_module"], e["factory_name"] = new_module, new_name
            body(e["subgraph"])

    def body(b: dict) -> None:
        for e in b.get("nodes", {}).values():
            entry(e)

    return _transform_document(doc, entry, body)


def _rename_port_in_document(
    doc: dict, node_path: str, old: str, new: str, is_input: bool
) -> dict:
    """A copy of *doc* (current version) with port *old* of the nodes of class
    *node_path* renamed *new*: on those nodes, their edges and the groups that
    expose the port."""
    side = "input" if is_input else "output"

    def rename_key(d: dict | None) -> None:
        if d and old in d:
            for k in list(d):  # keeps the order
                d[new if k == old else k] = d.pop(k)

    def rename_item(items: list | None) -> None:
        for i, item in enumerate(items or []):
            if item == old:
                items[i] = new

    def own_ports(e: dict) -> None:
        """The ports of an entry that is a node of the class."""
        if "subgraph" not in e:
            if is_input:
                rename_key(e.get("inputs"))
                rename_key(e.get("portlists"))
                rename_item(e.get("omitted"))
            else:
                rename_item(e.get("outputs"))
            return
        for key in (
            f"{side}_ports",
            f"{side}_boundaries",
            f"exposed_{side}_map",
            f"{side}_aliases",
        ):
            rename_key(e.get(key))
        for bp in e.get(f"{side}_boundaries", {}).values():
            if bp.get("group_port_name") == old:
                bp["group_port_name"] = new
        if is_input:
            for key in (
                "extra_exposed_input_map",
                "factory_inputs",
                "factory_defaults",
            ):
                rename_key(e.get(key))
            omitted = e.get("omitted", [])
            for i, item in enumerate(omitted):
                key, _, name = item.rpartition(".")
                if name == old and key in ("", "factory_inputs", "factory_defaults"):
                    omitted[i] = f"{key}.{new}" if key else new
            for port in e.get("input_ports", {}).values():
                if port.get("portlist_parent") == old:
                    port["portlist_parent"] = new

    def child_ports(e: dict) -> None:
        """A group's references to the port on its children of the class."""
        children = {
            label
            for label, child in e["subgraph"].get("nodes", {}).items()
            if child.get("type") == node_path
        }
        pairs = [
            *e.get(f"exposed_{side}_map", {}).values(),
            *e.get(f"{side}_aliases", {}).values(),
        ]
        if is_input:
            for extra in e.get("extra_exposed_input_map", {}).values():
                pairs += extra
        for pair in pairs:
            if pair[0] in children and pair[1] == old:
                pair[1] = new
        for bp in e.get(f"{side}_boundaries", {}).values():
            if bp.get("internal_node") in children and bp.get("internal_port") == old:
                bp["internal_port"] = new

    def entry(e: dict) -> None:
        if "subgraph" in e:
            body(e["subgraph"])
            child_ports(e)
        if e.get("type") == node_path:
            own_ports(e)

    def body(b: dict) -> None:
        nodes = b.get("nodes", {})
        for e in nodes.values():
            entry(e)
        matching = {label for label, e in nodes.items() if e.get("type") == node_path}
        end, handle = (
            ("target", "targetHandle") if is_input else ("source", "sourceHandle")
        )
        for edge in b.get("edges", []):
            if edge.get(end) in matching and edge.get(handle) == old:
                edge[handle] = new

    return _transform_document(doc, entry, body)


def _transform_document(
    doc: dict, entry: Callable[[dict], None], body: Callable[[dict], None]
) -> dict:
    """A copy of *doc* with *entry* applied to it if it is a group document,
    *body* if it is a graph document."""
    from .graph_format import FORMAT_GROUP

    doc = copy.deepcopy(doc)
    (entry if doc.get("format") == FORMAT_GROUP else body)(doc)
    return doc


def _as_document(data: Any) -> dict | None:
    """*data* in the current version, if it is a saved graph or group."""
    from .graph_format import FORMAT_GRAPH, FORMAT_GROUP, upgrade

    if isinstance(data, dict) and data.get("format") in (FORMAT_GRAPH, FORMAT_GROUP):
        return upgrade(data)
    return None


# ─── Files and database rows ─────────────────────────────────────────────────


@dataclass
class _Rename:
    """One rename, as each kind of target applies it."""

    #: a file that doesn't contain it can't refer to the renamed node
    needle: str
    source: Callable[[str], str]
    document: Callable[[dict], dict]
    #: the changed columns of a database row, given the hashes of the rows of
    #: the renamed node's class
    row: Callable[[Any, set[str]], dict]
    module: str
    qualname: str
    description: str
    old: str
    new: str

    def record(self, where: str) -> ChangeRecord:
        return ChangeRecord(where, self.description, self.old, self.new)


def _migrate_file(path: Path, rename: _Rename, dry_run: bool) -> bool:
    """Rewrite one ``.py`` or ``.json`` file; whether it changed."""
    raw = path.read_bytes()
    if rename.needle.encode("utf-8") not in raw:
        return False
    if path.suffix == ".json":
        try:
            data = json.loads(raw)
        except json.JSONDecodeError:
            return False  # not a document
        doc = _as_document(data)
        if doc is None:
            return False
        new_doc = rename.document(doc)
        if new_doc == doc:
            return False
        new_raw = json.dumps(new_doc, indent=2).encode("utf-8")
    else:
        text = raw.decode("utf-8")
        new_text = rename.source(text)
        if new_text == text:
            return False
        try:
            ast.parse(new_text)
        except SyntaxError as exc:
            raise ValueError(
                f"not rewritten: the result would not be valid Python ({exc})"
            ) from exc
        new_raw = new_text.encode("utf-8")
    if not dry_run:
        path.write_bytes(new_raw)
    return True


def _migrate_db(db: Any, rename: _Rename, report: MigrationReport, dry_run: bool):
    from sqlalchemy import select

    with db.engine.connect() as conn:
        rows = [SimpleNamespace(**r._mapping) for r in conn.execute(select(db.table))]
    matching = {
        r.hash
        for r in rows
        if (r.module, r.qualname) == (rename.module, rename.qualname)
    }
    for row in rows:
        try:
            values = rename.row(row, matching)
            doc = _as_document(json.loads(row.definition)) if row.definition else None
            if doc is not None:
                new_doc = rename.document(doc)
                if new_doc != doc:
                    values["definition"] = json.dumps(new_doc)
        except Exception as exc:
            report.errors.append(f"db:{row.hash}: {exc}")
            continue
        if values:
            report.changes.append(rename.record(f"db:{row.hash}"))
            if not dry_run:
                db.update(row.hash, **values)


def _migrate(
    rename: _Rename,
    targets: list[str | Path] | None,
    db: Any,
    dry_run: bool,
) -> MigrationReport:
    report = MigrationReport()
    for path in _discover_targets(targets):
        try:
            if _migrate_file(path, rename, dry_run):
                report.changes.append(rename.record(str(path)))
        except Exception as exc:
            report.errors.append(f"{path}: {exc}")
    if db is not None:
        try:
            _migrate_db(db, rename, report, dry_run)
        except Exception as exc:
            report.errors.append(f"database: {exc}")
    return report


# ─── Public API ───────────────────────────────────────────────────────────────


def rename_node_type(
    old_path: str,
    new_path: str,
    targets: "list[str | Path] | None" = None,
    db: "Any | None" = None,
    dry_run: bool = False,
) -> MigrationReport:
    """Rename a node class in workflow files and optionally the database.

    Parameters
    ----------
    old_path:
        Fully-qualified class path before the rename,
        e.g. ``"my_nodes.foo.StaticEnergy"``.
    new_path:
        New fully-qualified class path,
        e.g. ``"my_nodes.bar.AseStatic"``.
    targets:
        List of ``.py`` and ``.json`` files or directories to scan.
        Defaults to the current working directory (recursive).  A ``.py``
        file is edited where it refers to the class through its imports; a
        ``.json`` file that is a saved workflow or group is written back in
        the current format version.
    db:
        Optional ``PostgreSQLInstanceDatabase`` instance.
        When given, database rows are also updated.
        Note: the ``hash`` primary key is **not** recomputed — existing cached
        results become unreachable under the new name.
    dry_run:
        When ``True``, return what would change without writing any files.
    """
    try:
        old_module, old_qualname = _split_path(old_path)
        new_module, new_qualname = _split_path(new_path)
    except ValueError as exc:
        return MigrationReport(errors=[str(exc)])

    def row(row: Any, matching: set[str]) -> dict:
        if row.hash in matching:
            return {"module": new_module, "qualname": new_qualname}
        return {}

    rename = _Rename(
        needle=old_qualname,
        source=lambda text: _retype_source(text, old_path, new_path),
        document=lambda doc: _retype_document(doc, old_path, new_path),
        row=row,
        module=old_module,
        qualname=old_qualname,
        description=f"rename node type {old_path!r} → {new_path!r}",
        old=old_path,
        new=new_path,
    )
    return _migrate(rename, targets, db, dry_run)


def rename_port(
    node_path: str,
    old_port: str,
    new_port: str,
    is_input: bool = True,
    targets: "list[str | Path] | None" = None,
    db: "Any | None" = None,
    dry_run: bool = False,
) -> MigrationReport:
    """Rename a port on a specific node type in workflow files and the database.

    Parameters
    ----------
    node_path:
        Fully-qualified class path of the node whose port is being renamed,
        e.g. ``"my_nodes.foo.StaticEnergy"``.
    old_port:
        Current port name.
    new_port:
        New port name.
    is_input:
        ``True`` (default) for input ports, ``False`` for output ports.
    targets:
        List of ``.py`` and ``.json`` files or directories to scan.
        Defaults to the current working directory (recursive).
    db:
        Optional ``PostgreSQLInstanceDatabase`` instance.
    dry_run:
        When ``True``, return what would change without writing any files.
    """
    try:
        node_module, node_qualname = _split_path(node_path)
    except ValueError as exc:
        return MigrationReport(errors=[str(exc)])

    def rename_in(items: list) -> list:
        return [new_port if k == old_port else k for k in items]

    def row(row: Any, matching: set[str]) -> dict:
        values: dict = {}
        inputs = dict(row.inputs or {})
        if row.hash in matching and is_input:
            inputs = {(new_port if k == old_port else k): v for k, v in inputs.items()}
            if old_port in (row.connected_inputs or []):
                values["connected_inputs"] = rename_in(row.connected_inputs)
        if row.hash in matching and not is_input and old_port in (row.outputs or []):
            values["outputs"] = rename_in(row.outputs)
        if not is_input:
            # A connected input names its source as "<hash>@<output port>".
            for k in row.connected_inputs or []:
                source, _, port = str(inputs.get(k, "")).partition("@")
                if source in matching and port == old_port:
                    inputs[k] = f"{source}@{new_port}"
        if inputs != (row.inputs or {}):
            values["inputs"] = inputs
        return values

    side = "input" if is_input else "output"
    rename = _Rename(
        needle=node_qualname,
        source=lambda text: _rename_port_in_source(
            text, node_path, old_port, new_port, is_input
        ),
        document=lambda doc: _rename_port_in_document(
            doc, node_path, old_port, new_port, is_input
        ),
        row=row,
        module=node_module,
        qualname=node_qualname,
        description=f"rename {side} port {old_port!r} → {new_port!r} of {node_path!r}",
        old=old_port,
        new=new_port,
    )
    return _migrate(rename, targets, db, dry_run)
