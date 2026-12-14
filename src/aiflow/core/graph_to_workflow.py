"""
Utilities to convert a :class:`~aiflow.core.graph.Graph` instance back
into executable Python code that recreates the original
:class:`~aiflow.core.workflow.Workflow`.

The public function :func:`graph_to_workflow_code` walks a graph, generates
compact import statements (grouping nodes that originate from the same module)
and emits code that constructs a ``Workflow`` instance.  Input arguments that
match a port's default value and are not connected are omitted, producing a
cleaner script.

GroupNode support
-----------------
GroupNodes can be represented in two styles, controlled by the
``group_style`` parameter:

``"list"``
    Uses the list-assignment notation::

        wf.prep = [wf.load, wf.clean, wf.encode]
        wf.prep.inputs.file_path   = wf.load.inputs.path
        wf.prep.outputs.mean_value = wf.mean.outputs.mean

``"decorator"``
    Emits a ``@group_node`` factory function::

        @group_node("mean_value")
        def prep(file_path="data.csv"):
            inner_wf = Workflow("prep")
            inner_wf.load = LoadNode(path=file_path)
            ...
            return inner_wf.mean

        wf.prep = prep()

Local node support
------------------
Nodes whose ``_module_path`` points to ``__main__`` or another non-importable
module can be inlined as ``@as_function_node`` definitions when
``inline_local_nodes=True``::

    @as_function_node
    def add(a: float, b: float):
        result = a + b
        return result

Typical usage
-------------
```python
from aiflow.core.graph import Graph
from aiflow.core.graph_to_workflow import graph_to_workflow_code

graph = Graph.load("some_graph.json")

# List notation (default)
print(graph_to_workflow_code(graph, workflow_name="my_wf"))

# Decorator notation
print(graph_to_workflow_code(graph, workflow_name="my_wf",
                              group_style="decorator"))

# Inline local node definitions
print(graph_to_workflow_code(graph, workflow_name="my_wf",
                              inline_local_nodes=True))
```
"""

from __future__ import annotations

import ast
import builtins as _builtins_module
import inspect
import keyword
import textwrap
import types as _types
import unicodedata
from typing import Any, Dict, List, Literal, Set, Tuple

from aiflow.core import Port

from .graph import Graph, GroupNode
from .node import Node, NotData
from .ports import PortCollection, PortList, _item_type_to_str, get_port_list
from .values import string_literal

# =========================================================================== #
#  Port references                                                              #
# =========================================================================== #


def port_reference(
    node_expr: str, direction: Literal["inputs", "outputs"], label: str
) -> str:
    """Return an expression for port *label* of the node *node_expr* names.

    The attribute form (``n.inputs.x``) is used where it resolves to the port;
    a keyword, a non-identifier or a name the port collection itself has
    (``items``, ``ports``, ...) is written in the bracket form
    (``n.inputs["items"]``).
    """
    if (
        label.isidentifier()
        and not keyword.iskeyword(label)
        and not keyword.issoftkeyword(label)
        # Python normalizes identifiers in source (PEP 3131): `n.inputs.ﬁ`
        # would look up "fi".
        and unicodedata.normalize("NFKC", label) == label
        # An instance, so that attributes set in __init__ count too.
        and not hasattr(PortCollection(None), label)
    ):
        return f"{node_expr}.{direction}.{label}"
    return f"{node_expr}.{direction}[{string_literal(label)}]"


# =========================================================================== #
#  Node classification                                                          #
# =========================================================================== #


def _is_local_node(node: Node) -> bool:
    """
    Return True when *node* was defined in a non-importable context
    (e.g. ``__main__``, a Jupyter notebook cell, or has no module path).

    Such nodes cannot be reconstructed via ``from module import Name``
    and must be inlined as ``@as_function_node`` source code.
    """
    module_path = getattr(node, "_module_path", None)
    if not module_path:
        return True
    module = module_path.rpartition(".")[0]
    if not module:
        return True
    if module == "__main__":
        return True
    # Jupyter kernels use names like "ipykernel_<pid>.xxx" or "__session__"
    if module.startswith("ipykernel") or module.startswith("__session__"):
        return True
    return False


def _is_local_group_node(group_node: GroupNode) -> bool:
    """Return True when the group node's factory was defined in a non-importable context."""
    if getattr(group_node, "_factory_nested", False):
        return True
    module = getattr(group_node, "_factory_module", None)
    if not module:
        return True
    if module == "__main__":
        return True
    if module.startswith("ipykernel") or module.startswith("__session__"):
        return True
    return False


def _get_node_source(node: Node) -> str | None:
    """
    Return the source code of the function wrapped by *node*, or None.

    Works for nodes created with ``@as_function_node`` which store the
    original function in ``_original_func`` and its source in ``_source``.
    """
    # Prefer the pre-captured source (handles notebooks correctly).
    # Reject placeholder comment strings (set when inspect.getsource failed
    # at capture time) — treat them the same as None so callers fall through
    # to a proper stub.
    src = getattr(node, "_source", None)
    if src and not src.strip().startswith("#"):
        return textwrap.dedent(src)

    # Fall back to inspect on the original function
    func = getattr(node, "_original_func", None)
    if func is not None:
        try:
            return textwrap.dedent(inspect.getsource(func))
        except (OSError, TypeError):
            pass

    # Last resort: try inspect on the class itself
    try:
        return textwrap.dedent(inspect.getsource(node.__class__))
    except (OSError, TypeError):
        return None


# =========================================================================== #
#  Reserved-port persistence                                                    #
# =========================================================================== #

# Maps reserved port name → (type literal string, default literal string)
# used when emitting `inputs.add(...)` restore lines.  Both type names are
# Python builtins so they can appear in generated code without an extra import.
_RESERVED_PORT_DEFAULTS: Dict[str, Tuple[str, str]] = {
    "store": ("bool", "False"),
    "executor": ("object", "None"),
    "debug": ("bool", "False"),
}


def _format_item_type(item_type: Any) -> str | None:
    """Source for a ``PortList`` *item_type* argument, or ``None`` if untyped.

    Builtins are emitted bare (``item_type=str``); everything else becomes a
    string spec (``item_type="Literal['a', 'b']"``, ``item_type="ase.atoms.Atoms"``)
    because ``PortList.__init__`` resolves those, so no import has to be added
    to the generated file.  An unresolvable spec stays a string and the ports
    degrade to untyped rather than failing to load.
    """
    if item_type is None:
        return None
    spec = _item_type_to_str(item_type)
    if spec in ("str", "int", "float", "bool"):
        return f"item_type={spec}"
    return f"item_type={spec!r}"


def _format_port_list(port_list: PortList) -> str:
    """Source for a ``PortList(...)`` constructor call."""
    parts = [repr(list(port_list.labels))]
    if (item_type := _format_item_type(port_list.item_type)) is not None:
        parts.append(item_type)
    if port_list.prefix is not None:
        parts.append(f"prefix={port_list.prefix!r}")
    if not port_list.required:
        parts.append("required=False")
    return f"PortList({', '.join(parts)})"


def _port_list_labels_arg(port, port_list) -> str | None:
    """Literal for a PortList declaration, or ``None`` if it can be omitted.

    Omitted when the node's labels still match the class declaration — the
    decorator recreates those from the signature, so emitting them would be
    noise.  ``port.default`` holds the shared declared instance and
    ``port._value`` the per-node copy, which is what makes the comparison
    meaningful.
    """
    declared = port.default
    if isinstance(declared, PortList) and declared.labels == port_list.labels:
        return None
    return repr(list(port_list.labels))


def _dynamic_port_restore_lines(
    node: Node,
    prefix: str,
    label: str,
) -> List[str]:
    """Return restore lines for ports that the constructor cannot recreate.

    Emitted *after* the node constructor call so ports added dynamically at
    runtime survive a save/load round-trip: reserved ports toggled via the GUI
    "Ports ▾" menu, and PortList children added via the "+" button.
    """
    from .node import RESERVED_PORTS

    result: List[str] = []
    for port_name, port in node.inputs.ports.items():
        if port_name not in RESERVED_PORTS:
            continue
        type_str, default_str = _RESERVED_PORT_DEFAULTS.get(
            port_name, ("object", "None")
        )
        value_str = repr(port.value)
        result.append(
            f"{prefix}.{label}.inputs.add("
            f'"{port_name}", port_type={type_str}, default={default_str}, '
            f"value={value_str}, has_explicit_default=True)"
        )

    # PortList declarations: restore the labels, then any literal child values
    # that no edge supplies.  set_port_list is idempotent, so re-emitting the
    # declared labels unchanged is harmless.
    for port_name, port in node.inputs.ports.items():
        port_list = get_port_list(port)
        if port_list is None:
            continue
        owner = getattr(node, "_exposed_input_map", {}).get(port_name)
        if owner is not None:
            # A group's surface declaration is a mirror of an inner node's, and
            # only exists once the alias is bound — the inner node's own
            # constructor line already carries the labels.  Bound through
            # input_aliases because assigning to `.inputs.<name>` on a GroupNode
            # sets a plain attribute rather than creating a boundary port.
            result.append(
                f"{prefix}.{label}.input_aliases.{port_name} = "
                f"{prefix}.{owner[0]}.inputs[{owner[1]!r}]"
            )
        else:
            result.append(
                f"{prefix}.{label}.inputs.set_port_list("
                f'"{port_name}", {list(port_list.labels)!r})'
            )
        for child_label in port_list.labels:
            child = node.inputs.ports.get(child_label)
            if child is None:
                continue
            value = child.value
            if value is NotData or value is None:
                continue
            if isinstance(value, (Port, Node)):
                continue
            # Bracket form, not attribute form: PortCollection shadows names
            # like "items", so inputs.items would resolve to the method.
            result.append(
                f'{prefix}.{label}.inputs["{child_label}"].value = '
                f"{_format_literal(value)}"
            )
    return result


# Kept as an alias: the name predates PortList support and is referenced in
# older generated scripts.
_reserved_port_restore_lines = _dynamic_port_restore_lines


def _isolate_restore_lines(node: Node, prefix: str, label: str) -> List[str]:
    """Emit ``wf.<label>.isolate = True`` for a node the user made stoppable.

    A plain attribute rather than a port, so it cannot ride along in the
    constructor call the way the reserved ports do — hence a line of its own,
    emitted straight after the constructor.

    Only when it differs from the node class's own default, so that a library
    node declared ``isolate=True`` does not grow a redundant line in every
    saved workflow, and so that a user switching it *off* is also recorded.
    """
    value = getattr(node, "isolate", None)
    if value is None:
        return []
    # The decorator records what the node author asked for on the class, so
    # the comparison costs nothing and needs no probe instance.
    default = bool(getattr(type(node), "_isolate_default", False))
    if bool(value) == default:
        return []
    return [f"{prefix}.{label}.isolate = {bool(value)!r}"]


# =========================================================================== #
#  Import collection                                                            #
# =========================================================================== #


def _iter_all_nodes(graph: Graph):
    """
    Yield every Node in *graph*, recursing into GroupNode subgraphs.
    GroupNode objects themselves are NOT yielded — only leaf nodes.
    """
    for node in graph.nodes.values():
        if isinstance(node, GroupNode):
            yield from _iter_all_nodes(node.subgraph)
        else:
            yield node


def _iter_top_level_leaf_nodes(graph: Graph):
    """Yield direct leaf nodes of *graph*; skip GroupNode without descending."""
    for node in graph.nodes.values():
        if not isinstance(node, GroupNode):
            yield node


def _collect_imports(
    graph: Graph,
    inline_local: bool = False,
    recurse: bool = True,
) -> Set[Tuple[str, str]]:
    """
    Return ``(module, class_name)`` pairs for every importable node in *graph*.

    Recurses into GroupNode subgraphs when ``recurse=True`` (default).
    Local nodes (``__main__`` etc.) are excluded when ``inline_local=True``
    because they will be inlined instead.

    Parameters
    ----------
    graph:
        Top-level graph to inspect.
    inline_local:
        When True, skip nodes that will be inlined as source code.
    recurse:
        When True, descend into GroupNode subgraphs and collect imports for
        their contents too. When False, only direct leaf nodes of *graph*
        are considered.
    """
    imports: Set[Tuple[str, str]] = set()

    iterator = _iter_all_nodes(graph) if recurse else _iter_top_level_leaf_nodes(graph)
    for node in iterator:
        if inline_local and _is_local_node(node):
            continue
        full_type = getattr(
            node,
            "_module_path",
            f"{node.__class__.__module__}.{node.__class__.__name__}",
        )
        module = full_type.rpartition(".")[0]
        name = full_type.rpartition(".")[2]
        if module and module != "__main__":
            imports.add((module, name))

    return imports


# =========================================================================== #
#  Local node source collection                                                 #
# =========================================================================== #


def _stub_source_from_node(node: Node) -> str:
    """
    Build a valid ``@as_function_node`` stub for *node* when the original
    source is unavailable (e.g. defined in exec()'d or dynamic code).

    The stub preserves the port structure (output labels, input names and
    defaults) so that the generated file is syntactically valid and the
    workflow can be reconstructed once the function is re-implemented.
    The stub body raises ``NotImplementedError`` so the user gets a clear
    error instead of a silent wrong result.
    """
    # Output labels
    out_labels = list(node.outputs.ports.keys())
    if len(out_labels) == 1:
        decorator = f'@as_function_node("{out_labels[0]}")'
    else:
        label_args = ", ".join(f'"{label}"' for label in out_labels)
        decorator = f"@as_function_node({label_args})"

    # Input parameters with defaults (skip reserved ports)
    try:
        from .node import RESERVED_PORTS as _SKIP
    except ImportError:
        _SKIP = frozenset({"store", "executor", "debug"})

    params = []
    for pname, port in node.inputs.ports.items():
        if pname in _SKIP:
            continue
        port_list = get_port_list(port)
        if port_list is not None:
            # Reconstruct the declaration; _format_literal would emit a
            # PortList repr that is not valid source.
            params.append(f"{pname}={_format_port_list(port_list)}")
            continue
        if port._portlist_parent:
            # Dynamic children are not parameters — the declaration recreates
            # them.  Emitting them would collide with the labels.
            continue
        if port._has_explicit_default:
            params.append(f"{pname}={_format_literal(port.default)}")
        else:
            params.append(pname)

    required = [p for p in params if "=" not in p]
    defaulted = [p for p in params if "=" in p]
    param_str = ", ".join(required + defaulted)
    func_name = node.__class__.__name__

    lines = [
        decorator,
        f"def {func_name}({param_str}):",
        "    # Source unavailable — re-implement this function.",
        f'    raise NotImplementedError("{func_name}: source could not be recovered")',
    ]
    return "\n".join(lines)


def _collect_local_node_sources(
    graph: Graph,
) -> Dict[str, str]:
    """
    Return a mapping of ``class_name → source_code`` for every local node
    in *graph* (including inside GroupNode subgraphs).

    Deduplicates by class name so each function is only emitted once even
    if multiple instances of the same node type appear in the graph.

    Returns
    -------
    dict mapping function/class name → ``@as_function_node`` source string.
    Keys are ordered by first appearance in topological order.
    """
    seen: Dict[str, str] = {}  # class_name → source

    for node in _iter_all_nodes(graph):
        if not _is_local_node(node):
            continue
        class_name = node.__class__.__name__
        if class_name in seen:
            continue
        src = _get_node_source(node)
        if src is None:
            # Source unavailable (exec'd / dynamic code) — emit a valid stub
            # so the generated file is syntactically correct and loads cleanly.
            seen[class_name] = _stub_source_from_node(node)
        else:
            # Ensure the @as_function_node decorator is present
            stripped = src.strip()
            if not stripped.startswith("@as_function_node"):
                src = "@as_function_node\n" + stripped
            seen[class_name] = src

    return seen


# =========================================================================== #
#  Annotation import collection                                                 #
# =========================================================================== #

_BUILTIN_ANNOTATION_NAMES: frozenset = frozenset(dir(_builtins_module))
_SKIP_ANNOTATION_NAMES: frozenset = frozenset({"None", "True", "False", "self"})

# Names that may not be in a user function's __globals__ but have a well-known
# canonical import.  Covers core API types (e.g. lazy-annotation "Node") and
# the standard scientific-Python aliases (pd, np, plt) that appear in function
# bodies but are often absent from the exec namespace used for code generation.
_KNOWN_IMPORT_FALLBACKS: dict = {
    "Node": "from aiflow.core import Node",
    "pd": "import pandas as pd",
    "np": "import numpy as np",
    "plt": "import matplotlib.pyplot as plt",
    # typing names — emitted when found in annotations but absent from __globals__
    "Any": "from typing import Any",
    "Callable": "from typing import Callable",
    "Dict": "from typing import Dict",
    "List": "from typing import List",
    "Literal": "from typing import Literal",
    "Optional": "from typing import Optional",
    "Sequence": "from typing import Sequence",
    "Set": "from typing import Set",
    "Tuple": "from typing import Tuple",
    "Union": "from typing import Union",
}


def _annotation_root_names(ann_node: ast.expr) -> Set[str]:
    """Return top-level names referenced in an annotation AST node."""
    names: Set[str] = set()
    if isinstance(ann_node, ast.Name):
        names.add(ann_node.id)
    elif isinstance(ann_node, ast.Attribute):
        root = ann_node
        while isinstance(root, ast.Attribute):
            root = root.value
        if isinstance(root, ast.Name):
            names.add(root.id)
    elif isinstance(ann_node, ast.Subscript):
        names |= _annotation_root_names(ann_node.value)
        names |= _annotation_root_names(ann_node.slice)
    elif isinstance(ann_node, ast.Tuple):
        for elt in ann_node.elts:
            names |= _annotation_root_names(elt)
    elif isinstance(ann_node, ast.BinOp):  # X | Y union syntax (3.10+)
        names |= _annotation_root_names(ann_node.left)
        names |= _annotation_root_names(ann_node.right)
    return names


def _annotation_names_in_source(source: str) -> Set[str]:
    """Return all root names used in type annotations inside *source*."""
    names: Set[str] = set()
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return names
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef):
            for arg in node.args.args:
                if arg.annotation:
                    names |= _annotation_root_names(arg.annotation)
            if node.returns:
                names |= _annotation_root_names(node.returns)
    return names


def _locally_bound_names(func_node: ast.AST) -> Set[str]:
    """Names bound anywhere inside *func_node* (its own scope and nested ones).

    Covers parameters, assignment/loop/``with``/comprehension targets,
    function-level imports, nested ``def``/``class`` names and ``except ... as``
    names.  Nested scopes are folded in deliberately: a name bound there is far
    more likely a local than a global the outer body also reads.
    """
    bound: Set[str] = set()
    for child in ast.walk(func_node):
        if isinstance(child, ast.Name) and isinstance(child.ctx, (ast.Store, ast.Del)):
            bound.add(child.id)
        elif isinstance(child, ast.arg):
            bound.add(child.arg)
        elif isinstance(child, (ast.Import, ast.ImportFrom)):
            for alias in child.names:
                bound.add((alias.asname or alias.name).split(".")[0])
        elif isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            if child is not func_node:
                bound.add(child.name)
        elif isinstance(child, ast.ExceptHandler) and child.name:
            bound.add(child.name)
    return bound


def _body_names_in_source(source: str) -> Set[str]:
    """Return the free (global) names read by the functions in *source*.

    These are candidates for global dependencies (e.g. ``pd`` from
    ``pd.DataFrame(...)``).  The caller filters them against the function's
    ``__globals__`` so only real imports survive.

    Names bound inside the function — parameters, local variables, loop
    variables, function-level imports — are excluded.  Otherwise a local such
    as ``_`` in ``popt, _ = curve_fit(...)`` would be matched against a
    same-named notebook global (IPython's ``_``, ``a``, ``i`` …) and emitted as
    a bogus import that breaks the generated code.
    """
    names: Set[str] = set()
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return names
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            bound = _locally_bound_names(node)
            for child in ast.walk(node):
                if (
                    isinstance(child, ast.Name)
                    and isinstance(child.ctx, ast.Load)
                    and child.id not in bound
                ):
                    names.add(child.id)
    return names


def _collect_annotation_imports(
    graph: Graph,
    inlined_class_names: Set[str],
    existing_module_names: Dict[str, Set[str]],
) -> List[str]:
    """
    Scan type annotations in inlined local node sources and return import
    lines for any names not already covered by *existing_module_names*.

    Only nodes whose class name is in *inlined_class_names* are scanned —
    these are the ones emitted at file level where annotation names are
    evaluated eagerly.
    """
    already: Set[str] = set()
    for names in existing_module_names.values():
        already |= names

    seen_lines: Set[str] = set()
    result: List[str] = []

    seen_classes: Set[str] = set()
    for node in _iter_all_nodes(graph):
        class_name = node.__class__.__name__
        if class_name not in inlined_class_names or class_name in seen_classes:
            continue
        seen_classes.add(class_name)

        src = getattr(node, "_source", None)
        if not src or src.strip().startswith("#"):
            continue

        func = getattr(node, "_original_func", None)
        # Keep func=None path alive so the _KNOWN_IMPORT_FALLBACKS table can
        # still fire even when the original function object is unavailable.
        globs = getattr(func, "__globals__", {}) if func is not None else {}

        # Annotation names (from source AST) + all bare names used anywhere in
        # function bodies.  Body names are matched against globs first; for any
        # name missing from globs we fall back to _KNOWN_IMPORT_FALLBACKS so
        # that well-known aliases (pd, np, Node …) are always emitted.
        names_to_check = _annotation_names_in_source(src) | _body_names_in_source(src)

        for name in sorted(names_to_check):
            if name in _BUILTIN_ANNOTATION_NAMES or name in _SKIP_ANNOTATION_NAMES:
                continue
            if name in already:
                continue

            obj = globs.get(name)
            if obj is None:
                # Fall back to canonical imports for well-known names (core
                # types, standard scientific-Python aliases, etc.).
                line = _KNOWN_IMPORT_FALLBACKS.get(name)
                if line is None:
                    continue
            elif isinstance(obj, _types.ModuleType):
                mod_name = obj.__name__
                line = (
                    f"import {mod_name}"
                    if name == mod_name
                    else f"import {mod_name} as {name}"
                )
            else:
                mod_name = getattr(obj, "__module__", None)
                if not mod_name or mod_name in ("builtins", "__builtin__"):
                    continue
                line = f"from {mod_name} import {name}"

            if line not in seen_lines:
                seen_lines.add(line)
                result.append(line)

    return result


# =========================================================================== #
#  Edge lookup                                                                  #
# =========================================================================== #


def _build_edge_lookup(
    graph: Graph,
) -> Dict[Tuple[str, str], Tuple[str, str]]:
    """Map ``(target_label, target_handle)`` → ``(source_label, source_handle)``."""
    lookup: Dict[Tuple[str, str], Tuple[str, str]] = {}
    for edge in graph.edges:
        lookup[(edge.target, edge.targetHandle)] = (
            edge.source,
            edge.sourceHandle,
        )
    return lookup


def _build_subgraph_edge_lookup(
    group_node: GroupNode,
) -> Dict[Tuple[str, str], Tuple[str, str]]:
    """Edge lookup for the internal subgraph of a GroupNode."""
    lookup: Dict[Tuple[str, str], Tuple[str, str]] = {}
    for edge in group_node.subgraph.edges:
        lookup[(edge.target, edge.targetHandle)] = (
            edge.source,
            edge.sourceHandle,
        )
    return lookup


# =========================================================================== #
#  Literal formatting                                                           #
# =========================================================================== #


def _format_literal(value) -> str:
    """Convert a literal value to a Python source-code representation."""
    return repr(value)


# =========================================================================== #
#  Node argument string                                                         #
# =========================================================================== #


def _node_args(
    node: Node,
    edge_lookup: Dict[Tuple[str, str], Tuple[str, str]],
    wf_prefix: str = "wf",
    boundary_inputs: Dict[str, str] | None = None,
    nodes: Dict[str, Node] | None = None,
) -> str:
    """Build the argument string for constructing *node*."""
    from .node import RESERVED_PORTS

    arg_parts: List[str] = []

    for port_name, port in node.inputs.ports.items():
        # A PortList declaration is checked before the edge branch because it
        # can never be an edge target: it carries the child labels, not a
        # value.  Its children are ordinary ports, so they fall through to the
        # normal edge/literal logic below.
        port_list = get_port_list(port)
        if port_list is not None:
            param_name = (
                boundary_inputs.get(f"{node.label}/{port_name}")
                if boundary_inputs
                else None
            )
            if param_name is not None:
                # Pass the group's declaration straight through so a caller's
                # labels reach the inner node; a literal list here would pin the
                # group to whatever it happened to hold when it was saved.
                arg_parts.append(f"{port_name}={param_name}")
                continue
            labels_arg = _port_list_labels_arg(port, port_list)
            if labels_arg is not None:
                arg_parts.append(f"{port_name}={labels_arg}")
            continue

        if (
            port._portlist_parent
            and boundary_inputs
            and boundary_inputs.get(f"{node.label}/{port._portlist_parent}")
        ):
            # Inside a @group_node body the declaration arrives as a parameter,
            # so this child does not exist yet when the constructor runs.  Its
            # value comes from the group's own boundary port instead.
            continue

        source_info = edge_lookup.get((node.label, port_name))
        if source_info:
            source_label, source_handle = source_info

            if source_handle == "self":
                # Always short form for self-edges
                arg_parts.append(f"{port_name}={wf_prefix}.{source_label}")
            else:
                source_node = nodes.get(source_label) if nodes else None
                if source_node is not None:
                    real_outputs = [p for p in source_node.outputs.ports if p != "self"]
                    if len(real_outputs) == 1:
                        # Single-output node: short form wf.Label
                        arg_parts.append(f"{port_name}={wf_prefix}.{source_label}")
                    else:
                        # Multi-output node: full form wf.Label.outputs.port
                        arg_parts.append(
                            f"{port_name}={wf_prefix}.{source_label}"
                            f".outputs.{source_handle}"
                        )
                else:
                    # No node info available: always use full form
                    arg_parts.append(
                        f"{port_name}={wf_prefix}.{source_label}"
                        f".outputs.{source_handle}"
                    )
            continue

        # @group_node function parameter
        if boundary_inputs:
            param_name = boundary_inputs.get(f"{node.label}/{port_name}")
            if param_name is not None:
                arg_parts.append(f"{port_name}={param_name}")
                continue

        # Literal value.
        # Reserved ports (store/executor/debug) that exist on the node are
        # always emitted so they are recreated on load — even when the value
        # equals the default.  Regular ports skip default-valued literals.
        from .node import _differs_from_default

        value = port.value
        if port_name not in RESERVED_PORTS:
            if value is None or value is NotData:
                continue
            if port.default is not None and not _differs_from_default(
                value, port.default
            ):
                continue
        else:
            if value is NotData:
                continue
        if isinstance(value, (Port, Node)):
            continue

        arg_parts.append(f"{port_name}={_format_literal(value)}")

    return ", ".join(arg_parts)


# =========================================================================== #
#  List-style group code                                                        #
# =========================================================================== #


def _group_node_list_code(
    group_node: GroupNode,
    group_label: str,
    wf_var: str = "wf",
) -> List[str]:
    lines: List[str] = []
    sub_edge_lookup = _build_subgraph_edge_lookup(group_node)
    sub_nodes = group_node.subgraph.nodes  # pass to _node_args

    try:
        child_order = group_node.subgraph.topological_sort()
    except ValueError:
        child_order = list(group_node.subgraph.nodes.values())

    for child in child_order:
        args = _node_args(child, sub_edge_lookup, wf_prefix=wf_var, nodes=sub_nodes)
        if isinstance(child, GroupNode):
            child_callable = getattr(child, "_factory_name", None) or child.label
        else:
            child_callable = child.__class__.__name__
        lines.append(f"{wf_var}.{child.label} = {child_callable}({args})")
        lines.extend(_isolate_restore_lines(child, wf_var, child.label))

    lines.append("")
    member_list = ", ".join(
        f"{wf_var}.{lbl}" for lbl in group_node.subgraph.nodes.keys()
    )
    lines.append(f"{wf_var}.{group_label} = [{member_list}]")

    emitted_in: Set[str] = set()
    for gport, bp in getattr(group_node, "_input_boundaries", {}).items():
        lines.append(
            f"{wf_var}.{group_label}.input_aliases.{gport} = "
            f"{wf_var}.{bp.internal_node_label}"
            f".inputs.{bp.internal_port_name}"
        )
        emitted_in.add(gport)
    for gport, (nl, pl) in getattr(group_node, "_exposed_input_map", {}).items():
        if gport not in emitted_in:
            lines.append(
                f"{wf_var}.{group_label}.input_aliases.{gport} = "
                f"{wf_var}.{nl}.inputs.{pl}"
            )

    emitted_out: Set[str] = set()
    for gport, bp in getattr(group_node, "_output_boundaries", {}).items():
        lines.append(
            f"{wf_var}.{group_label}.output_aliases.{gport} = "
            f"{wf_var}.{bp.internal_node_label}"
            f".outputs.{bp.internal_port_name}"
        )
        emitted_out.add(gport)
    for gport, (nl, pl) in getattr(group_node, "_exposed_output_map", {}).items():
        if gport not in emitted_out:
            lines.append(
                f"{wf_var}.{group_label}.output_aliases.{gport} = "
                f"{wf_var}.{nl}.outputs.{pl}"
            )

    # Reserved ports on the GroupNode itself (list syntax has no constructor
    # call, so inputs.add is the only option here).
    lines.extend(_reserved_port_restore_lines(group_node, wf_var, group_label))

    return lines


def _group_node_decorator_fn_only(
    group_node: GroupNode,
    group_label: str,
    wf_var: str = "wf",
    inline_local: bool = True,
) -> List[str]:
    lines: List[str] = []
    inner_wf = "inner_wf"

    output_aliases: List[Tuple[str, str, str]] = []
    seen_out: Set[str] = set()
    for gport, bp in getattr(group_node, "_output_boundaries", {}).items():
        output_aliases.append((gport, bp.internal_node_label, bp.internal_port_name))
        seen_out.add(gport)
    for gport, (nl, pl) in getattr(group_node, "_exposed_output_map", {}).items():
        if gport not in seen_out:
            output_aliases.append((gport, nl, pl))

    boundary_inputs: Dict[str, str] = {}
    params: List[str] = []
    emitted_params: Set[str] = set()

    uses_port_list = False

    def _add_param(gport: str, node_lbl: str, port_lbl: str) -> None:
        nonlocal uses_port_list
        param = gport
        key = f"{node_lbl}/{port_lbl}"
        already_emitted = gport in emitted_params
        gport_obj = group_node.inputs.ports.get(gport)
        # A PortList boundary must keep its declaration: falling through to
        # the "complex default" branch below would emit a bare required
        # parameter and the group would lose its dynamic ports entirely.
        gport_list = get_port_list(gport_obj) if gport_obj is not None else None
        if gport_list is not None:
            # Always register all inner-node keys; only emit the param once.
            boundary_inputs[key] = param
            if not already_emitted:
                uses_port_list = True
                emitted_params.add(gport)
                params.append(f"{param}={_format_port_list(gport_list)}")
            return
        if gport_obj is not None and gport_obj._portlist_parent:
            # Children are reached through their parent declaration, and are
            # deliberately left out of boundary_inputs: recording them would
            # make the body emit `alpha=alpha` for a parameter that does not
            # exist.  The caller passes their values as kwargs instead.
            return
        # Always register all inner-node keys so every node that receives this
        # boundary input emits `port=param` in the factory body, not a literal.
        boundary_inputs[key] = param
        if not already_emitted:
            emitted_params.add(gport)
            factory_defaults = getattr(group_node, "_factory_defaults", {})
            if gport in factory_defaults:
                # The signature's own default.  The port's hash flag cannot say:
                # it is cleared on ports still at their default.
                params.append(f"{param}={_format_literal(factory_defaults[gport])}")
            elif gport_obj is not None and gport_obj._has_explicit_default:
                default = gport_obj.default
                if isinstance(default, (str, int, float, bool, type(None))):
                    params.append(f"{param}={_format_literal(default)}")
                else:
                    params.append(param)  # complex default: emit as required parameter
            else:
                params.append(param)

    for gport, bp in getattr(group_node, "_input_boundaries", {}).items():
        _add_param(gport, bp.internal_node_label, bp.internal_port_name)
    for gport, (nl, pl) in getattr(group_node, "_exposed_input_map", {}).items():
        _add_param(gport, nl, pl)
    for gport, extras in getattr(group_node, "_extra_exposed_input_map", {}).items():
        for nl, pl in extras:
            _add_param(gport, nl, pl)

    alias_names = ", ".join(f'"{a}"' for a, _, _ in output_aliases)
    lines.append(f"@group_node({alias_names})")
    required = [p for p in params if "=" not in p]
    defaulted = [p for p in params if "=" in p]
    param_str = ", ".join(required + defaulted)
    lines.append(f"def {group_label}({param_str}):")

    body: List[str] = []

    # Self-contained imports: collect what this group's subgraph needs so the
    # @group_node function can be moved into a separate file unchanged.
    sub_imports = _collect_imports(group_node.subgraph, inline_local=inline_local)
    sub_module_to_names: Dict[str, Set[str]] = {}
    for module, name in sub_imports:
        sub_module_to_names.setdefault(module, set()).add(name)
    # Also import any importable GroupNode factories called directly in this body.
    for _child in group_node.subgraph.nodes.values():
        if isinstance(_child, GroupNode) and not _is_local_group_node(_child):
            _fm = getattr(_child, "_factory_module", None)
            _fn = getattr(_child, "_factory_name", None) or _child.label
            if _fm:
                sub_module_to_names.setdefault(_fm, set()).add(_fn)
    for module in sorted(sub_module_to_names):
        names = sorted(sub_module_to_names[module])
        body.append(f"from {module} import {', '.join(names)}")
    body.append("from aiflow.core import Workflow")

    sub_local_sources: Dict[str, str] = {}
    if inline_local:
        sub_local_sources = _collect_local_node_sources(group_node.subgraph)
    if sub_local_sources:
        body.append("from aiflow.core import as_function_node")
        for _class_name, src in sub_local_sources.items():
            body.append("")
            for sline in src.splitlines():
                body.append(sline)

    body.append("")
    body.append(f'{inner_wf} = Workflow("{group_label}")')

    sub_edge_lookup = _build_subgraph_edge_lookup(group_node)
    sub_nodes = group_node.subgraph.nodes  # pass to _node_args

    try:
        child_order = group_node.subgraph.topological_sort()
    except ValueError:
        child_order = list(group_node.subgraph.nodes.values())

    for child in child_order:
        args = _node_args(
            child,
            sub_edge_lookup,
            wf_prefix=inner_wf,
            boundary_inputs=boundary_inputs,
            nodes=sub_nodes,  # subgraph nodes for source lookup
        )
        if isinstance(child, GroupNode):
            child_callable = getattr(child, "_factory_name", None) or child.label
        else:
            child_callable = child.__class__.__name__
        body.append(f"{inner_wf}.{child.label} = {child_callable}({args})")
        body.extend(_isolate_restore_lines(child, inner_wf, child.label))

    def _return_expr(ret_node: str, ret_port: str) -> str:
        # Name the port, not just the node: @group_node refuses a bare node with
        # more than one output ("Return a specific port explicitly"), so an
        # unqualified return makes the regenerated code unloadable for any group
        # whose alias comes off a multi-output node.
        node = group_node.subgraph.nodes.get(ret_node)
        if node is not None and ret_port and ret_port.isidentifier():
            if ret_port in getattr(node.outputs, "ports", {}):
                return f"{inner_wf}.{ret_node}.outputs.{ret_port}"
        return f"{inner_wf}.{ret_node}"

    if len(output_aliases) == 1:
        _, ret_node, ret_port = output_aliases[0]
        body.append(f"return {_return_expr(ret_node, ret_port)}")
    elif len(output_aliases) > 1:
        ret_parts = ", ".join(
            _return_expr(ret_node, ret_port) for _, ret_node, ret_port in output_aliases
        )
        body.append(f"return {ret_parts}")

    for bline in body:
        lines.append("    " + bline)

    return lines


def group_node_definition_code(
    group_node: GroupNode,
    group_label: str | None = None,
    inline_local_nodes: bool = True,
    wf_var: str = "inner_wf",
) -> str:
    """Return source for a standalone ``@group_node`` factory function."""
    label = group_label or group_node.label
    fn_lines = _group_node_decorator_fn_only(
        group_node, label, wf_var=wf_var, inline_local=inline_local_nodes
    )
    header = ["from aiflow.core import group_node"]
    if inline_local_nodes and _collect_local_node_sources(group_node.subgraph):
        header.append("from aiflow.core import as_function_node")
    header.append("")
    return "\n".join(header + fn_lines)


def _iter_nested_group_nodes(
    group_node: "GroupNode",
    seen: Set[str],
) -> List["GroupNode"]:
    result: List["GroupNode"] = []
    for child in group_node.subgraph.nodes.values():
        if isinstance(child, GroupNode):
            result.extend(_iter_nested_group_nodes(child, seen))
            factory_name = getattr(child, "_factory_name", None) or child.label
            if factory_name not in seen:
                seen.add(factory_name)
                result.append(child)
    return result


def graph_to_workflow_code(
    graph: Graph,
    workflow_name: str = "example",
    group_style: Literal["list", "decorator"] = "list",
    inline_local_nodes: bool = True,
    wf_var: str = "wf",
) -> str:
    """..."""
    # In decorator mode, each @group_node function carries its own imports in
    # its body, so file-level imports cover only top-level leaf nodes. In list
    # mode, all nodes live at file level so we recurse into groups.
    recurse_imports = group_style != "decorator"
    imports = _collect_imports(
        graph, inline_local=inline_local_nodes, recurse=recurse_imports
    )
    module_to_names: Dict[str, Set[str]] = {}
    for module, name in imports:
        module_to_names.setdefault(module, set()).add(name)

    # Pre-scan: collect importable GroupNode factory imports before emitting the
    # import block.  Local group nodes will be defined inline as @group_node
    # functions; importable ones just need a from-import like any other symbol.
    has_local_groups = False
    if group_style == "decorator":
        for _node in graph.nodes.values():
            if not isinstance(_node, GroupNode):
                continue
            if _is_local_group_node(_node):
                has_local_groups = True
                # Any importable group factories nested inside a local group also
                # need a top-level import (the local group's body calls them).
                for _nested in _iter_nested_group_nodes(_node, set()):
                    if not _is_local_group_node(_nested):
                        _fm = getattr(_nested, "_factory_module", None)
                        _fn = getattr(_nested, "_factory_name", None) or _nested.label
                        if _fm:
                            module_to_names.setdefault(_fm, set()).add(_fn)
            else:
                _fm = getattr(_node, "_factory_module", None)
                _fn = getattr(_node, "_factory_name", None) or _node.label
                if _fm:
                    module_to_names.setdefault(_fm, set()).add(_fn)

    local_sources: Dict[str, str] = {}
    if inline_local_nodes:
        if recurse_imports:
            local_sources = _collect_local_node_sources(graph)
        else:
            # Only inline sources for local nodes used directly at the top
            # level; local nodes used inside a group are emitted in that
            # group's function body.
            full = _collect_local_node_sources(graph)
            top_level_classes = {
                n.__class__.__name__
                for n in _iter_top_level_leaf_nodes(graph)
                if _is_local_node(n)
            }
            local_sources = {
                name: src for name, src in full.items() if name in top_level_classes
            }

    edge_lookup = _build_edge_lookup(graph)
    top_level_nodes = graph.nodes  # pass to _node_args

    # Scan annotations in inlined local node sources and add any missing
    # imports explicitly (e.g. `import pandas as pd` when pd.DataFrame is used).
    annotation_imports: List[str] = []
    if local_sources:
        annotation_imports = _collect_annotation_imports(
            graph, set(local_sources.keys()), module_to_names
        )

    lines: List[str] = []

    if getattr(graph, "description", ""):
        escaped = graph.description.replace('"""', r"\"\"\"")
        lines.append(f'"""\n{escaped}\n"""')
        lines.append("")

    for module in sorted(module_to_names):
        names = sorted(module_to_names[module])
        lines.append(f"from {module} import {', '.join(names)}")

    # Extra imports for type annotations used in inlined local node signatures
    for imp_line in annotation_imports:
        lines.append(imp_line)

    lines.append("from aiflow.core import Workflow")

    if group_style == "decorator" and has_local_groups:
        lines.append("from aiflow.core import group_node")

    if local_sources:
        lines.append("from aiflow.core import as_function_node")

    # Placeholder: `PortList` is needed only when the generated source actually
    # names it (a @group_node signature default or a recovered stub), which is
    # not knowable until the body below is built.  Resolved just before return.
    port_list_import_at = len(lines)

    lines.append("")

    if local_sources:
        lines.append("# ── Local node definitions ──────────────────────")
        for class_name, src in local_sources.items():
            lines.append("")
            lines.append(src)
        lines.append("")

    if group_style == "decorator":
        if has_local_groups:
            lines.append("# ── Group node factories ─────────────────────────────")
            lines.append("")
        seen_factory_names: Set[str] = set()
        for node in graph.topological_sort():
            # Skip children of expanded group nodes — they belong to the group's
            # subgraph and are emitted inside the @group_node factory function.
            if isinstance(getattr(node, "parent", None), GroupNode):
                continue
            if isinstance(node, GroupNode):
                factory_name = getattr(node, "_factory_name", None) or node.label
                if not _is_local_group_node(node):
                    # Importable factory — already collected into module_to_names
                    # during pre-scan; nothing to inline here.
                    seen_factory_names.add(factory_name)
                    continue
                # Emit definitions for any nested GroupNodes referenced inside
                # this factory's subgraph that are not at the top-level graph.
                for nested in _iter_nested_group_nodes(node, seen_factory_names):
                    nested_name = getattr(nested, "_factory_name", None) or nested.label
                    if not _is_local_group_node(nested):
                        # Importable nested factory — collected in pre-scan.
                        seen_factory_names.add(nested_name)
                        continue
                    fn_lines = _group_node_decorator_fn_only(
                        nested,
                        nested_name,
                        wf_var=wf_var,
                        inline_local=inline_local_nodes,
                    )
                    lines.extend(fn_lines)
                    lines.append("")
                if factory_name in seen_factory_names:
                    continue
                seen_factory_names.add(factory_name)
                fn_lines = _group_node_decorator_fn_only(
                    node,
                    factory_name,
                    wf_var=wf_var,
                    inline_local=inline_local_nodes,
                )
                lines.extend(fn_lines)
                lines.append("")

    lines.append(f'{wf_var} = Workflow("{workflow_name}")')

    # Database storage travels with the workflow, so that switching it off and
    # saving does not quietly come back on at the next load.  Emitted only when
    # the graph carries the attribute at all: nothing in core ever sets it, so
    # its presence means "somebody made a decision about this" — and a graph
    # built in plain library code keeps producing byte-identical source.
    if graph._recording_enabled is not None:
        lines.append(f"{wf_var}.storage_enabled = {bool(graph._recording_enabled)}")

    lines.append("")

    for node in graph.topological_sort():
        # Skip children of expanded group nodes — they belong to the group's
        # subgraph and are emitted inside the group code block, not at top level.
        if isinstance(getattr(node, "parent", None), GroupNode):
            continue
        if isinstance(node, GroupNode):
            if group_style == "list":
                group_lines = _group_node_list_code(node, node.label, wf_var=wf_var)
                lines.extend(group_lines)
                lines.append("")
            else:
                inst_line = _group_node_instantiation_line(
                    node,
                    node.label,
                    wf_var=wf_var,
                    edge_lookup=edge_lookup,  # pass top-level edge lookup
                    nodes=top_level_nodes,  # pass top-level nodes dict
                )
                lines.append(inst_line)
                lines.append("")
        else:
            args = _node_args(
                node,
                edge_lookup,
                wf_prefix=wf_var,
                nodes=top_level_nodes,
            )
            lines.append(f"{wf_var}.{node.label} = {node.__class__.__name__}({args})")
            lines.extend(_isolate_restore_lines(node, wf_var, node.label))
            lines.append("")

    if any("PortList(" in line for line in lines):
        lines.insert(port_list_import_at, "from aiflow.core import PortList")

    return "\n".join(lines)


def _group_node_instantiation_line(
    group_node: GroupNode,
    group_label: str,
    wf_var: str = "wf",
    edge_lookup: Dict[Tuple[str, str], Tuple[str, str]] | None = None,
    nodes: Dict[str, Node] | None = None,
) -> str:
    """
    Emit the instantiation call for a @group_node factory::

        wf.prep = prep(path="data.csv")

    Connected ports are emitted as wf.SourceLabel (short) or
    wf.SourceLabel.outputs.port (full), matching _node_args logic.
    Non-default scalar values are emitted as literals.
    """
    call_args: List[str] = []
    emitted: Set[str] = set()

    def _maybe_add(gport: str) -> None:
        from .node import _differs_from_default

        if gport in emitted:
            return
        emitted.add(gport)

        # ── PortList declaration: emit the labels, never an edge ──────
        gp = group_node.inputs.ports.get(gport)
        gp_list = get_port_list(gp) if gp is not None else None
        if gp_list is not None:
            labels_arg = _port_list_labels_arg(gp, gp_list)
            if labels_arg is not None:
                call_args.append(f"{gport}={labels_arg}")
            return
        # An unconnected dynamic child carries no information the factory
        # default does not already supply; a connected one must still emit.
        if (
            gp is not None
            and gp._portlist_parent
            and not (edge_lookup and edge_lookup.get((group_label, gport)))
        ):
            val = gp._value
            if val is None or val is NotData or isinstance(val, (Port, Node)):
                return

        # ── Connected port: emit wf reference ────────────────────────
        if edge_lookup is not None:
            source_info = edge_lookup.get((group_label, gport))
            if source_info:
                source_label, source_handle = source_info
                if source_handle == "self":
                    call_args.append(f"{gport}={wf_var}.{source_label}")
                else:
                    source_node = nodes.get(source_label) if nodes else None
                    if source_node is not None:
                        real_outputs = [
                            p for p in source_node.outputs.ports if p != "self"
                        ]
                        if len(real_outputs) == 1:
                            call_args.append(f"{gport}={wf_var}.{source_label}")
                        else:
                            call_args.append(
                                f"{gport}={wf_var}.{source_label}"
                                f".outputs.{source_handle}"
                            )
                    else:
                        call_args.append(
                            f"{gport}={wf_var}.{source_label}.outputs.{source_handle}"
                        )
                return  # edge handled — skip literal check

        # ── Unconnected port: emit literal if non-default ─────────────
        gport_obj = group_node.inputs.ports.get(gport)
        if gport_obj is None:
            return
        val = gport_obj._value
        if val is None and gport not in getattr(group_node, "_factory_defaults", {}):
            # A deliberate None for a parameter the signature gives no default:
            # leaving it out would reload as an unset (required) port.
            call_args.append(f"{gport}=None")
            return
        if (
            val is not None
            and val is not NotData
            and not isinstance(val, (Port, Node))
            and _differs_from_default(val, gport_obj.default)
        ):
            call_args.append(f"{gport}={_format_literal(val)}")

    for gport in getattr(group_node, "_input_boundaries", {}):
        _maybe_add(gport)
    for gport in getattr(group_node, "_exposed_input_map", {}):
        if gport not in emitted:
            _maybe_add(gport)

    # Emit reserved ports (store/executor/debug) that exist on the GroupNode.
    # These are not part of _input_boundaries/_exposed_input_map so they need
    # a separate pass.  Connected ports (e.g. executor=wf.foo) go via _maybe_add
    # which already handles the edge lookup; literal ports are emitted directly.
    from .node import RESERVED_PORTS

    for pname, port in group_node.inputs.ports.items():
        if pname not in RESERVED_PORTS or pname in emitted:
            continue
        source_info = edge_lookup.get((group_label, pname)) if edge_lookup else None
        if source_info:
            _maybe_add(pname)
            continue
        val = port.value
        if val is NotData or isinstance(val, (Port, Node)):
            continue
        call_args.append(f"{pname}={_format_literal(val)}")
        emitted.add(pname)

    call_str = ", ".join(call_args)
    factory_name = getattr(group_node, "_factory_name", None) or group_label
    return f"{wf_var}.{group_label} = {factory_name}({call_str})"
