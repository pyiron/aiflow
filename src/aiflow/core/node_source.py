"""The source of nodes that no import can reach.

A node defined in a workflow file, a script or a notebook has no import path, so
a saved workflow carries its definition.  This module holds the rule for which
nodes those are (:func:`is_local_node`, :func:`is_local_group_node`) and writes
the definition self-contained (:func:`self_contained_node_source`,
:func:`self_contained_factory_source`): the import lines it needs, then the
definition itself.
"""

from __future__ import annotations

import ast
import builtins as _builtins_module
import inspect
import linecache
import sys
import textwrap
import types as _types
import warnings
from typing import Any, Set

import aiflow.core as _core

from .node import RESERVED_PORTS, GroupNode, Node
from .ports import PortList, _item_type_to_str, get_port_list

# =========================================================================== #
#  Which nodes have no import path                                              #
# =========================================================================== #


def _is_local_module(module: str | None) -> bool:
    """Whether *module* can't be imported in another session: ``__main__``, a
    notebook (its kernel uses names like ``ipykernel_<pid>.xxx`` or
    ``__session__``) or no module at all."""
    return (
        not module
        or module == "__main__"
        or module.startswith(("ipykernel", "__session__"))
    )


def is_local_node(node: Node) -> bool:
    """Whether *node*'s class can't be reached by ``from module import Name``."""
    return _is_local_module(node.module_path.rpartition(".")[0])


def is_local_group_node(group_node: GroupNode) -> bool:
    """Whether the group's factory can't be reached by an import."""
    return group_node._factory_nested or _is_local_module(group_node._factory_module)


# =========================================================================== #
#  Definitions                                                                  #
# =========================================================================== #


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


def format_port_list(port_list: PortList) -> str:
    """Source for a ``PortList(...)`` constructor call."""
    parts = [repr(list(port_list.labels))]
    if (item_type := _format_item_type(port_list.item_type)) is not None:
        parts.append(item_type)
    if port_list.prefix is not None:
        parts.append(f"prefix={port_list.prefix!r}")
    if not port_list.required:
        parts.append("required=False")
    return f"PortList({', '.join(parts)})"


def format_literal(value) -> str:
    """Convert a literal value to a Python source-code representation."""
    return repr(value)


def _decorator_line(node: Node, isolate: bool = True) -> str:
    """The ``@as_function_node`` line that gives *node* its output labels and,
    with *isolate*, its class's ``isolate`` switch."""
    labels = list(node.outputs.ports)
    args = repr(labels[0] if len(labels) == 1 else labels)
    if isolate and getattr(type(node), "_isolate_default", False):
        args += ", isolate=True"
    return f"@as_function_node({args})"


def _stub_source_from_node(node: Node, isolate: bool = True) -> str:
    """
    Build a valid ``@as_function_node`` stub for *node* when the original
    source is unavailable (e.g. defined in exec()'d or dynamic code).

    The stub preserves the port structure (output labels, input names and
    defaults) so that the generated file is syntactically valid and the
    workflow can be reconstructed once the function is re-implemented.
    The stub body raises ``NotImplementedError`` so the user gets a clear
    error instead of a silent wrong result.
    """
    params = []
    for pname, port in node.inputs.ports.items():
        if pname in RESERVED_PORTS:
            continue
        port_list = get_port_list(port)
        if port_list is not None:
            # Reconstruct the declaration; format_literal would emit a
            # PortList repr that is not valid source.
            params.append(f"{pname}={format_port_list(port_list)}")
            continue
        if port._portlist_parent:
            # Dynamic children are not parameters — the declaration recreates
            # them.  Emitting them would collide with the labels.
            continue
        if port._has_explicit_default:
            params.append(f"{pname}={format_literal(port.default)}")
        else:
            params.append(pname)

    required = [p for p in params if "=" not in p]
    defaulted = [p for p in params if "=" in p]
    param_str = ", ".join(required + defaulted)
    func_name = node.__class__.__name__

    lines = [
        _decorator_line(node, isolate),
        f"def {func_name}({param_str}):",
        "    # Source unavailable — re-implement this function.",
        f'    raise NotImplementedError("{func_name}: source could not be recovered")',
    ]
    return "\n".join(lines)


def node_definition(node: Node, isolate: bool = True) -> str:
    """The definition of *node*'s class, or a stub with its ports when the source
    is unavailable (dynamic code).

    ``isolate=False`` leaves the switch out of a decorator line written here: the
    code loader's ``as_function_node`` doesn't accept it.
    """
    source = _get_node_source(node)
    if source is None:
        return _stub_source_from_node(node, isolate)
    source = source.strip()
    first = _parse(source).body[:1]
    if first and isinstance(first[0], ast.FunctionDef) and not first[0].decorator_list:
        # The decorator was called on the function: as_function_node(...)(func).
        return f"{_decorator_line(node, isolate)}\n{source}"
    return source


def _with_stated_labels(definition: str, node: Node) -> str:
    """*definition* with *node*'s output labels written into an
    ``@as_function_node`` that leaves them to be inferred: what is inferred
    depends on who runs the definition (the code loader names an output that
    ``as_function_node`` refuses to name)."""
    for statement in _parse(definition).body:
        if not isinstance(statement, ast.FunctionDef):
            continue
        for decorator in statement.decorator_list:
            called = isinstance(decorator, ast.Call)
            name = ast.unparse(decorator.func if called else decorator)
            stated = called and (
                decorator.args
                or any(k.arg == "output_label" for k in decorator.keywords)
            )
            if name.rpartition(".")[2] == "as_function_node" and not stated:
                lines = definition.splitlines()
                lines[decorator.lineno - 1 : decorator.end_lineno] = [
                    _decorator_line(node)
                ]
                return "\n".join(lines)
    return definition


def _parse(source: str) -> ast.Module:
    try:
        return ast.parse(source)
    except SyntaxError:
        return ast.Module(body=[], type_ignores=[])


# =========================================================================== #
#  The imports a definition needs                                               #
# =========================================================================== #

_BUILTIN_ANNOTATION_NAMES: frozenset = frozenset(dir(_builtins_module))

# Names that may not be in a user function's __globals__ but have a well-known
# canonical import.  Covers core API types (e.g. lazy-annotation "Node") and
# the standard scientific-Python aliases (pd, np, plt) that appear in function
# bodies but are often absent from the exec namespace used for code generation.
_KNOWN_IMPORT_FALLBACKS: dict = {
    "Node": "from aiflow.core import Node",
    "PortList": "from aiflow.core import PortList",
    "as_function_node": "from aiflow.core import as_function_node",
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
    for node in ast.walk(_parse(source)):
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
    """Return the free (global) names read by the functions and classes in *source*.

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
    for node in _parse(source).body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            bound = _locally_bound_names(node)
            for child in ast.walk(node):
                if (
                    isinstance(child, ast.Name)
                    and isinstance(child.ctx, ast.Load)
                    and child.id not in bound
                ):
                    names.add(child.id)
    return names


def _import_line(name: str, obj: Any) -> str | None:
    """The import that binds *name* to *obj*, or ``None`` if there is none: *obj*
    is defined beside the node, or is a plain value."""
    if isinstance(obj, _types.ModuleType):
        module = obj.__name__
        if _is_local_module(module):
            return None
        return f"import {module}" if name == module else f"import {module} as {name}"
    if getattr(_core, name, None) is obj:
        return f"from aiflow.core import {name}"
    module = getattr(obj, "__module__", None)
    if not isinstance(module, str) or _is_local_module(module):
        return None
    for attr in (name, getattr(obj, "__name__", name)):
        if getattr(sys.modules.get(module), attr, None) is obj:
            alias = "" if attr == name else f" as {name}"
            return f"from {module} import {attr}{alias}"
    return None


def _import_line_in_file(name: str, obj: Any, file: str | None) -> str | None:
    """The import in *file* that binds *name* to *obj*.  A plain value
    (``from math import pi``) doesn't say itself where it comes from."""
    for statement in _parse("".join(linecache.getlines(file or ""))).body:
        if not isinstance(statement, ast.ImportFrom) or statement.level:
            continue
        for alias in statement.names:
            if (alias.asname or alias.name) == name and (
                getattr(sys.modules.get(statement.module), alias.name, None) is obj
            ):
                return ast.unparse(ast.ImportFrom(statement.module, [alias], 0))
    return None


def _is_builtin(name: str, namespace: dict) -> bool:
    """Whether *name* is the builtin, not an import that replaces it."""
    if name not in _BUILTIN_ANNOTATION_NAMES:
        return False
    builtin = getattr(_builtins_module, name)
    return namespace.get(name, builtin) is builtin


def import_lines(source: str, namespace: dict) -> dict[str, str]:
    """The import line for each name that the definitions in *source* read and
    *source* doesn't import itself, by name.

    *namespace* is the globals the definitions ran in.  A well-known name it
    lacks gets its usual import.
    """
    imported = {
        (alias.asname or alias.name).split(".")[0]
        for statement in _parse(source).body
        if isinstance(statement, (ast.Import, ast.ImportFrom))
        for alias in statement.names
    }
    lines = {}
    names = _annotation_names_in_source(source) | _body_names_in_source(source)
    for name in sorted(names - imported):
        if _is_builtin(name, namespace):
            continue
        line = None
        if name in namespace:
            obj = namespace[name]
            # As the author wrote it, if possible: an object's own __module__ is
            # often a private one.
            line = _import_line_in_file(
                name, obj, namespace.get("__file__")
            ) or _import_line(name, obj)
        line = line or _KNOWN_IMPORT_FALLBACKS.get(name)
        if line is not None:
            lines[name] = line
    return lines


def _module_namespace(module: str | None) -> dict:
    return getattr(sys.modules.get(module or ""), "__dict__", {})


def node_namespace(node: Node) -> dict:
    """The names *node*'s definition sees: the globals it ran in and, for one
    inside a function, that function's variables."""
    func = getattr(node, "_original_func", None) or getattr(node, "func", None)
    if func is not None:
        # The source is the innermost function's, so are the names.
        func = inspect.unwrap(getattr(func, "__func__", func))
        if not inspect.isfunction(func):
            return {}
        return {**func.__globals__, **inspect.getclosurevars(func).nonlocals}
    # A dataclass node keeps the globals it was defined in if its module's are
    # not those, as for loaded workflow code.
    defining = getattr(node, "_defining_globals", None)
    if defining is not None:
        return defining
    return _module_namespace(node.module_path.rpartition(".")[0])


def _self_contained(definition: str, namespace: dict) -> str:
    lines = sorted(set(import_lines(definition, namespace).values()))
    return "\n".join([*lines, definition])


def self_contained_node_source(node: Node) -> str:
    """The import lines *node*'s definition needs, then the definition.

    Warns about a name that no import provides, such as a constant or a helper
    defined beside the node: the definition won't run without it.
    """
    definition = _with_stated_labels(node_definition(node), node)
    namespace = node_namespace(node)
    source = _self_contained(definition, namespace)
    missing = {
        name
        for name in _body_names_in_source(source) & set(namespace)
        if not _is_builtin(name, namespace)
    } - _locally_bound_names(_parse(source))
    if missing:
        warnings.warn(
            f"Node {node.label!r}: its definition uses {', '.join(sorted(missing))}, "
            f"defined outside it and not imported; the saved node won't run "
            f"without it. Define it inside the node or import it from a module.",
            stacklevel=2,
        )
    return source


def self_contained_factory_source(group_node: GroupNode) -> str | None:
    """The same for the factory of a group, or ``None`` without its source."""
    source = group_node._factory_source
    if source is None:
        return None
    return _self_contained(
        textwrap.dedent(source), _module_namespace(group_node._factory_module)
    )
