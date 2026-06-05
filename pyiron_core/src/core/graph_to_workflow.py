"""
Utilities to convert a :class:`~pyiron_aiflow.core.graph.Graph` instance back
into executable Python code that recreates the original
:class:`~pyiron_aiflow.core.workflow.Workflow`.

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
from pyiron_aiflow.core.graph import Graph
from pyiron_aiflow.core.graph_to_workflow import graph_to_workflow_code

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

import inspect
import textwrap
from typing import Dict, List, Literal, Optional, Set, Tuple

from .graph import Graph, GroupNode, BoundaryPort
from .node import Node, NotData
from core import Workflow, Port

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


def _get_node_source(node: Node) -> Optional[str]:
    """
    Return the source code of the function wrapped by *node*, or None.

    Works for nodes created with ``@as_function_node`` which store the
    original function in ``_original_func`` and its source in ``_source``.
    """
    # Prefer the pre-captured source (handles notebooks correctly)
    src = getattr(node, "_source", None)
    if src:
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
            # Cannot recover source — emit a placeholder comment
            seen[class_name] = (
                f"# WARNING: could not recover source for '{class_name}'\n"
                f"# Re-define it manually with @as_function_node"
            )
        else:
            # Ensure the @as_function_node decorator is present
            stripped = src.strip()
            if not stripped.startswith("@as_function_node"):
                src = "@as_function_node\n" + stripped
            seen[class_name] = src

    return seen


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
    boundary_inputs: Optional[Dict[str, str]] = None,
    nodes: Optional[Dict[str, Node]] = None,
) -> str:
    """Build the argument string for constructing *node*."""
    arg_parts: List[str] = []

    for port_name, port in node.inputs.ports.items():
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

        # Literal value
        value = port.value
        if value is None or value is NotData:
            continue
        if port.default is not None and value == port.default:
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
        lines.append(f"{wf_var}.{child.label} = " f"{child.__class__.__name__}({args})")

    lines.append("")
    member_list = ", ".join(
        f"{wf_var}.{lbl}" for lbl in group_node.subgraph.nodes.keys()
    )
    lines.append(f"{wf_var}.{group_label} = [{member_list}]")

    emitted_in: Set[str] = set()
    for gport, bp in getattr(group_node, "_input_boundaries", {}).items():
        lines.append(
            f"{wf_var}.{group_label}.inputs.{gport} = "
            f"{wf_var}.{bp.internal_node_label}"
            f".inputs.{bp.internal_port_name}"
        )
        emitted_in.add(gport)
    for gport, (nl, pl) in getattr(group_node, "_exposed_input_map", {}).items():
        if gport not in emitted_in:
            lines.append(
                f"{wf_var}.{group_label}.inputs.{gport} = " f"{wf_var}.{nl}.inputs.{pl}"
            )

    emitted_out: Set[str] = set()
    for gport, bp in getattr(group_node, "_output_boundaries", {}).items():
        lines.append(
            f"{wf_var}.{group_label}.outputs.{gport} = "
            f"{wf_var}.{bp.internal_node_label}"
            f".outputs.{bp.internal_port_name}"
        )
        emitted_out.add(gport)
    for gport, (nl, pl) in getattr(group_node, "_exposed_output_map", {}).items():
        if gport not in emitted_out:
            lines.append(
                f"{wf_var}.{group_label}.outputs.{gport} = "
                f"{wf_var}.{nl}.outputs.{pl}"
            )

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

    def _add_param(gport: str, node_lbl: str, port_lbl: str) -> None:
        if gport in emitted_params:
            return
        emitted_params.add(gport)
        param = gport
        key = f"{node_lbl}/{port_lbl}"
        boundary_inputs[key] = param
        gport_obj = group_node.inputs.ports.get(gport)
        if gport_obj is not None and gport_obj._has_explicit_default:
            params.append(f"{param}={_format_literal(gport_obj.default)}")
        else:
            params.append(param)

    for gport, bp in getattr(group_node, "_input_boundaries", {}).items():
        _add_param(gport, bp.internal_node_label, bp.internal_port_name)
    for gport, (nl, pl) in getattr(group_node, "_exposed_input_map", {}).items():
        _add_param(gport, nl, pl)

    alias_names = ", ".join(f'"{a}"' for a, _, _ in output_aliases)
    lines.append(f"@group_node({alias_names})")
    param_str = ", ".join(params)
    lines.append(f"def {group_label}({param_str}):")

    body: List[str] = []

    # Self-contained imports: collect what this group's subgraph needs so the
    # @group_node function can be moved into a separate file unchanged.
    sub_imports = _collect_imports(group_node.subgraph, inline_local=inline_local)
    sub_module_to_names: Dict[str, Set[str]] = {}
    for module, name in sub_imports:
        sub_module_to_names.setdefault(module, set()).add(name)
    for module in sorted(sub_module_to_names):
        names = sorted(sub_module_to_names[module])
        body.append(f"from {module} import {', '.join(names)}")
    body.append("from core import Workflow")

    sub_local_sources: Dict[str, str] = {}
    if inline_local:
        sub_local_sources = _collect_local_node_sources(group_node.subgraph)
    if sub_local_sources:
        body.append("from core import as_function_node")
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
        body.append(
            f"{inner_wf}.{child.label} = " f"{child.__class__.__name__}({args})"
        )

    if len(output_aliases) == 1:
        _, ret_node, _ = output_aliases[0]
        body.append(f"return {inner_wf}.{ret_node}")
    elif len(output_aliases) > 1:
        ret_parts = ", ".join(
            f"{inner_wf}.{ret_node}" for _, ret_node, _ in output_aliases
        )
        body.append(f"return {ret_parts}")

    for bline in body:
        lines.append("    " + bline)

    return lines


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

    lines: List[str] = []

    for module in sorted(module_to_names):
        names = sorted(module_to_names[module])
        lines.append(f"from {module} import {', '.join(names)}")

    lines.append("from core import Workflow")

    if group_style == "decorator":
        lines.append("from core import group_node")

    if local_sources:
        lines.append("from core import as_function_node")

    lines.append("")

    if local_sources:
        lines.append("# ── Local node definitions ──────────────────────")
        for class_name, src in local_sources.items():
            lines.append("")
            lines.append(src)
        lines.append("")

    if group_style == "decorator":
        has_groups = any(isinstance(n, GroupNode) for n in graph.nodes.values())
        if has_groups:
            lines.append("# ── Group node factories ─────────────────────────────")
            lines.append("")
        for node in graph.topological_sort():
            if isinstance(node, GroupNode):
                fn_lines = _group_node_decorator_fn_only(
                    node,
                    node.label,
                    wf_var=wf_var,
                    inline_local=inline_local_nodes,
                )
                lines.extend(fn_lines)
                lines.append("")

    lines.append(f'{wf_var} = Workflow("{workflow_name}")')
    lines.append("")

    for node in graph.topological_sort():
        if isinstance(node, GroupNode):
            if group_style == "list":
                group_lines = _group_node_list_code(
                    node, node.label, wf_var=wf_var
                )
                lines.extend(group_lines)
                lines.append("")
            else:
                inst_line = _group_node_instantiation_line(
                    node,
                    node.label,
                    wf_var=wf_var,
                    edge_lookup=edge_lookup,      # pass top-level edge lookup
                    nodes=top_level_nodes,        # pass top-level nodes dict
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
            lines.append(
                f"{wf_var}.{node.label} = "
                f"{node.__class__.__name__}({args})"
            )
            lines.append("")

    return "\n".join(lines)


def _group_node_instantiation_line(
    group_node: GroupNode,
    group_label: str,
    wf_var: str = "wf",
    edge_lookup: Optional[Dict[Tuple[str, str], Tuple[str, str]]] = None,
    nodes: Optional[Dict[str, Node]] = None,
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
        if gport in emitted:
            return
        emitted.add(gport)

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
                            f"{gport}={wf_var}.{source_label}"
                            f".outputs.{source_handle}"
                        )
                return  # edge handled — skip literal check

        # ── Unconnected port: emit literal if non-default ─────────────
        gport_obj = group_node.inputs.ports.get(gport)
        if gport_obj is None:
            return
        val = gport_obj._value
        if (
            val is not None
            and val is not NotData
            and not isinstance(val, (Port, Node))
            and val != gport_obj.default
        ):
            call_args.append(f"{gport}={_format_literal(val)}")

    for gport in getattr(group_node, "_input_boundaries", {}):
        _maybe_add(gport)
    for gport in getattr(group_node, "_exposed_input_map", {}):
        if gport not in emitted:
            _maybe_add(gport)

    call_str = ", ".join(call_args)
    return f"{wf_var}.{group_label} = {group_label}({call_str})"
