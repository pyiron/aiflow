from __future__ import annotations

import contextvars
import pathlib
import re
import threading
import typing
from dataclasses import asdict, dataclass, field
from typing import Any, List, get_args, get_origin

import ipywidgets as ipyw
import numpy as np

from aiflow.core import Graph, GroupNode, Node, Port
from aiflow.core.ports import is_port_list_port, is_union

NotData = "NotData"


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------


@dataclass
class GuiNode:
    id: str
    data: dict | None = None
    position: dict | None = None
    style: GuiStyle | None = None
    targetPosition: str = "left"
    sourcePosition: str = "right"
    type: str = "customNode"
    parentId: str | None = None
    extent: str | None = None


@dataclass
class GuiData:
    label: str | None = None
    source_labels: list = field(default_factory=list)
    target_labels: list = field(default_factory=list)
    import_path: str | None = None
    target_values: list = field(default_factory=list)
    target_types: list = field(default_factory=list)
    source_values: list = field(default_factory=list)
    source_types: list = field(default_factory=list)
    expanded: bool = False
    is_group: bool = False
    target_connected: list = field(default_factory=list)
    reserved_ports_active: list = field(default_factory=list)
    # "Run isolated": the node runs in a killable child process so Stop can
    # reach it.  A node attribute rather than a port, so it has no row in the
    # table — it is drawn as a marker in the header and toggled from the menu.
    isolate: bool = False
    # Parallel to target_labels: the PortList parent a row belongs to, or None
    # for an ordinary static port.  Drives the ✕ / rename affordances.
    target_portlist: list = field(default_factory=list)
    # Ordered PortList declaration names on this node — drives the "+" button.
    portlist_names: list = field(default_factory=list)
    # Execution state of the last run (a aiflow.core.node.NodeStatus value).  Carried
    # here so a full mydata refresh — tab switch, graph reload — restores the
    # canvas indicators; live updates during a run arrive via the dedicated
    # `node_status` traitlet instead.
    status: str = "NotRun"


@dataclass
class GuiStyle:
    backgroundColor: str = "rgba(255,255,255,0.97)"
    height: int = 50
    width: int = 100
    padding: int = 5
    border: str = "2px solid #cbd5e1"
    borderRadius: str = "8px"
    boxShadow: str = "0 2px 8px rgba(0,0,0,0.08)"


class _NodesGUIResult(list):
    def __repr__(self):
        import pandas as pd

        return pd.DataFrame(self).__repr__()

    def _repr_html_(self):
        import pandas as pd

        return pd.DataFrame(self).to_html()


# ---------------------------------------------------------------------------
# Type utilities
# ---------------------------------------------------------------------------


def _is_non_primitive_value(value):
    if value is NotData:
        return False
    return not isinstance(value, (str, int, float, bool))


def _split_type_args(inner: str) -> list:
    """
    Split comma-separated type arguments respecting bracket nesting.

    Examples
    --------
    >>> _split_type_args("str, int")
    ['str', 'int']
    >>> _split_type_args('Dict[str, int], float')
    ['Dict[str, int]', 'float']
    """
    args = []
    depth = 0
    current = []
    for ch in inner:
        if ch in "([":
            depth += 1
            current.append(ch)
        elif ch in ")]":
            depth -= 1
            current.append(ch)
        elif ch == "," and depth == 0:
            args.append("".join(current).strip())
            current = []
        else:
            current.append(ch)
    if current:
        args.append("".join(current).strip())
    return [a for a in args if a]


def _is_primitive_type(type_str: str) -> bool:
    """
    Return True if *type_str* represents a primitive-only type.

    Handles
    -------
    - Direct primitives : ``str``, ``int``, ``float``, ``bool``
    - Optional[X]       : True when X is primitive
    - Union[X, Y, ...]  : True when all non-None args are primitive
    - Pipe syntax       : ``str | int | None``
    - Literal[...]      : always True (values are always primitive)
    """
    if not type_str:
        return False

    s = type_str.strip()
    primitive_types = {"str", "int", "float", "bool"}

    # Direct primitive
    if s.lower() in primitive_types:
        return True

    # Literal[...] — always primitive (shown as dropdown)
    if s.lower().startswith("literal[") and s.endswith("]"):
        return True

    # Optional[X]
    s_lower = s.lower()
    if s_lower.startswith("optional[") and s.endswith("]"):
        inner = s[len("optional[") : -1]
        types_to_check = _split_type_args(inner)
        non_none = [
            t.strip()
            for t in types_to_check
            if t.strip().lower() not in {"none", "builtins.nonetype", "type(none)"}
        ]
        if not non_none:
            return True
        return all(_is_primitive_type(t) for t in non_none)

    # Union[X, Y, ...]
    if s_lower.startswith("union[") and s.endswith("]"):
        inner = s[len("union[") : -1]
        types_to_check = _split_type_args(inner)
        non_none = [
            t.strip()
            for t in types_to_check
            if t.strip().lower() not in {"none", "builtins.nonetype", "type(none)"}
        ]
        if not non_none:
            return True
        return all(_is_primitive_type(t.split("[")[0].strip()) for t in non_none)

    # Pipe syntax: str | int | None
    if "|" in s:
        parts = re.split(r"\s*\|\s*", s)
        if len(parts) > 1:
            non_none = [
                t.strip()
                for t in parts
                if t.strip().lower() not in {"none", "builtins.nonetype", "type(none)"}
            ]
            if not non_none:
                return True
            return all(_is_primitive_type(t.split("[")[0].strip()) for t in non_none)

    return False


def _to_jsonifyable(obj):
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    elif isinstance(obj, Port):
        v = obj.value
        return v if isinstance(v, (str, int, float, bool)) else "NonPrimitive"
    elif isinstance(obj, Node):
        return "NonPrimitive"
    elif isinstance(obj, (str, int, float, bool, type(None))):
        return obj
    return "NonPrimitive"


def _simple_name(tp: Any) -> str:
    if tp is None or tp is type(None):
        return "None"
    if tp is Any:
        return "Any"
    if isinstance(tp, type):
        return tp.__name__
    return str(tp)


def type_to_str(tp: Any) -> str:
    if tp is type:
        return "NonPrimitive"
    origin = get_origin(tp)
    if is_union(tp):
        args = get_args(tp)
        non_none = [a for a in args if a is not type(None)]
        if len(non_none) == 1 and len(args) != len(non_none):
            return f"Optional[{type_to_str(non_none[0])}]"
        return " | ".join(type_to_str(a) for a in args)
    if origin is typing.Callable:
        arg_t, ret_t = get_args(tp)
        args_str = "..." if arg_t is ... else ", ".join(type_to_str(a) for a in arg_t)
        return f"Callable[[{args_str}], {type_to_str(ret_t)}]"
    if origin is typing.Literal:
        return f"Literal[{', '.join(repr(v) for v in get_args(tp))}]"
    simple = {
        list: "list",
        dict: "dict",
        tuple: "tuple",
        set: "set",
        frozenset: "frozenset",
    }
    if origin in simple:
        name = simple[origin]
        args = get_args(tp)
        if origin is tuple and args == ((),):
            return "tuple[()]"
        if origin is tuple and len(args) == 2 and args[1] is ...:
            return f"tuple[{type_to_str(args[0])}, ...]"
        return f"{name}[{', '.join(type_to_str(a) for a in args)}]"
    if origin is not None:
        inner = ", ".join(type_to_str(a) for a in get_args(tp))
        return f"{type_to_str(origin)}[{inner}]" if inner else type_to_str(origin)
    return _simple_name(tp)


# ---------------------------------------------------------------------------
# GUI data builders
# ---------------------------------------------------------------------------


def _visible_input_ports(node: Node, hidden: frozenset = frozenset()) -> list:
    """Input ports the canvas shows, as ``(name, port)`` pairs.

    PortList declarations are bookkeeping — they carry the child labels, not a
    value — so they get no row and no handle.  Ports in *hidden* (see
    :func:`_swept_ports`) get none either, unless an edge is wired to them and
    needs the handle.  Every parallel array in GuiData is derived from this one
    sequence, which is what keeps row index and port identity in step for
    `change_node_value`.
    """
    return [
        (name, port)
        for name, port in node.inputs.ports.items()
        if not is_port_list_port(port) and not (name in hidden and not port.connected)
    ]


def _swept_ports(graph) -> dict:
    """``{template label: ports a sweep sets on it}``, for hiding on the canvas.

    A template reaches its sweep (``Map``, ``Reduce``) through a
    ``self`` edge, and the sweep names the ports it sets in its ``input_label``
    — comma-separated for several.  Those ports are overwritten for every
    cell, so a value typed into them on the template would silently do
    nothing; the canvas leaves them out instead.  Only a literal
    ``input_label`` counts: a wired one is not known until its source has run.
    """
    fed = {(e.target, e.targetHandle) for e in graph.edges}
    swept: dict = {}
    for edge in graph.edges:
        if edge.sourceHandle != "self":
            continue
        consumer = graph.nodes.get(edge.target)
        port = None if consumer is None else consumer.inputs.ports.get("input_label")
        if port is None or (edge.target, "input_label") in fed:
            continue
        if not isinstance(port.value, str):
            continue
        labels = {part.strip() for part in port.value.split(",") if part.strip()}
        if labels:
            swept[edge.source] = swept.get(edge.source, frozenset()) | labels
    return swept


def gui_data(
    node: Node,
    key: str | None = None,
    expanded: bool = False,
    hidden: frozenset = frozenset(),
) -> GuiData:
    label = key
    if node is None:
        return GuiData(label=label)
    visible = _visible_input_ports(node, hidden)
    port_types = [type_to_str(p.type) for _, p in visible]
    port_values = [p.value for _, p in visible]
    is_connected = [p.connected for _, p in visible]
    target_values = [
        NotData if connected else (NotData if v is NotData else _to_jsonifyable(v))
        for v, connected in zip(port_values, is_connected)
    ]
    target_types = [
        "NonPrimitive" if not _is_primitive_type(t) else t for t in port_types
    ]
    status = getattr(node, "last_run_status", "NotRun")
    is_group = isinstance(node, GroupNode)
    try:
        from aiflow.core.node import RESERVED_PORTS

        reserved_ports_active = [p for p in RESERVED_PORTS if p in node.inputs.keys()]
    except ImportError:
        reserved_ports_active = []
    return GuiData(
        label=label,
        source_labels=list(node.outputs.keys()) + ["self"],
        target_labels=[name for name, _ in visible],
        target_values=target_values,
        target_types=target_types,
        source_values=[NotData for _ in node.outputs.values()] + [status],
        source_types=[str(p.type) for p in node.outputs.values()] + ["Node"],
        expanded=expanded,
        target_connected=is_connected,
        is_group=is_group,
        reserved_ports_active=reserved_ports_active,
        isolate=bool(getattr(node, "isolate", False)),
        target_portlist=[getattr(p, "_portlist_parent", None) for _, p in visible],
        portlist_names=[
            name for name, port in node.inputs.ports.items() if is_port_list_port(port)
        ],
        status=status,
    )


def gui_data_expanded_group(node: Node, key: str | None = None) -> GuiData:
    """
    GuiData for an *expanded* GroupNode.

    Boundary ports are suppressed from the group node's own handle list
    because they are represented by BoundaryPortNode proxy nodes inside
    the group.  Only the run-status 'self' source port is retained so the
    toolbar still works correctly.

    Reserved ports (executor, store, debug) are NOT boundary ports and have
    no proxy representation inside the group, so they are kept as direct
    handles on the expanded group node.  Without them ELK receives an edge
    referencing a port that no node declares and throws JsonImportException.
    """
    status = getattr(node, "last_run_status", "NotRun")
    try:
        from aiflow.core.node import RESERVED_PORTS

        reserved_active = [
            (name, node.inputs.ports[name])
            for name in RESERVED_PORTS
            if name in node.inputs.ports
            and name not in getattr(node, "_input_boundaries", {})
        ]
    except ImportError:
        reserved_active = []
    target_values = [
        NotData if p.connected else _to_jsonifyable(p.value) for _, p in reserved_active
    ]
    target_types = [
        "NonPrimitive"
        if not _is_primitive_type(type_to_str(p.type))
        else type_to_str(p.type)
        for _, p in reserved_active
    ]
    return GuiData(
        label=key,
        source_labels=["self"],
        target_labels=[name for name, _ in reserved_active],
        target_values=target_values,
        target_types=target_types,
        source_values=[status],
        source_types=["Node"],
        expanded=True,
        target_connected=[p.connected for _, p in reserved_active],
        is_group=True,
        status=status,
    )


def _get_node_height(node: Node, hidden: frozenset = frozenset()) -> int:
    if isinstance(node, Graph) or node is None:
        return 250
    # Visible inputs only — a PortList declaration gets no row, so counting it
    # would leave a gap at the bottom of the node.  Must stay in step with the
    # JS side (CustomNode.tsx: HEADER_H / ROW_H / BOTTOM_P).
    n_ports = max(len(node.outputs.ports), len(_visible_input_ports(node, hidden)))
    # HEADER_HEIGHT=32  ROW_HEIGHT=24  BOTTOM_PAD=8
    return 32 + 24 * n_ports + 8


# ---------------------------------------------------------------------------
# Boundary port proxy helpers
# ---------------------------------------------------------------------------


def _is_portlist_boundary(group_node: "GroupNode", port_name: str) -> bool:
    """True when a group boundary port is a hidden PortList declaration.

    The declaration carries labels rather than a value, so nothing can connect
    to it — a proxy node for it would be a dead end.  Its children each get a
    boundary port of their own and are proxied normally.
    """
    gport = group_node.inputs.ports.get(port_name)
    return gport is not None and is_port_list_port(gport)


def _make_boundary_proxy_nodes(
    group_node: "GroupNode",
    group_label: str,
    node_width: int = 120,
) -> list[dict]:
    """
    Generate synthetic GUI node dicts representing the group boundary ports
    as visual proxy nodes inside an expanded GroupNode.
    """
    proxies: list[dict] = []
    proxy_height = 30

    for port_name, bp in getattr(group_node, "_input_boundaries", {}).items():
        if _is_portlist_boundary(group_node, port_name):
            continue
        proxy_id = f"{group_label}::input::{port_name}"
        proxies.append(
            {
                "id": proxy_id,
                "type": "boundaryPortNode",
                "parentId": group_label,
                "extent": "parent",
                "data": {
                    "label": port_name,
                    "is_input": True,
                    "group_label": group_label,
                    "internal_node": bp.internal_node_label,
                    "internal_port": bp.internal_port_name,
                    "source_labels": ["out"],
                    "target_labels": ["in"],
                },
                "position": {"x": 0, "y": 0},
                "style": {
                    "width": node_width,
                    "height": proxy_height,
                    "background": "rgba(99,102,241,0.08)",
                    "border": "1px dashed #6366f1",
                    "borderRadius": "6px",
                    "fontSize": "11px",
                    "padding": "0",
                },
                "sourcePosition": "right",
                "targetPosition": "left",
                "width": node_width,
                "height": proxy_height,
            }
        )

    for port_name, bp in getattr(group_node, "_output_boundaries", {}).items():
        proxy_id = f"{group_label}::output::{port_name}"
        proxies.append(
            {
                "id": proxy_id,
                "type": "boundaryPortNode",
                "parentId": group_label,
                "extent": "parent",
                "data": {
                    "label": port_name,
                    "is_input": False,
                    "group_label": group_label,
                    "internal_node": bp.internal_node_label,
                    "internal_port": bp.internal_port_name,
                    "source_labels": ["out"],
                    "target_labels": ["in"],
                },
                "position": {"x": 0, "y": 0},
                "style": {
                    "width": node_width,
                    "height": proxy_height,
                    "background": "rgba(99,102,241,0.08)",
                    "border": "1px dashed #6366f1",
                    "borderRadius": "6px",
                    "fontSize": "11px",
                    "padding": "0",
                },
                "sourcePosition": "right",
                "targetPosition": "left",
                "width": node_width,
                "height": proxy_height,
            }
        )

    return proxies


def _make_boundary_proxy_edges(
    group_node: "GroupNode",
    group_label: str,
    base_id: int,
) -> list[dict]:
    """
    Generate synthetic dashed edges connecting boundary proxy nodes to their
    corresponding child node ports inside an expanded GroupNode.

    When the internal child node is itself an expanded GroupNode, the edge
    is redirected to that child's input/output proxy node instead of
    directly to the child node (which has no port handles when expanded).
    """
    synthetic: list[dict] = []
    eid = base_id

    PROXY_STYLE = {
        "strokeWidth": 1.5,
        "stroke": "#6366f1",
        "strokeDasharray": "5 3",
        "opacity": 0.7,
    }

    try:
        from aiflow.core import GroupNode as _GN
    except Exception:
        _GN = None

    for port_name, bp in getattr(group_node, "_input_boundaries", {}).items():
        if _is_portlist_boundary(group_node, port_name):
            continue
        proxy_id = f"{group_label}::input::{port_name}"

        # If the internal child is an expanded GroupNode, connect to its
        # input proxy instead of directly to the node (which has no handles).
        child_node = group_node.subgraph.nodes.get(bp.internal_node_label)
        if (
            _GN is not None
            and isinstance(child_node, _GN)
            and getattr(child_node, "expanded", False)
        ):
            tgt_node = f"{bp.internal_node_label}::input::{bp.internal_port_name}"
            tgt_handle = "in"
        else:
            tgt_node = bp.internal_node_label
            tgt_handle = bp.internal_port_name

        synthetic.append(
            {
                "id": str(eid),
                "source": proxy_id,
                "sourceHandle": "out",
                "target": tgt_node,
                "targetHandle": tgt_handle,
                "style": PROXY_STYLE,
            }
        )
        eid += 1

    # Extra child ports sharing the same alias as the primary boundary port
    # (populated when the same @group_node parameter feeds multiple children).
    for port_name, extras in getattr(
        group_node, "_extra_exposed_input_map", {}
    ).items():
        if _is_portlist_boundary(group_node, port_name):
            continue
        proxy_id = f"{group_label}::input::{port_name}"
        for child_label, child_port_name in extras:
            child_node = group_node.subgraph.nodes.get(child_label)
            if (
                _GN is not None
                and isinstance(child_node, _GN)
                and getattr(child_node, "expanded", False)
            ):
                tgt_node = f"{child_label}::input::{child_port_name}"
                tgt_handle = "in"
            else:
                tgt_node = child_label
                tgt_handle = child_port_name

            synthetic.append(
                {
                    "id": str(eid),
                    "source": proxy_id,
                    "sourceHandle": "out",
                    "target": tgt_node,
                    "targetHandle": tgt_handle,
                    "style": PROXY_STYLE,
                }
            )
            eid += 1

    for port_name, bp in getattr(group_node, "_output_boundaries", {}).items():
        proxy_id = f"{group_label}::output::{port_name}"

        # If the internal child is an expanded GroupNode, connect from its
        # output proxy instead of directly from the node.
        child_node = group_node.subgraph.nodes.get(bp.internal_node_label)
        if (
            _GN is not None
            and isinstance(child_node, _GN)
            and getattr(child_node, "expanded", False)
        ):
            src_node = f"{bp.internal_node_label}::output::{bp.internal_port_name}"
            src_handle = "out"
        else:
            src_node = bp.internal_node_label
            src_handle = bp.internal_port_name

        synthetic.append(
            {
                "id": str(eid),
                "source": src_node,
                "sourceHandle": src_handle,
                "target": proxy_id,
                "targetHandle": "in",
                "style": PROXY_STYLE,
            }
        )
        eid += 1

    return synthetic


def _make_exposed_port_edges(
    group_node: "GroupNode",
    group_label: str,
    base_id: int,
) -> list[dict]:
    """
    Generate synthetic edges for EXPOSED boundary ports that connect via
    ``_exposed_input_map`` / ``_exposed_output_map`` rather than real edges.

    These arise when a GroupNode child has unconnected ports that were
    exposed on the parent group surface.  When the child itself is an
    expanded GroupNode, the parent's proxy must connect to the child's
    proxy rather than directly to a child node port.

    Input exposed:
        parent::input::port[out] ──► child::input::port[in]

    Output exposed:
        child::output::port[out] ──► parent::output::port[in]
    """
    synthetic: list[dict] = []
    eid = base_id

    EXPOSED_STYLE = {
        "strokeWidth": 1.5,
        "stroke": "#6366f1",
        "strokeDasharray": "5 3",
        "opacity": 0.7,
    }

    try:
        from aiflow.core import GroupNode as _GN
    except Exception:
        return synthetic

    # Input exposed: parent proxy → child proxy
    for gport_name, (child_label, child_port_name) in getattr(
        group_node, "_exposed_input_map", {}
    ).items():
        child_node = group_node.subgraph.nodes.get(child_label)
        if child_node is None:
            continue
        if not (isinstance(child_node, _GN) and getattr(child_node, "expanded", False)):
            continue
        if _is_portlist_boundary(group_node, gport_name):
            continue
        src_proxy = f"{group_label}::input::{gport_name}"
        tgt_proxy = f"{child_label}::input::{child_port_name}"
        synthetic.append(
            {
                "id": str(eid),
                "source": src_proxy,
                "sourceHandle": "out",
                "target": tgt_proxy,
                "targetHandle": "in",
                "style": EXPOSED_STYLE,
            }
        )
        eid += 1

    # Output exposed: child proxy → parent proxy
    for gport_name, (child_label, child_port_name) in getattr(
        group_node, "_exposed_output_map", {}
    ).items():
        child_node = group_node.subgraph.nodes.get(child_label)
        if child_node is None:
            continue
        if not (isinstance(child_node, _GN) and getattr(child_node, "expanded", False)):
            continue
        src_proxy = f"{child_label}::output::{child_port_name}"
        tgt_proxy = f"{group_label}::output::{gport_name}"
        synthetic.append(
            {
                "id": str(eid),
                "source": src_proxy,
                "sourceHandle": "out",
                "target": tgt_proxy,
                "targetHandle": "in",
                "style": EXPOSED_STYLE,
            }
        )
        eid += 1

    return synthetic


# ---------------------------------------------------------------------------
# _collect_expanded_subgraph_nodes
# ---------------------------------------------------------------------------


def _collect_expanded_subgraph_nodes(group_node: "GroupNode") -> list:
    """
    Recursively collect all nodes that should be visible from an expanded
    GroupNode, including nodes from nested expanded GroupNodes.
    """
    result = []
    try:
        subgraph_order = group_node.subgraph.topological_sort()
    except Exception:
        subgraph_order = list(group_node.subgraph.nodes.values())

    for node in subgraph_order:
        result.append(node)
        if isinstance(node, GroupNode) and getattr(node, "expanded", False):
            result.extend(_collect_expanded_subgraph_nodes(node))

    return result


def _find_node_in_subgraphs(graph: "Graph", label, _GN) -> object | None:
    """Search for a node by label inside all subgraphs recursively."""
    if isinstance(label, str):
        for grp in graph.nodes.values():
            if isinstance(grp, _GN):
                node = grp.subgraph.nodes.get(label)
                if node is not None:
                    return node
                result = _find_node_in_subgraphs(grp.subgraph, label, _GN)
                if result is not None:
                    return result
    return None


def _resolve_parent_label(node, graph: "Graph", _GN) -> str | None:
    """
    Find the label of the nearest expanded ancestor GroupNode for a given
    node. Returns None if the node has no expanded parent.
    """
    if _GN is None:
        return None

    raw_parent = getattr(node, "parent", None)
    if raw_parent is None:
        return None

    parent_node = (
        graph.nodes.get(raw_parent) if isinstance(raw_parent, str) else raw_parent
    )

    if parent_node is None:
        parent_node = _find_node_in_subgraphs(graph, raw_parent, _GN)

    if parent_node is None:
        return None

    parent_label = getattr(parent_node, "label", None)

    if isinstance(parent_node, _GN) and getattr(parent_node, "expanded", False):
        return parent_label

    return None


# ---------------------------------------------------------------------------
# _nodes_to_gui
# ---------------------------------------------------------------------------


def _nodes_to_gui(graph: Graph, remove_none=True, drop_positions: dict | None = None):
    try:
        from aiflow.core import GroupNode as _GN
    except ImportError:
        _GN = None

    node_width = 280
    sorted_nodes = graph.topological_sort()

    if _GN is not None:
        ordered, visited = [], set()

        def _add(node):
            if node.label in visited:
                return
            p = getattr(node, "parent", None)
            if isinstance(p, _GN):
                _add(p)
            ordered.append(node)
            visited.add(node.label)

        for n in sorted_nodes:
            _add(n)
        sorted_nodes = ordered

        # Collect nodes from ALL expanded groups recursively
        existing = {n.label for n in sorted_nodes}
        for grp in list(graph.nodes.values()):
            if isinstance(grp, _GN) and getattr(grp, "expanded", False):
                for node in _collect_expanded_subgraph_nodes(grp):
                    if node.label not in existing:
                        sorted_nodes.append(node)
                        existing.add(node.label)

    rows = []
    _child_idx: dict[str, int] = {}  # parent_label → next child slot index
    swept = _swept_ports(graph)
    for i, node in enumerate(sorted_nodes):
        # Skip nodes whose parent group is collapsed
        raw_parent = getattr(node, "parent", None)
        if raw_parent is not None:
            parent_node = (
                graph.nodes.get(raw_parent)
                if isinstance(raw_parent, str)
                else raw_parent
            )
            if (
                _GN is not None
                and isinstance(parent_node, _GN)
                and not getattr(parent_node, "expanded", False)
            ):
                continue

        k = node.label
        pos_x = i * (node_width + 20)

        hidden = swept.get(k, frozenset())
        style = GuiStyle(width=node_width, height=_get_node_height(node, hidden))
        if isinstance(node, GroupNode):
            style.backgroundColor = "rgba(251,191,36,0.10)"
            style.border = "2px solid rgba(251,191,36,0.6)"
            style.boxShadow = "0 2px 10px rgba(251,191,36,0.15)"
        elif hasattr(node, "node_type"):
            if node.node_type == "out_dataclass_node":
                style.backgroundColor = "rgba(167,243,208,0.15)"
                style.border = "2px solid rgba(52,211,153,0.5)"
                style.boxShadow = "0 2px 10px rgba(52,211,153,0.12)"
            elif node.node_type == "inp_dataclass_node":
                style.backgroundColor = "rgba(147,197,253,0.15)"
                style.border = "2px solid rgba(59,130,246,0.5)"
                style.boxShadow = "0 2px 10px rgba(59,130,246,0.12)"
        else:
            # Regular function nodes — subtle indigo accent
            style.border = "2px solid #e2e8f0"
            style.boxShadow = "0 2px 8px rgba(0,0,0,0.06)"

        is_expanded_group = (
            _GN is not None
            and isinstance(node, _GN)
            and getattr(node, "expanded", False)
        )

        if is_expanded_group:
            node_data = asdict(gui_data_expanded_group(node, key=k))
            # Size the container to fit all children side-by-side plus padding.
            n_children = len(node.subgraph.nodes)
            child_h = max(
                (_get_node_height(c) for c in node.subgraph.nodes.values()),
                default=200,
            )
            style.width = max(node_width, 20 + n_children * (node_width + 20) + 20)
            style.height = 40 + child_h + 20  # top-pad + tallest child + bottom-pad
        else:
            node_data = asdict(
                gui_data(
                    node,
                    key=k,
                    expanded=getattr(node, "expanded", False),
                    hidden=hidden,
                )
            )

        gui_node = GuiNode(
            id=k,
            data=node_data,
            position={"x": pos_x, "y": 0},
            style=style,
        )

        parent_label = _resolve_parent_label(node, graph, _GN)
        if parent_label is None and _GN is not None:
            # Fallback: search boundary node lists of expanded groups
            for grp in graph.nodes.values():
                if not (isinstance(grp, _GN) and getattr(grp, "expanded", False)):
                    continue
                boundary_nodes = {
                    bp.internal_node_label
                    for bp in getattr(grp, "_input_boundaries", {}).values()
                } | {
                    bp.internal_node_label
                    for bp in getattr(grp, "_output_boundaries", {}).values()
                }
                if k in boundary_nodes:
                    parent_label = grp.label
                    break

        if parent_label is not None and graph.nodes.get(parent_label) is not None:
            gui_node.parentId = parent_label
            gui_node.extent = "parent"
            # Position is relative to the parent container, not the canvas.
            # Override the global sequential pos_x (which would place the node
            # far outside the parent's bounds) with a parent-local position.
            cidx = _child_idx.get(parent_label, 0)
            _child_idx[parent_label] = cidx + 1
            gui_node.position = {"x": 20 + cidx * (node_width + 20), "y": 40}

        node_dict = asdict(gui_node)

        # Place a node that was just dropped or pasted onto the canvas
        # where it landed; only the push that draws it carries the position.
        if drop_positions and k in drop_positions:
            node_dict["position"] = drop_positions[k]
            node_dict["_use_drop_position"] = True

        rows.append(node_dict)

        # Inject boundary proxy nodes for expanded GroupNodes
        if is_expanded_group:
            proxy_nodes = _make_boundary_proxy_nodes(node, k)
            rows.extend(proxy_nodes)

    return _NodesGUIResult(rows)


# ---------------------------------------------------------------------------
# _edges_to_gui
# ---------------------------------------------------------------------------


def _edges_to_gui(graph, remove_none=True, _log=None):
    """
    Build the list of edge dicts for the GUI.

    Parameters
    ----------
    _log : callable | None
        Optional logging callback ``_log(level, message)``.
        Pass ``self._add_log_entry`` from PyironFlowWidget to route
        debug output to the GUI log panel.
    """

    def _dbg(msg: str):
        if _log is not None:
            _log("info", msg)

    edges = []
    collapsed = set()
    try:
        from aiflow.core import GroupNode as _GN
    except Exception:
        _GN = None

    def _collect_hidden(node, parent_collapsed=False):
        hidden = set()
        is_collapsed = parent_collapsed or (
            isinstance(node, _GN) and not getattr(node, "expanded", False)
        )
        if isinstance(node, _GN):
            if is_collapsed:
                hidden.update(node.subgraph.nodes.keys())
            for child in node.subgraph.nodes.values():
                hidden.update(_collect_hidden(child, is_collapsed))
        return hidden

    if _GN is not None:
        for n in graph.nodes.values():
            collapsed.update(_collect_hidden(n))

    # Top-level nodes are always visible. If an inner node inside a collapsed
    # group happens to share a label with a top-level node, do NOT treat the
    # top-level node as hidden — only the inner node is collapsed.
    collapsed -= set(graph.nodes.keys())

    # ── Collect all expanded groups and their parent relationships ─────────
    all_expanded_groups: dict[str, object] = {}
    child_of: dict[str, str | None] = {}

    if _GN is not None:
        for node in graph.nodes.values():
            if isinstance(node, _GN) and getattr(node, "expanded", False):
                raw_parent = getattr(node, "parent", None)
                parent_label = (
                    raw_parent
                    if isinstance(raw_parent, str)
                    else (
                        getattr(raw_parent, "label", None)
                        if raw_parent is not None
                        else None
                    )
                )
                all_expanded_groups[node.label] = node
                child_of[node.label] = parent_label

                def _recurse(g, parent_lbl):
                    for n in g.nodes.values():
                        if isinstance(n, _GN) and getattr(n, "expanded", False):
                            all_expanded_groups[n.label] = n
                            child_of[n.label] = parent_lbl
                            _recurse(n.subgraph, n.label)

                _recurse(node.subgraph, node.label)

    _dbg(f"[_edges_to_gui] all_expanded_groups: {list(all_expanded_groups.keys())}")
    _dbg(f"[_edges_to_gui] child_of: {child_of}")

    # ── Top-level expanded groups ─────────────────────────────────────────
    # Only these are entry points for _emit_subgraph_edges.
    top_level_expanded = {
        label
        for label, parent in child_of.items()
        if parent is None or parent not in all_expanded_groups
    }
    _dbg(f"[_edges_to_gui] top_level_expanded: {top_level_expanded}")

    # ── Direct children of each expanded group ────────────────────────────
    direct_children_of: dict[str, set] = {}
    for grp_label, grp_node in all_expanded_groups.items():
        direct_children_of[grp_label] = set(grp_node.subgraph.nodes.keys())

    _dbg(
        "[_edges_to_gui] direct_children_of: "
        + str({k: sorted(v) for k, v in direct_children_of.items()})
    )

    # ── Proxy reroute maps ────────────────────────────────────────────────
    #
    # proxy_src_reroute : (group_label, port_name) → proxy_node_id
    #   When an edge's SOURCE is an expanded group's output boundary port.
    #
    # proxy_tgt_reroute : (group_label, port_name) → proxy_node_id
    #   When an edge's TARGET is an expanded group's input boundary port.
    #
    # Input boundary ports also appear as SOURCES in boundary edges
    # (group_label[port] → child[port]), so they need proxy_src_reroute too.
    proxy_src_reroute: dict[tuple, str] = {}
    proxy_tgt_reroute: dict[tuple, str] = {}

    for grp_label, grp_node in all_expanded_groups.items():
        for port_name in getattr(grp_node, "_output_boundaries", {}):
            proxy_src_reroute[(grp_label, port_name)] = (
                f"{grp_label}::output::{port_name}"
            )
        for port_name in getattr(grp_node, "_input_boundaries", {}):
            proxy_tgt_reroute[(grp_label, port_name)] = (
                f"{grp_label}::input::{port_name}"
            )
            # Input boundary edges flow FROM the group node TO a child node,
            # so they also need a src_reroute entry.
            proxy_src_reroute[(grp_label, port_name)] = (
                f"{grp_label}::input::{port_name}"
            )

    _dbg(
        f"[_edges_to_gui] proxy_src_reroute: "
        f"{[str(k) for k in proxy_src_reroute.keys()]}"
    )
    _dbg(
        f"[_edges_to_gui] proxy_tgt_reroute: "
        f"{[str(k) for k in proxy_tgt_reroute.keys()]}"
    )

    # ── Helper: is edge internal to any single expanded group? ────────────
    def _is_internal_to_any(src: str, tgt: str) -> bool:
        """
        Return True if both src and tgt are direct children of the SAME
        expanded group — meaning this edge belongs in subgraph.edges and
        must not be emitted from the top-level loop.

        Proxy node ids (containing '::') are never treated as internal.
        """
        if "::" in src or "::" in tgt:
            return False
        for children in direct_children_of.values():
            if src in children and tgt in children:
                return True
        return False

    def _is_internal_to_nested(src: str, tgt: str, grp_label: str) -> bool:
        """
        Return True if both src and tgt are direct children of an expanded
        group that is itself a direct child of grp_label.

        Used in _emit_subgraph_edges to skip edges that will be emitted
        by a deeper recursion level.
        """
        if "::" in src or "::" in tgt:
            return False
        nested_expanded = {
            child_label
            for child_label in direct_children_of.get(grp_label, set())
            if child_label in all_expanded_groups
        }
        for nested_label in nested_expanded:
            children = direct_children_of.get(nested_label, set())
            if src in children and tgt in children:
                return True
        return False

    def _apply_proxy_reroute(d: dict) -> dict:
        """Redirect edge endpoints that reference expanded group ports."""
        src_key = (d["source"], d["sourceHandle"])
        tgt_key = (d["target"], d["targetHandle"])
        changed = False
        if src_key in proxy_src_reroute:
            d["source"] = proxy_src_reroute[src_key]
            d["sourceHandle"] = "out"
            changed = True
        if tgt_key in proxy_tgt_reroute:
            d["target"] = proxy_tgt_reroute[tgt_key]
            d["targetHandle"] = "in"
            changed = True
        if changed:
            _dbg(
                f"[_edges_to_gui] REROUTED → "
                f"{d['source']}[{d['sourceHandle']}] "
                f"→ {d['target']}[{d['targetHandle']}]"
            )
        return d

    # ── Top-level edges ───────────────────────────────────────────────────
    _dbg(f"[_edges_to_gui] processing {len(graph.edges)} top-level edges")
    for i, edge in enumerate(graph.edges):
        if edge.source in collapsed or edge.target in collapsed:
            _dbg(
                f"[_edges_to_gui]   edge[{i}] SKIP(collapsed): "
                f"{edge.source}→{edge.target}"
            )
            continue

        internal = _is_internal_to_any(edge.source, edge.target)
        _dbg(
            f"[_edges_to_gui]   edge[{i}]: "
            f"{edge.source}[{edge.sourceHandle}]"
            f"→{edge.target}[{edge.targetHandle}] "
            f"internal={internal}"
        )
        if internal:
            continue

        d = edge.asdict()
        d["id"] = i
        d["style"] = {"strokeWidth": 2, "stroke": "#6366f1"}
        d = _apply_proxy_reroute(d)
        edges.append(d)

    # ── Recursively emit subgraph edges and proxy edges ───────────────────
    def _emit_subgraph_edges(grp_node):
        grp_label = grp_node.label
        _dbg(
            f"[_edges_to_gui] _emit_subgraph_edges({grp_label}): "
            f"{len(grp_node.subgraph.edges)} sub-edges"
        )

        # ── Internal subgraph edges ───────────────────────────────────────────
        for sub_edge in grp_node.subgraph.edges:
            skip = _is_internal_to_nested(sub_edge.source, sub_edge.target, grp_label)
            _dbg(
                f"[_edges_to_gui]   sub_edge: "
                f"{sub_edge.source}[{sub_edge.sourceHandle}]"
                f"→{sub_edge.target}[{sub_edge.targetHandle}] "
                f"skip_nested={skip}"
            )
            if skip:
                continue
            d = sub_edge.asdict()
            d["id"] = len(edges)
            d["style"] = {"strokeWidth": 2, "stroke": "#6366f1"}
            d = _apply_proxy_reroute(d)
            edges.append(d)

        # ── Synthetic proxy edges (child ↔ proxy, expanded-child aware) ───────
        proxy_edges = _make_boundary_proxy_edges(
            grp_node, grp_label, base_id=len(edges)
        )
        _dbg(f"[_edges_to_gui]   proxy_edges({grp_label}): {len(proxy_edges)}")
        edges.extend(proxy_edges)

        # NOTE: _make_exposed_port_edges is NOT called here.
        # _make_boundary_proxy_edges handles expanded child GroupNodes by
        # redirecting to their proxy nodes, making the exposed edge redundant.

        # ── Recurse into nested expanded groups ───────────────────────────────
        for child in grp_node.subgraph.nodes.values():
            if isinstance(child, _GN) and getattr(child, "expanded", False):
                _emit_subgraph_edges(child)

    if _GN is not None:
        for node in graph.nodes.values():
            if (
                isinstance(node, _GN)
                and getattr(node, "expanded", False)
                and node.label not in collapsed
                and node.label in top_level_expanded
            ):
                _emit_subgraph_edges(node)

    _dbg(f"[_edges_to_gui] final: {len(edges)} edges")
    for i, e in enumerate(edges):
        _dbg(
            f"[_edges_to_gui]   out[{i}]: "
            f"{e['source']}[{e['sourceHandle']}]"
            f"→{e['target']}[{e['targetHandle']}]"
        )

    return edges


# ---------------------------------------------------------------------------
# validate_gui_consistency
# ---------------------------------------------------------------------------


def validate_gui_consistency(graph: Graph) -> List[str]:
    nodes = _nodes_to_gui(graph) or []
    edges = _edges_to_gui(graph, _log=None) or []
    node_dict = {n["id"]: n for n in nodes}
    errors: List[str] = []

    # ── Build the collapsed set ───────────────────────────────────────────
    collapsed = set()
    try:
        from aiflow.core import GroupNode as _GN
    except Exception:
        _GN = None

    def _collect_hidden(node, parent_collapsed=False):
        hidden = set()
        is_collapsed = parent_collapsed or (
            isinstance(node, _GN) and not getattr(node, "expanded", False)
        )
        if isinstance(node, _GN):
            if is_collapsed:
                hidden.update(node.subgraph.nodes.keys())
            for child in node.subgraph.nodes.values():
                hidden.update(_collect_hidden(child, is_collapsed))
        return hidden

    if _GN is not None:
        for n in graph.nodes.values():
            collapsed.update(_collect_hidden(n))

    # Top-level nodes are always visible (same rationale as in _edges_to_gui).
    collapsed -= set(graph.nodes.keys())

    # ── Parent ordering check ─────────────────────────────────────────────
    node_order = [n["id"] for n in nodes]
    index_map = {nid: i for i, nid in enumerate(node_order)}
    for nid, node in node_dict.items():
        pid = node.get("parentId")
        if pid and pid in index_map and index_map[pid] >= index_map[nid]:
            errors.append(f"Parent '{pid}' appears after child '{nid}'.")

    # ── Edge endpoint validation ──────────────────────────────────────────
    for edge in edges:
        src, tgt = edge.get("source"), edge.get("target")
        sh, th = edge.get("sourceHandle"), edge.get("targetHandle")

        # Skip synthetic boundary proxy edges
        is_proxy_src = "::" in (src or "")
        is_proxy_tgt = "::" in (tgt or "")
        if is_proxy_src or is_proxy_tgt:
            continue

        if src not in node_dict and src not in collapsed:
            errors.append(f"Edge source '{src}' does not exist.")
        if tgt not in node_dict and tgt not in collapsed:
            errors.append(f"Edge target '{tgt}' does not exist.")
        if src not in node_dict or tgt not in node_dict:
            continue

        src_labels = set(node_dict[src]["data"].get("source_labels", []))
        tgt_labels = set(node_dict[tgt]["data"].get("target_labels", []))
        if src_labels and sh not in src_labels:
            errors.append(f"source handle '{sh}' not in '{src}'.")
        if tgt_labels and th not in tgt_labels:
            errors.append(f"target handle '{th}' not in '{tgt}'.")

    return errors


# ---------------------------------------------------------------------------
# Output capture helpers
# ---------------------------------------------------------------------------


def _is_ipywidget(obj) -> bool:
    """
    Return True if obj is a Jupyter widget.

    Two-stage check:
    1. isinstance(obj, ipywidgets.Widget)
    2. Duck-type fallback — has both _ipython_display_ and comm.
    """
    try:
        if isinstance(obj, ipyw.Widget):
            return True
    except Exception:
        pass
    if callable(getattr(obj, "_ipython_display_", None)) and hasattr(obj, "comm"):
        return True
    return False


def _try_widget_repr(obj) -> list:
    """
    Extract a static representation from a non-widget object.

    Strategy
    --------
    1. Try _repr_html_().
    2. Try repr() as text/plain.
    3. Return [].
    """
    html_repr = getattr(obj, "_repr_html_", None)
    if callable(html_repr):
        try:
            html = html_repr()
            if html:
                return [{"mime_type": "text/html", "data": html, "metadata": {}}]
        except Exception:
            pass
    try:
        text = repr(obj)
        if text:
            return [{"mime_type": "text/plain", "data": text, "metadata": {}}]
    except Exception:
        pass
    return []


def _is_nglview_widget(obj) -> bool:
    """Return True if obj is an nglview NGLWidget (module-name check, no import)."""
    try:
        t = type(obj)
        return t.__name__ == "NGLWidget" and "nglview" in (t.__module__ or "")
    except Exception:
        return False


#: Copied here from frontend/node_modules by the frontend build (`npm run build`).
_NGL_JS = pathlib.Path(__file__).parent / "static" / "ngl.js"
_NGL_JS_SOURCE: str | None = None


def _get_ngl_js() -> str | None:
    """Return NGL.js source code from the package's static directory."""
    global _NGL_JS_SOURCE
    if _NGL_JS_SOURCE is None and _NGL_JS.is_file():
        _NGL_JS_SOURCE = _NGL_JS.read_text(encoding="utf-8")
    return _NGL_JS_SOURCE


def _nglview_to_html(widget) -> tuple:
    """Build a compact NGL.js HTML page by replaying the nglview message archive.

    NGL.js is embedded inline (read from the package's static/ngl.js) so the
    page works inside JupyterLab's iframe without any CDN or CSP issues.

    Returns (html_string, error_message). On success error_message is None;
    on failure html_string is None.
    """
    try:
        import json as _json

        ngl_js = _get_ngl_js()
        if not ngl_js:
            return (
                None,
                "ngl.js not found — run: cd frontend && npm install && npm run build",
            )

        archive = list(getattr(widget, "_ngl_msg_archive", []))
        if not archive:
            return None, "Empty _ngl_msg_archive"

        max_frame = int(getattr(widget, "max_frame", 0) or 0)
        is_traj = max_frame > 0

        bg = (getattr(widget, "background", None) or "white").strip("'\"") or "white"
        camera_type = "perspective"
        load_msg = None
        repr_cmds = []  # (repr_type, params_dict)
        shape_cmds = []  # (name, primitives_list)
        orient_matrix = None

        for msg in archive:
            target = msg.get("target", "")
            method = msg.get("methodName", "")
            args = msg.get("args", [])
            kwargs = msg.get("kwargs", {})

            if target == "Stage" and method == "loadFile":
                if load_msg is None:
                    load_msg = msg
            elif target == "compList" and method == "addRepresentation":
                repr_type = args[0] if args else "ball+stick"
                repr_cmds.append((repr_type, kwargs or {}))
            elif target == "Widget" and method == "addShape":
                if len(args) >= 2:
                    shape_cmds.append((args[0], args[1]))
            elif target == "Stage" and method == "setParameters":
                camera_type = kwargs.get("cameraType", camera_type)
            elif target == "viewerControls" and method == "orient":
                orient_matrix = args[0] if args else None

        if load_msg is None:
            return None, "No loadFile message in archive"

        blob_arg = load_msg.get("args", [{}])[0] if load_msg.get("args") else {}
        structure_data = blob_arg.get("data", "")
        ext = load_msg.get("kwargs", {}).get("ext", "pdb")

        if not structure_data:
            return None, "Empty structure data in loadFile message"

        # ── For trajectories: rebuild a full multi-model PDB from every frame ──
        # The archive loadFile blob only contains frame 0.  Frames 1+ are held
        # in the nglview trajectory adapter and streamed live over the comm.
        # We extract them directly from the ASE trajectory object.
        if is_traj:
            trajlist = getattr(widget, "_trajlist", [])
            if trajlist:
                try:
                    from io import StringIO as _StringIO

                    from ase.io import write as _ase_write

                    adapter = trajlist[0]
                    ase_traj = getattr(adapter, "trajectory", None)
                    if ase_traj is not None:
                        frames = list(ase_traj)
                        buf = _StringIO()
                        _ase_write(buf, frames, format="proteindatabank")
                        structure_data = buf.getvalue()
                except Exception:
                    pass  # fall back to frame-0-only PDB from archive

        # Build JS lines for representations
        repr_js = ""
        for rtype, params in repr_cmds:
            repr_js += f"  comp.addRepresentation({_json.dumps(rtype)}, {_json.dumps(params)});\n"
        if not repr_js.strip():
            repr_js = "  comp.addRepresentation('ball+stick');\n"

        # Build JS for shapes (axes arrows + labels)
        shapes_js = ""
        for sname, primitives in shape_cmds:
            if not isinstance(primitives, list):
                continue
            safe = sname.replace("-", "").replace(" ", "_")
            shapes_js += f"  var shape_{safe} = new NGL.Shape({_json.dumps(sname)});\n"
            for prim in primitives:
                if not isinstance(prim, list) or not prim:
                    continue
                ptype = prim[0]
                if ptype == "arrow" and len(prim) >= 5:
                    p1, p2, col, rad = prim[1], prim[2], prim[3], prim[4]
                    shapes_js += f"  shape_{safe}.addArrow({_json.dumps(p1)},{_json.dumps(p2)},{_json.dumps(col)},{_json.dumps(rad)});\n"
                elif ptype == "text" and len(prim) >= 5:
                    pos, col, sz, txt = prim[1], prim[2], prim[3], prim[4]
                    shapes_js += f"  shape_{safe}.addText({_json.dumps(pos)},{_json.dumps(col)},{_json.dumps(sz)},{_json.dumps(txt)});\n"
            shapes_js += (
                f"  var sc_{safe} = stage.addComponentFromObject(shape_{safe});\n"
            )
            shapes_js += f"  sc_{safe}.addRepresentation('buffer');\n"

        orient_js = (
            f"  stage.viewerControls.orient({_json.dumps(orient_matrix)});"
            if orient_matrix
            else "  stage.autoView();"
        )

        structure_json = _json.dumps(structure_data)

        # ── Trajectory player HTML + JS (only when max_frame > 0) ─────────
        player_html = ""
        player_js = ""
        traj_setup_js = ""
        if is_traj:
            n_frames = max_frame + 1
            player_html = f"""<div id="ngl-player" style="position:absolute;bottom:10px;left:50%;transform:translateX(-50%);
  background:rgba(0,0,0,0.55);color:#fff;border-radius:6px;padding:5px 10px;
  display:flex;align-items:center;gap:8px;font-family:sans-serif;font-size:13px;white-space:nowrap;">
  <button id="ngl-prev" style="background:none;border:none;color:#fff;cursor:pointer;font-size:15px;">&#9664;</button>
  <button id="ngl-play" style="background:none;border:none;color:#fff;cursor:pointer;font-size:15px;">&#9654;</button>
  <button id="ngl-next" style="background:none;border:none;color:#fff;cursor:pointer;font-size:15px;">&#9654;&#9654;</button>
  <input id="ngl-slider" type="range" min="0" max="{max_frame}" value="0" style="width:130px;cursor:pointer;">
  <span id="ngl-label">1/{n_frames}</span>
</div>"""
            traj_setup_js = "  comp.addTrajectory();\n  _nglTraj=comp.trajList[0];\n"
            player_js = f"""
var _nglTraj=null,_nglPlaying=false,_nglTimer=null,_nglFrame=0;
var _nglMaxFrame={max_frame};
function _nglGoto(n){{
  _nglFrame=Math.max(0,Math.min(n,_nglMaxFrame));
  if(_nglTraj){{_nglTraj.setFrame(_nglFrame);}}
  document.getElementById('ngl-slider').value=_nglFrame;
  document.getElementById('ngl-label').textContent=(_nglFrame+1)+'/{n_frames}';
}}
function _nglToggle(){{
  if(_nglPlaying){{
    clearInterval(_nglTimer);_nglTimer=null;_nglPlaying=false;
    document.getElementById('ngl-play').innerHTML='&#9654;';
  }}else{{
    _nglPlaying=true;
    document.getElementById('ngl-play').innerHTML='&#9646;&#9646;';
    _nglTimer=setInterval(function(){{_nglGoto((_nglFrame+1)%(_nglMaxFrame+1));}},100);
  }}
}}
document.getElementById('ngl-play').addEventListener('click',_nglToggle);
document.getElementById('ngl-prev').addEventListener('click',function(){{_nglGoto(_nglFrame-1);}});
document.getElementById('ngl-next').addEventListener('click',function(){{_nglGoto(_nglFrame+1);}});
document.getElementById('ngl-slider').addEventListener('input',function(){{_nglGoto(parseInt(this.value));}});"""

        html = f"""<!DOCTYPE html>
<html>
<head>
<meta charset="UTF-8">
<style>
html,body{{margin:0;padding:0;width:100%;height:100%;overflow:hidden;background:{bg}}}
#ngl-wrap{{position:relative;width:100%;height:100%}}
#viewport{{width:100%;height:100%}}
</style>
</head>
<body>
<div id="ngl-wrap">
<div id="viewport"></div>
{player_html}
</div>
<script>{ngl_js}</script>
<script>
var comp;
var stage=new NGL.Stage("viewport",{{backgroundColor:"{bg}",cameraType:"{camera_type}"}});
var data={structure_json};
stage.loadFile(new Blob([data],{{type:"text/plain"}}),{{ext:"{ext}",defaultRepresentation:false,asTrajectory:{_json.dumps(is_traj)}}}).then(function(c){{
  comp=c;
{repr_js}{shapes_js}{traj_setup_js}{orient_js}
}});
window.addEventListener("resize",function(){{stage.handleResize();}});
{player_js}
</script>
</body>
</html>"""

        return html, None

    except Exception:
        import traceback

        return None, traceback.format_exc()


def _is_matplotlib_figure(obj) -> bool:
    """Return True if obj is a matplotlib Figure or Axes."""
    try:
        module = getattr(type(obj), "__module__", "")
        name = type(obj).__name__
        return "matplotlib" in module or name in (
            "Figure",
            "Axes",
            "AxesSubplot",
            "SubplotBase",
        )
    except Exception:
        return False


# DataFrame path columns that become clickable links, as
# ``(column, inserted column name)``.  A ``.py`` artifact opens as a canvas tab,
# anything else (the agent's own transcript) in the Output panel's file view.
# Order is the order the link columns appear in, leftmost first.
LINK_COLUMNS = (
    ("workflow_path", "workflow"),
    # The follow-up edit rewrites the workflow in place, so the benchmark keeps
    # the graded version and the edited one as separate files.  Both need to be
    # reachable: linking only one of them is what made a reader open the variant
    # believing it was the solution the numbers describe.
    ("variant_path", "variant"),
    ("reasoning_path", "reasoning"),
)

# Kept for callers that only care about the artifact column.
WORKFLOW_LINK_COLUMNS = ("workflow_path", "variant_path")

# Above this many rows the table is rendered the plain way — building an anchor
# per row is only worth it for result tables a human is going to click through.
MAX_LINKED_ROWS = 200


def _link_columns(df) -> list:
    """Return the :data:`LINK_COLUMNS` entries present in *df*, in that order."""
    try:
        columns = list(df.columns)
    except Exception:
        return []
    return [(name, title) for name, title in LINK_COLUMNS if name in columns]


def _workflow_link_column(df) -> str | None:
    """Return the first WORKFLOW_LINK_COLUMNS entry present in *df*, else None."""
    try:
        columns = list(df.columns)
    except Exception:
        return None
    for name in WORKFLOW_LINK_COLUMNS:
        if name in columns:
            return name
    return None


def _dataframe_html_with_links(obj) -> dict | None:
    """
    Render a DataFrame that carries file paths as HTML with clickable links.

    One leading column is inserted per :data:`LINK_COLUMNS` entry the frame
    carries — ``workflow`` for the artifact, ``reasoning`` for the agent's saved
    transcript — whose cells are anchors tagged ``data-pf-workflow="<abs
    path>"``.  The frontend (``DataFrameView`` in ``OutputPanel.tsx``) listens
    for clicks on that attribute and asks the backend to open the file — as a
    new canvas tab when it is a workflow, in the file view otherwise, which is
    what makes a transcript readable from the results table.

    Returns a ``text/html`` MIME part, or ``None`` when *obj* is not a
    DataFrame, carries no path column, or is too large to be worth linking —
    in which case the caller falls back to the plain ``_repr_html_`` path.
    """
    import html as _html
    import os as _os

    if type(obj).__name__ != "DataFrame":
        return None
    path_columns = _link_columns(obj)
    if not path_columns:
        return None
    try:
        if len(obj) > MAX_LINKED_ROWS:
            return None

        def _link(value) -> str:
            path = "" if value is None else str(value).strip()
            if not path or path.lower() in ("nan", "none"):
                return ""
            escaped = _html.escape(path, quote=True)
            label = _html.escape(_os.path.basename(path) or path, quote=True)
            return (
                f'<a href="#" data-pf-workflow="{escaped}" title="{escaped}" '
                'style="color:#2563eb;text-decoration:none;font-weight:600;'
                f'cursor:pointer">↗ {label}</a>'
            )

        linked = obj.copy()
        columns = [
            (title, [_link(v) for v in linked[name]]) for name, title in path_columns
        ]
        columns = [(title, links) for title, links in columns if any(links)]
        if not columns:
            return None

        def _escape_labels(labels) -> list:
            return [_html.escape(v) if isinstance(v, str) else v for v in labels]

        # ``to_html(escape=False)`` below is what makes the anchors live — but it
        # applies to the whole table, so everything that is *not* an anchor has
        # to be escaped here, or a cell holding markup would be rendered as HTML.
        for column in linked.columns:
            # pandas 3 stores strings as ``str``, not ``object``.
            if str(linked[column].dtype) in ("object", "str", "string"):
                linked[column] = _escape_labels(linked[column])
        linked.columns = _escape_labels([str(c) for c in linked.columns])
        linked.index = _escape_labels(list(linked.index))

        # Leading columns so pandas' column elision can never hide them;
        # inserted back to front so they keep their LINK_COLUMNS order.
        for title, links in reversed(columns):
            linked.insert(0, title, links)
        html = linked.to_html(escape=False, border=0)
    except Exception:
        return None
    return {"mime_type": "text/html", "data": html, "metadata": {}}


def _capture_rich_output(callable_fn) -> tuple:
    import re as _re

    result = callable_fn()

    # ── nglview: export to standalone HTML viewer ────────────────────────
    if _is_nglview_widget(result):
        html, err = _nglview_to_html(result)
        if html:
            return [
                {"mime_type": "application/x-widget-html", "data": html, "metadata": {}}
            ], result

    if _is_ipywidget(result):
        return [], result

    # ── Fast path: matplotlib figure ─────────────────────────────────────
    if _is_matplotlib_figure(result):
        try:
            import base64 as _b64
            import io as _io

            import matplotlib.pyplot as _plt

            buf = _io.BytesIO()
            result.savefig(buf, format="png", bbox_inches="tight", dpi=100)
            buf.seek(0)
            png_b64 = _b64.b64encode(buf.read()).decode("ascii")

            # ── Close the figure so it does NOT render in the notebook ──
            # Without this, Jupyter renders the figure in the output cell
            # even though we already captured it as PNG.
            _plt.close(result)

            if png_b64:
                return [
                    {"mime_type": "image/png", "data": png_b64, "metadata": {}}
                ], result
        except Exception:
            pass

    # ── Fast path: DataFrame carrying workflow paths → clickable table ────
    linked_part = _dataframe_html_with_links(result)
    if linked_part is not None:
        return [linked_part], result

    # ── Fast path: HTML table ─────────────────────────────────────────────
    html_repr_fn = getattr(result, "_repr_html_", None)
    if callable(html_repr_fn):
        try:
            html = html_repr_fn()
            if html and isinstance(html, str) and "<table" in html.lower():
                return [
                    {"mime_type": "text/html", "data": html, "metadata": {}}
                ], result
        except Exception:
            pass

    # ── General path: ipywidgets.Output ──────────────────────────────────
    # Use IPython's capture_output context to prevent the display from
    # leaking to the notebook cell output.
    try:
        from IPython.utils.capture import capture_output as _capture_output

        with _capture_output() as captured:
            from IPython.display import display as ipy_display

            ipy_display(result)
        # Re-create what ipywidgets.Output would have given us
        mock_outputs = []
        for out in captured.outputs:
            mock_outputs.append(
                {
                    "output_type": "display_data",
                    "data": out.data,
                    "metadata": out.metadata,
                }
            )
        if captured.stdout.strip():
            mock_outputs.append(
                {
                    "output_type": "stream",
                    "text": captured.stdout,
                }
            )
        out_outputs = mock_outputs
    except Exception:
        # Fallback to ipywidgets.Output if capture_output unavailable
        out_widget = ipyw.Output()
        try:
            with out_widget:
                from IPython.display import display as ipy_display

                ipy_display(result)
        except Exception:
            return _try_widget_repr(result), result
        out_outputs = list(out_widget.outputs)

    parts = []
    for output in out_outputs:
        output_type = output.get("output_type", "")

        if output_type in ("display_data", "execute_result"):
            data = output.get("data", {})
            metadata = output.get("metadata", {})

            if "application/vnd.jupyter.widget-view+json" in data:
                continue

            if "image/png" in data:
                parts.append(
                    {
                        "mime_type": "image/png",
                        "data": data["image/png"],
                        "metadata": metadata,
                    }
                )
            elif "image/jpeg" in data:
                parts.append(
                    {
                        "mime_type": "image/jpeg",
                        "data": data["image/jpeg"],
                        "metadata": metadata,
                    }
                )
            elif "image/svg+xml" in data:
                svg = data["image/svg+xml"]
                if isinstance(svg, list):
                    svg = "".join(svg)
                parts.append(
                    {
                        "mime_type": "image/svg+xml",
                        "data": svg,
                        "metadata": metadata,
                    }
                )
            elif "text/html" in data:
                html = data["text/html"]
                if isinstance(html, list):
                    html = "".join(html)
                parts.append(
                    {
                        "mime_type": "text/html",
                        "data": html,
                        "metadata": metadata,
                    }
                )
            elif "text/plain" in data:
                txt = data["text/plain"]
                if isinstance(txt, list):
                    txt = "".join(txt)
                if (
                    txt
                    and not txt.startswith("<Figure")
                    and not txt.startswith("<Axes")
                ):
                    parts.append(
                        {
                            "mime_type": "text/plain",
                            "data": txt,
                            "metadata": metadata,
                        }
                    )

        elif output_type == "stream":
            text = output.get("text", "")
            if isinstance(text, list):
                text = "".join(text)
            if text.strip():
                parts.append(
                    {
                        "mime_type": "text/plain",
                        "data": text,
                        "metadata": {},
                    }
                )

        elif output_type == "error":
            ename = output.get("ename", "Error")
            evalue = output.get("evalue", "")
            tb = "\n".join(output.get("traceback", []))
            tb_clean = _re.sub(r"\x1b\[[0-9;]*m", "", tb)
            parts.append(
                {
                    "mime_type": "text/plain",
                    "data": f"{ename}: {evalue}\n{tb_clean}",
                    "metadata": {"error": True},
                }
            )

    if not parts:
        parts = _try_widget_repr(result)

    return parts, result


# ---------------------------------------------------------------------------
# File tree (sidebar, path pickers)
# ---------------------------------------------------------------------------


def get_file_tree(
    root_path: str | pathlib.Path,
    extensions: list[str] | None = None,
    max_depth: int | None = None,
    include_files: bool = True,
    include_directories: bool = True,
) -> list[dict[str, Any]]:
    """
    Build a tree structure of files and directories.

    Parameters
    ----------
    root_path : str or pathlib.Path
        Root directory to scan
    extensions : list of str, optional
        File extensions to filter (e.g., [".py", ".json"]). If None, all files included.
    max_depth : int, optional
        Maximum recursion depth. If None, no limit.
    include_files : bool
        Whether to include files in the tree
    include_directories : bool
        Whether to include directories in the tree

    Returns
    -------
    list of dict
        Tree structure where each item is a dict with:
        - name: file/directory name
        - path: full path
        - type: "file" or "directory"
        - extension: file extension (for files)
        - children: list of child items (for directories)
    """
    root_path = pathlib.Path(root_path)
    if not root_path.exists():
        return []

    def _build_tree(path: pathlib.Path, depth: int) -> list[dict[str, Any]]:
        result = []

        if include_directories:
            for dir_path in sorted(path.iterdir()):
                if dir_path.is_dir():
                    # Skip hidden directories and common cache directories
                    if dir_path.name.startswith(".") or dir_path.name in [
                        "__pycache__",
                        "node_modules",
                    ]:
                        continue

                    item = {
                        "name": dir_path.name,
                        "path": str(dir_path),
                        "type": "directory",
                        "children": [],
                    }

                    if max_depth is None or depth < max_depth:
                        item["children"] = _build_tree(dir_path, depth + 1)

                    result.append(item)

        if include_files:
            for file_path in sorted(path.iterdir()):
                if file_path.is_file():
                    # Skip hidden files and files starting with "_"
                    if file_path.name.startswith(".") or file_path.stem.startswith("_"):
                        continue

                    # Filter by extension if provided
                    if extensions is not None:
                        if file_path.suffix not in extensions:
                            continue

                    item = {
                        "name": file_path.stem,
                        "path": str(file_path),
                        "type": "file",
                        "extension": file_path.suffix,
                    }
                    result.append(item)

        return result

    try:
        return _build_tree(root_path, 0)
    except PermissionError:
        return []


# ---------------------------------------------------------------------------
# GuiGraph — lightweight standalone helper
# ---------------------------------------------------------------------------


class GuiGraph:
    def __init__(self, graph: Graph, sleep=0.5, width=800, height=600):
        self.graph = graph
        self._width = width
        self._height = height
        self._sleep = sleep

    def _update_graph_view(self, w):
        import json
        import time

        data = {
            "nodes": _nodes_to_gui(self.graph),
            "edges": _edges_to_gui(self.graph),
        }
        w.mydata = json.dumps(data)
        time.sleep(self._sleep)

    def _repr_html_(self):
        from IPython.display import display

        from aiflow.gui.reactflow import ReactFlowWidget

        w = ReactFlowWidget(
            layout={"width": f"{self._width}px", "height": f"{self._height}px"}
        )
        if not hasattr(self, "_thread") or not self._thread.is_alive():
            self._thread = kernel_thread(
                self._update_graph_view, args=(w,), daemon=False
            )
            self._thread.start()
        return display(w)


# ---------------------------------------------------------------------------
# Main-thread dispatch
# ---------------------------------------------------------------------------


def capture_kernel_context():
    """Snapshot the calling thread's contextvars so a worker can restore them.

    ipykernel 7 keeps the parent message header of the cell being executed in
    ContextVars (``shell_parent``, ``shell_parent_ident``); ipykernel 6 kept it
    in a plain dict.  A ``threading.Thread`` starts with an *empty* context, so
    on ipykernel 7.0.x the first comm message a worker sends — that is, every
    widget traitlet assignment — dies with
    ``LookupError: <ContextVar name='shell_parent' ...>``, which is what a
    Binder image pinned to 7.0 shows when a node is run.  7.1 added a fallback
    to a snapshot of the shell context, and 6.x was never affected; restoring
    the snapshot here is a no-op on both, and additionally routes anything the
    worker prints back to the cell that started it.

    The returned callable must be invoked *inside* the worker.  Restoring the
    values one by one rather than handing out a :class:`contextvars.Context` is
    deliberate: a Context cannot be entered twice concurrently, and the AI tool
    bridge serves requests on several threads at once.
    """
    snapshot = list(contextvars.copy_context().items())

    def restore() -> None:
        for var, value in snapshot:
            var.set(value)

    return restore


def kernel_thread(target, *, name=None, daemon=True, args=(), kwargs=None):
    """A ``threading.Thread`` that keeps the kernel's parent-header context.

    Same shape as :func:`asyncio.to_thread`, which copies the context for
    exactly this reason.  Must be constructed on the thread whose context is
    wanted — normally the kernel thread handling the frontend command.
    """
    restore = capture_kernel_context()

    def run():
        restore()
        target(*args, **(kwargs or {}))

    return threading.Thread(target=run, name=name, daemon=daemon)


def _run_on_main_thread(fn) -> None:
    """
    Schedule fn() on the IPython kernel's tornado IOLoop (main thread).
    Falls back to a direct call if the IOLoop is not available.
    """
    import sys
    import traceback

    def _safe():
        try:
            fn()
        except Exception as e:
            msg = str(e)
            if "replace" not in msg and "null" not in msg.lower():
                print(
                    f"[_run_on_main_thread] EXCEPTION: {e}\n{traceback.format_exc()}",
                    file=sys.stderr,
                )

    try:
        from IPython.core.getipython import get_ipython

        ip = get_ipython()
        kernel = getattr(ip, "kernel", None)
        if kernel is not None:
            loop = getattr(kernel, "io_loop", None)
            if loop is not None:
                loop.add_callback(_safe)
                return
            import asyncio

            aloop = getattr(kernel, "_eventloop", None)
            if aloop is None:
                try:
                    aloop = asyncio.get_event_loop()
                except RuntimeError:
                    aloop = None
            if aloop is not None and aloop.is_running():
                aloop.call_soon_threadsafe(_safe)
                return
    except Exception:
        pass
    _safe()
