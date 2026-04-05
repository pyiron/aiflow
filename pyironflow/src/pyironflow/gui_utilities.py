from __future__ import annotations

import re
import typing
from dataclasses import dataclass, field, asdict
from typing import Any, Union, List, get_origin, get_args

import ipywidgets as ipyw
import numpy as np

from core import Node, Port, Graph
from core import GroupNode

NotData = "NotData"


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------


@dataclass
class GuiNode:
    id: str
    data: dict = None
    position: dict = None
    style: dict = None
    targetPosition: str = "left"
    sourcePosition: str = "right"
    type: str = "customNode"
    parentId: str = None
    extent: str = None


@dataclass
class GuiData:
    label: str = None
    source_labels: list = field(default_factory=list)
    target_labels: list = field(default_factory=list)
    import_path: str = None
    target_values: list = field(default_factory=list)
    target_types: list = field(default_factory=list)
    source_values: list = field(default_factory=list)
    source_types: list = field(default_factory=list)
    expanded: bool = False
    is_group: bool = False
    target_connected: list = field(default_factory=list)


@dataclass
class GuiStyle:
    backgroundColor: str = "rgba(255,255,255,0.95)"
    height: int = 50
    width: int = 100
    padding: int = 5
    border: str = "1px solid #cbd5e1"
    borderRadius: str = "8px"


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


def _is_primitive_type(type_str: str) -> bool:
    primitive_types = {"str", "int", "float", "bool"}
    if type_str.lower() in primitive_types:
        return True
    bracket_match = re.search(
        r"(?:Optional|Union)\[([^\]]+)\]", type_str, re.IGNORECASE
    )
    pipe_match = re.split(r"\s*\|\s*", type_str)
    types_to_check = []
    if bracket_match:
        types_to_check = [t.strip() for t in bracket_match.group(1).split(",")]
    elif len(pipe_match) > 1:
        types_to_check = pipe_match
    if types_to_check:
        non_none = [
            t for t in types_to_check if t.lower() not in {"none", "builtins.nonetype"}
        ]
        if non_none:
            return all(_is_primitive_type(t.split("[")[0]) for t in non_none)
        return True
    if "Literal[" in type_str or "literal[" in type_str:
        return True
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
    if origin is Union:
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


def gui_data(node: Node, key: str = None, expanded: bool = False) -> GuiData:
    label = key
    if node is None:
        return GuiData(label=label)
    port_types = [type_to_str(p.type) for p in node.inputs.values()]
    port_values = [p.value for p in node.inputs.values()]
    is_connected = [v.connected for v in node.inputs.ports.values()]
    target_values = [
        NotData if connected else ("" if v is NotData else _to_jsonifyable(v))
        for v, connected in zip(port_values, is_connected)
    ]
    target_types = [
        "NonPrimitive" if not _is_primitive_type(t) else t for t in port_types
    ]
    status = getattr(node, "last_run_status", "NotRun")
    is_group = hasattr(node, "subgraph")
    return GuiData(
        label=label,
        source_labels=list(node.outputs.keys()) + ["self"],
        target_labels=list(node.inputs.keys()),
        target_values=target_values,
        target_types=target_types,
        source_values=[NotData for _ in node.outputs.values()] + [status],
        source_types=[str(p.type) for p in node.outputs.values()] + ["Node"],
        expanded=expanded,
        target_connected=is_connected,
        is_group=is_group,
    )


def _get_node_height(node: Node) -> int:
    if isinstance(node, Graph) or node is None:
        return 250
    return 30 + 20 * max(len(node.outputs.ports), len(node.inputs.ports))


def _nodes_to_gui(graph: Graph, remove_none=True):
    try:
        from core import GroupNode as _GN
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

        existing = {n.label for n in sorted_nodes}
        for grp in graph.nodes.values():
            if isinstance(grp, _GN) and getattr(grp, "expanded", False):
                for node in grp.subgraph.nodes.values():
                    if node.label not in existing:
                        sorted_nodes.append(node)

    max_x = max(
        (getattr(v, "position", {}).get("x", 0) for v in sorted_nodes),
        default=0,
    )

    rows = []
    for i, node in enumerate(sorted_nodes):
        if (
            _GN
            and isinstance(node.parent, _GN)
            and not getattr(node.parent, "expanded", False)
        ):
            continue

        k = node.label
        pos_x = i * (node_width + 20)
        if hasattr(graph, "_new_nodes") and k in graph._new_nodes:
            pos_x = max_x + node_width + 100

        style = GuiStyle(width=node_width, height=_get_node_height(node))
        if hasattr(node, "subgraph"):
            style.backgroundColor = "rgba(251,191,36,0.12)"
            style.border = "1px solid rgba(251,191,36,0.5)"
        elif hasattr(node, "node_type"):
            if node.node_type == "out_dataclass_node":
                style.backgroundColor = "rgba(167,243,208,0.20)"
                style.border = "1px solid rgba(52,211,153,0.4)"
            elif node.node_type == "inp_dataclass_node":
                style.backgroundColor = "rgba(147,197,253,0.20)"
                style.border = "1px solid rgba(59,130,246,0.4)"

        gui_node = GuiNode(
            id=k,
            data=asdict(
                gui_data(node, key=k, expanded=getattr(node, "expanded", False))
            ),
            position={"x": pos_x, "y": 0},
            style=style,
        )

        parent_label = None
        raw_parent = getattr(node, "parent", None)
        if raw_parent is not None:
            parent_label = (
                raw_parent if isinstance(raw_parent, str)
                else getattr(raw_parent, "label", None)
            )
        elif _GN is not None:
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

        if graph.nodes.get(parent_label) is not None:
            gui_node.parentId = parent_label
            gui_node.extent = "parent"

        rows.append(asdict(gui_node))

    return _NodesGUIResult(rows)


def _edges_to_gui(graph, remove_none=True):
    edges = []
    collapsed = set()
    try:
        from core import GroupNode as _GN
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

    for i, edge in enumerate(graph.edges):
        if edge.source in collapsed or edge.target in collapsed:
            continue
        d = edge.asdict()
        d["id"] = i
        d["style"] = {"strokeWidth": 2, "stroke": "#6366f1"}
        edges.append(d)

    if _GN is not None:
        for node in graph.nodes.values():
            if (
                isinstance(node, _GN)
                and getattr(node, "expanded", False)
                and node.label not in collapsed
            ):
                for sub_edge in node.subgraph.edges:
                    d = sub_edge.asdict()
                    d["id"] = len(edges)
                    d["style"] = {"strokeWidth": 2, "stroke": "#6366f1"}
                    edges.append(d)
    return edges


def validate_gui_consistency(graph: Graph) -> List[str]:
    nodes = _nodes_to_gui(graph) or []
    edges = _edges_to_gui(graph) or []
    node_dict = {n["id"]: n for n in nodes}
    errors: List[str] = []

    collapsed = set()
    try:
        from core import GroupNode as _GN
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

    node_order = [n["id"] for n in nodes]
    index_map = {nid: i for i, nid in enumerate(node_order)}
    for nid, node in node_dict.items():
        pid = node.get("parentId")
        if pid and pid in index_map and index_map[pid] >= index_map[nid]:
            errors.append(f"Parent '{pid}' appears after child '{nid}'.")

    for edge in edges:
        src, tgt = edge.get("source"), edge.get("target")
        sh, th = edge.get("sourceHandle"), edge.get("targetHandle")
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
    ++++++++ REPLACE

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


def _capture_rich_output(callable_fn) -> tuple:
    """
    Execute callable_fn() and capture display output as MIME bundles.

    For ipywidgets: returns ([], result) immediately — the caller routes
    the widget to the ipywidgets.Output fallback panel.

    For non-widgets: captures output via an ipywidgets.Output context.

    Returns
    -------
    parts  : list[dict]  — [{mime_type, data, metadata}, ...]
    result : object      — return value of callable_fn()
    """
    import re as _re

    result = callable_fn()

    if _is_ipywidget(result):
        return [], result

    out_widget = ipyw.Output()
    try:
        with out_widget:
            from IPython.display import display as ipy_display

            ipy_display(result)
    except Exception:
        return _try_widget_repr(result), result

    parts = []
    for output in out_widget.outputs:
        output_type = output.get("output_type", "")

        if output_type in ("display_data", "execute_result"):
            data = output.get("data", {})
            metadata = output.get("metadata", {})

            if "application/vnd.jupyter.widget-view+json" in data:
                continue

            if "text/html" in data:
                html = data["text/html"]
                if isinstance(html, list):
                    html = "".join(html)
                parts.append(
                    {"mime_type": "text/html", "data": html, "metadata": metadata}
                )
            elif "image/png" in data:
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
                    {"mime_type": "image/svg+xml", "data": svg, "metadata": metadata}
                )
            elif "text/plain" in data:
                txt = data["text/plain"]
                if isinstance(txt, list):
                    txt = "".join(txt)
                parts.append(
                    {"mime_type": "text/plain", "data": txt, "metadata": metadata}
                )

        elif output_type == "stream":
            text = output.get("text", "")
            if isinstance(text, list):
                text = "".join(text)
            if text.strip():
                parts.append({"mime_type": "text/plain", "data": text, "metadata": {}})

        elif output_type == "error":
            ename = output.get("ename", "Error")
            evalue = output.get("evalue", "")
            tb = "\n".join(output.get("traceback", []))
            tb_clean = _re.sub(r"\x1b$[0-9;]*m", "", tb)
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
# GuiGraph — lightweight standalone helper
# ---------------------------------------------------------------------------


class GuiGraph:
    def __init__(self, graph: Graph, sleep=0.5, width=800, height=600):
        self.graph = graph
        self._width = width
        self._height = height
        self._sleep = sleep

    def _update_graph_view(self, w):
        import json, time

        data = {
            "nodes": _nodes_to_gui(self.graph),
            "edges": _edges_to_gui(self.graph),
        }
        w.mydata = json.dumps(data)
        time.sleep(self._sleep)

    def _repr_html_(self):
        import threading
        from pyironflow.reactflow import ReactFlowWidget
        from IPython.display import display

        w = ReactFlowWidget(
            layout={"width": f"{self._width}px", "height": f"{self._height}px"}
        )
        if not hasattr(self, "_thread") or not self._thread.is_alive():
            self._thread = threading.Thread(target=self._update_graph_view, args=(w,))
            self._thread.start()
        return display(w)


# ---------------------------------------------------------------------------
# Main-thread dispatch
# ---------------------------------------------------------------------------


def _run_on_main_thread(fn) -> None:
    """
    Schedule fn() on the IPython kernel's tornado IOLoop (main thread).

    nglview.NGLWidget and other ipywidgets open a ZMQ comm channel during
    __init__. This requires the tornado IOLoop that owns the kernel socket.
    Traitlet observers may fire on any thread, so we hand off explicitly.
    Falls back to a direct call if the IOLoop is not available.
    """
    import sys, traceback

    def _safe():
        try:
            fn()
        except Exception as e:
            msg = str(e)
            if "replace" not in msg and "null" not in msg.lower():
                print(
                    f"[_run_on_main_thread] EXCEPTION: {e}\n"
                    f"{traceback.format_exc()}",
                    file=sys.stderr,
                )

    try:
        ip = get_ipython()  # noqa: F821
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
