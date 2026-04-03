from __future__ import annotations

from dataclasses import dataclass, field, asdict
from core import Edge
from core import GroupNode, Node, Port, get_node_from_path
from core import Graph
from core import Workflow
import pandas as pd

import numpy as np

import time
import json
import threading
import sys
from IPython.display import display

from pyironflow.reactflow import ReactFlowWidget
from pyironflow.treeview import TreeView
from pyironflow import backend_api


import inspect
import os
import pathlib
import typing
from typing import Any, Union, get_origin, get_args, Optional, List
import pygments
import warnings

import ipywidgets as widgets

NotData = "NotData"


# Import configuration definitions from the dedicated modules.
from core.config import paths
from pyironflow.gui_config import GUILayout


@dataclass
class GuiNode:
    id: str  # unique identifier for the node (no two nodes can have the same id)
    data: dict = None
    position: dict = None
    style: dict = None
    targetPosition: str = "left"
    sourcePosition: str = "right"
    type: str = "customNode"
    parentId: str = None
    extent: str = None
    # expanded: bool = False


@dataclass
class GuiData:
    label: str = None  # label/name of the node as shown in the gui
    source_labels: list = field(default_factory=lambda: [])
    target_labels: list = field(default_factory=lambda: [])
    import_path: str = None
    target_values: list = field(default_factory=lambda: [])
    target_types: list = field(default_factory=lambda: [])
    source_values: list = field(default_factory=lambda: [])
    source_types: list = field(default_factory=lambda: [])
    expanded: bool = False
    is_group: bool = False
    target_connected: list = field(default_factory=lambda: [])


@dataclass
class GuiStyle:
    backgroundColor: str = "rgba(0, 255, 0, 0.5)"  # light green
    height: int = 50
    width: int = 100
    padding: int = 5
    border: str = "1px black solid"
    borderRadius: str = "10px"


class _NodesGUIResult(list):
    """List subclass that renders as a pandas DataFrame in its representation."""

    def __repr__(self):
        return pd.DataFrame(self).__repr__()

    def _repr_html_(self):
        """HTML representation using pandas' DataFrame HTML output."""
        return pd.DataFrame(self).to_html()


def _is_non_primitive_value(value):
    """Check if a value is non-primitive (not JSON-serializable simple type)."""
    if value is NotData:
        return False
    if isinstance(value, (str, int, float, bool)):
        return False
    return True


def _is_primitive_type(type_str: str) -> bool:
    """Return True if the type string represents a primitive type (str, int, float, bool).
    
    Handles Optional[] and Union[] wrappers correctly by checking if ALL
    non-None parts are primitive types.
    
    Parameters
    ----------
    type_str : str
        The type string to check (e.g., "str", "Optional[int]", "str | None")
    
    Returns
    -------
    bool
        True if the type is primitive, False otherwise
    """
    import re
    
    primitive_types = {"str", "int", "float", "bool"}
    
    # Handle simple primitive types
    if type_str.lower() in primitive_types:
        return True
    
    # Handle Optional[T] or Union[T] patterns
    # Extract the content inside [] from Optional[...] or Union[...]
    bracket_match = re.search(r'(?:Optional|Union)\[([^\]]+)\]', type_str, re.IGNORECASE)
    # Handle Union with | syntax: "T1 | T2 | T3"
    pipe_match = re.split(r'\s*\|\s*', type_str)
    
    types_to_check = []
    
    if bracket_match:
        types_to_check = [t.strip() for t in bracket_match.group(1).split(',')]
    elif len(pipe_match) > 1:
        types_to_check = pipe_match
    
    if types_to_check:
        # Filter out None types
        non_none_types = [t for t in types_to_check 
                         if t.lower() not in {'none', 'builtins.nonetype'}]
        # If all non-None types are primitive, this is a primitive type
        if non_none_types:
            return all(_is_primitive_type(t.split('[')[0]) for t in non_none_types)
        # If only None, it's primitive (e.g., Optional without inner type or Union[None])
        return True
    
    # Handle Literal types - they can have string/number values and get special handling
    if 'Literal[' in type_str or 'literal[' in type_str:
        return True
    
    # Default: not primitive
    return False


def _to_jsonifyable(obj):
    if np is not None and isinstance(obj, np.ndarray):
        return obj.tolist()
    elif isinstance(obj, Port):
        value = obj.value
        if isinstance(value, (str, int, float, bool)):
            return value
        else:
            return "NonPrimitive"
    elif isinstance(obj, Node):
        return "NonPrimitive"
    elif isinstance(obj, (str, int, float, bool, type(None))):
        return obj
    else:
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
    """Return a human‑readable representation for any annotation."""
    # Special case: the 'type' class itself should be NonPrimitive
    # This handles type hints like Executor: type = None
    if tp is type:
        return "NonPrimitive"
    
    origin = get_origin(tp)

    # Union / Optional
    if origin is Union:
        args = get_args(tp)
        # Optional[T] is Union[T, None]
        non_none = [a for a in args if a is not type(None)]
        if len(non_none) == 1 and len(args) != len(non_none):
            return f"Optional[{type_to_str(non_none[0])}]"
        return " | ".join(type_to_str(a) for a in args)

    # Callable
    if origin is typing.Callable:
        arg_t, ret_t = get_args(tp)
        if arg_t is ...:
            args_str = "..."
        else:
            args_str = ", ".join(type_to_str(a) for a in arg_t)
        return f"Callable[[{args_str}], {type_to_str(ret_t)}]"

    # Literal
    if origin is typing.Literal:
        literals = ", ".join(repr(v) for v in get_args(tp))
        return f"Literal[{literals}]"

    # Simple containers (list, dict, tuple, set, frozenset)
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
        inner = ", ".join(type_to_str(a) for a in args)
        return f"{name}[{inner}]"

    # PEP‑585 generic where origin is not None (e.g. collections.abc.Sequence[int])
    if origin is not None:
        inner = ", ".join(type_to_str(a) for a in get_args(tp))
        return f"{type_to_str(origin)}[{inner}]" if inner else type_to_str(origin)

    # Fallback – concrete type or unknown object
    return _simple_name(tp)


def gui_data(node: Node, key: str = None, expanded: bool = False) -> GuiData:
    """Create GuiData for a node, correctly flagging groups."""
    label = key
    if node is None:
        return GuiData(label=label)

    port_types = [type_to_str(p.type) for p in node.inputs.values()]

    port_values = [p.value for p in node.inputs.values()]
    is_connected = [v.connected for v in node.inputs.ports.values()]
    target_values = [
        NotData if connected else (
            "" if v is NotData else _to_jsonifyable(v)
        )
        for v, connected in zip(port_values, is_connected)
    ]
    # is_connected = [isinstance(v, (Port, Node)) for v in port_values]
    # print("is_connected: ", label, is_connected, port_values)
    
    # Check which ports have non-primitive values
    is_non_primitive_value = [
        _is_non_primitive_value(v) and not connected
        for v, connected in zip(port_values, is_connected)
    ]
    
    # Determine target types based on primitive type detection
    # A type is NonPrimitive if it's not a primitive type (str, int, float, bool)
    # Optional[] or Union[] types are primitive only if ALL their non-None parts are primitive
    target_types = [
        "NonPrimitive" if (not _is_primitive_type(t)) else t
        for t in port_types
    ]
    status = getattr(node, "last_run_status", "NotRun")

    # Determine if this node is a GroupNode.
    # ``GroupNode`` instances have a ``subgraph`` attribute; using this
    # attribute is robust even if the class reference differs due to
    # reloading during deserialization.
    is_group = hasattr(node, "subgraph")

    return GuiData(
        label=label,
        source_labels=list(node.outputs.keys()) + ["self"],
        target_labels=list(node.inputs.keys()),
        # import_path=node.function["import_path"], # TODO
        target_values=target_values,
        target_types=target_types,
        source_values=[NotData for _ in [p.value for p in node.outputs.values()]]
        + [status],
        source_types=[str(p.type) for p in node.outputs.values()] + ["Node"],
        expanded=expanded,
        target_connected=is_connected,  # NEW
        is_group=is_group,
    )


def _nodes_to_gui(graph: Graph, remove_none=True):
    """
    Return GUI node dicts based on the compact state from Graph.__getstate__.
    Visibility is determined by the ``expanded`` flag of parent groups.
    """
    node_width = 280
    rows = []

    # Order nodes topologically, ensuring groups appear before their children.
    # Obtain a topological ordering of nodes based on edges.
    # This ordering ensures that data flows from sources to targets.
    sorted_nodes = graph.topological_sort()

    # Re‑order nodes so that any parent GroupNode appears before its children.
    # This is required for GUI consistency: the parent must be listed first.
    try:
        from core import GroupNode
    except Exception:
        GroupNode = None

    if GroupNode is not None:
        # Perform a depth‑first insertion respecting parent relationships.
        ordered = []
        visited = set()

        def _add_node(node):
            if node.label in visited:
                return
            # If node has a parent that is a GroupNode, ensure the parent is added first.
            parent = getattr(node, "parent", None)
            if isinstance(parent, GroupNode):
                _add_node(parent)
            ordered.append(node)
            visited.add(node.label)

        for node in sorted_nodes:
            _add_node(node)

        # Append any remaining nodes that are not groups or have no parent relationship.
        # (These are already included via the loop above, but this ensures completeness.)
        sorted_nodes = ordered

    # Retrieve the compact serialized state for visibility checks.
    state = graph.__getstate__()
    nodes_state = state.get("nodes", {})

    def _is_visible(node):
        """Node is visible if it has no parent or its parent group is expanded."""
        node_info = nodes_state.get(node.label, {})
        parent_label = node_info.get("parent")
        if parent_label is None:
            return True
        parent_info = nodes_state.get(parent_label, {})
        return parent_info.get("expanded", False)

    # Include child nodes of expanded groups in the node list.
    if GroupNode is not None:
        expanded_children = []
        for grp in graph.nodes.values():
            if isinstance(grp, GroupNode) and getattr(grp, "expanded", False):
                # Add all children (and their descendants) from the group's subgraph.
                expanded_children.extend(grp.subgraph.nodes.values())
        # Deduplicate: keep only children whose label is not already in sorted_nodes.
        existing_labels = {node.label for node in sorted_nodes}
        unique_expanded = [
            n for n in expanded_children if n.label not in existing_labels
        ]
        # Preserve ordering: children after their parent.
        sorted_nodes = list(sorted_nodes) + unique_expanded

    # FILTER OUT CHILD NODES OF COLLAPSED GROUPS
    # --------------------------------------------------------------
    # A node should be omitted from the GUI when its parent GroupNode
    # is collapsed, even if the node also exists as a top‑level entry.
    # This handles the situation where a child node is added to the
    # graph before the group is created (as done in the unit tests).
    # --------------------------------------------------------------
    collapsed_child_labels = set()
    for grp in graph.nodes.values():
        if isinstance(grp, GroupNode) and not getattr(grp, "expanded", False):
            collapsed_child_labels.update(grp.subgraph.nodes.keys())

    filtered_nodes = [n for n in sorted_nodes if n.label not in collapsed_child_labels]
    sorted_nodes = filtered_nodes

    max_x = max(
        (getattr(v, "position", {}).get("x", 0) for v in sorted_nodes),
        default=0,
    )
    for i, node in enumerate(sorted_nodes):
        # Exclude child nodes of collapsed groups.
        if isinstance(node.parent, GroupNode) and not getattr(
            node.parent, "expanded", False
        ):
            continue
        k = node.label
        v = node
        pos_x = i * (node_width + 20)
        if hasattr(graph, "_new_nodes") and k in graph._new_nodes:
            pos_x = max_x + node_width + 100
        gui_node = GuiNode(
            id=k,
            data=asdict(gui_data(v, key=k, expanded=getattr(v, "expanded", False))),
            position={"x": pos_x, "y": 0},
            style=GuiStyle(width=node_width, height=_get_node_height(v)),
            targetPosition="left",
            sourcePosition="right",
        )
        if v.parent is not None:
            parent_label = (
                v.parent
                if isinstance(v.parent, str)
                else getattr(v.parent, "label", None)
            )
            if parent_label in graph.nodes:
                gui_node.parentId = parent_label
                gui_node.extent = "parent"
        if hasattr(v, "subgraph"):
            gui_node.style.backgroundColor = "rgba(255, 165, 0, 0.3)"
        elif hasattr(v, "node_type"):
            if v.node_type == "out_dataclass_node":
                # light purple
                gui_node.style.backgroundColor = "rgba(200, 200, 255, 0.3)"
            elif v.node_type == "inp_dataclass_node":
                # light blue
                gui_node.style.backgroundColor = "rgba(100, 100, 255, 0.3)"
        rows.append(asdict(gui_node))
    return _NodesGUIResult(rows)


def _get_node_height(node: Node) -> int | float:
    if isinstance(node, Graph) or node is None:
        height = 250
    else:
        n_max_ports = max(len(node.outputs.ports), len(node.inputs.ports))
        height = 30 + 20 * n_max_ports
    return height


def _edges_to_gui(graph, remove_none=True):
    """
    Return a list of edge dictionaries for GUI consumption, filtering out edges that involve
    child nodes of collapsed GroupNodes. Internal edges of expanded groups are shown.
    """
    edges = []
    # Determine nodes that are hidden inside collapsed (and possibly nested) groups so that edges involving them are ignored.
    collapsed_child_labels = set()
    try:
        from core import GroupNode
    except Exception:
        GroupNode = None

    def _collect_hidden(node, parent_collapsed=False):
        """Collect labels of nodes that are hidden because they belong to a collapsed group."""
        hidden = set()
        is_collapsed = parent_collapsed or (
            isinstance(node, GroupNode) and not getattr(node, "expanded", False)
        )
        if isinstance(node, GroupNode):
            if is_collapsed:
                hidden.update(node.subgraph.nodes.keys())
            for child in node.subgraph.nodes.values():
                hidden.update(_collect_hidden(child, is_collapsed))
        return hidden

    if GroupNode is not None:
        for n in graph.nodes.values():
            collapsed_child_labels.update(_collect_hidden(n))

    # Process visible edges, skipping any that involve collapsed children.
    active_edges = graph.edges
    for i, edge in enumerate(active_edges):
        if (
            edge.source in collapsed_child_labels
            or edge.target in collapsed_child_labels
        ):
            continue
        edge_dict = edge.asdict()
        edge_dict["id"] = i
        edge_dict["style"] = {"strokeWidth": 2, "stroke": "black"}
        edges.append(edge_dict)

    # Include internal edges of expanded GroupNodes.
    # For each expanded group, add its subgraph edges (these were hidden when the group
    # was collapsed). This ensures that after expanding a group, its internal
    # connectivity appears in the GUI.
    if GroupNode is not None:
        for node in graph.nodes.values():
            # Include internal edges of an expanded group only if the group itself is not hidden inside a collapsed ancestor.
            if (
                isinstance(node, GroupNode)
                and getattr(node, "expanded", False)
                and node.label not in collapsed_child_labels
            ):
                # Add edges from the group's subgraph.
                for sub_edge in node.subgraph.edges:
                    # Skip edges that involve nodes already filtered out (should not happen for expanded groups).
                    edge_dict = sub_edge.asdict()
                    edge_dict["id"] = len(edges)
                    edge_dict["style"] = {"strokeWidth": 2, "stroke": "black"}
                    edges.append(edge_dict)

    return edges


def validate_gui_consistency(graph: Graph) -> List[str]:
    """
    Validate that the GUI representation of *graph* is internally consistent.
    Returns a list of error messages; an empty list indicates success.
    """
    # Safeguard: _nodes_to_gui may return None in edge cases; treat it as empty.
    nodes = _nodes_to_gui(graph) or []
    edges = _edges_to_gui(graph) or []
    # Build lookup for node data
    node_dict = {node["id"]: node for node in nodes}
    errors: List[str] = []

    # Determine nodes that are hidden inside collapsed (and possibly nested) groups so that edges involving them are ignored.
    collapsed_child_labels = set()
    try:
        from core import GroupNode
    except Exception:
        GroupNode = None

    def _collect_hidden(node, parent_collapsed=False):
        """Collect labels of nodes that are hidden because they belong to a collapsed group."""
        hidden = set()
        # If this node is a GroupNode and either it is collapsed or its parent is collapsed,
        # all of its children are hidden.
        is_collapsed = parent_collapsed or (
            isinstance(node, GroupNode) and not getattr(node, "expanded", False)
        )
        if isinstance(node, GroupNode):
            # Add all descendant nodes when this group is (effectively) collapsed.
            if is_collapsed:
                hidden.update(node.subgraph.nodes.keys())
            # Recurse into children with the collapsed status propagated.
            for child in node.subgraph.nodes.values():
                hidden.update(_collect_hidden(child, is_collapsed))
        return hidden

    if GroupNode is not None:
        for n in graph.nodes.values():
            collapsed_child_labels.update(_collect_hidden(n))

    # Check that parent nodes appear before child nodes in GUI ordering
    node_order = [node["id"] for node in nodes]
    index_map = {nid: idx for idx, nid in enumerate(node_order)}
    for nid, node in node_dict.items():
        parent_id = node.get("parentId")
        # Only enforce parent ordering if the parent node is present in the GUI node list.
        if parent_id and parent_id in index_map:
            if index_map[parent_id] >= index_map[nid]:
                errors.append(
                    f"Parent node '{parent_id}' appears after child node '{nid}' in GUI order."
                )
    for edge in edges:
        src = edge.get("source")
        tgt = edge.get("target")
        src_handle = edge.get("sourceHandle")
        tgt_handle = edge.get("targetHandle")

        # Report missing nodes if they are not hidden
        if src not in node_dict:
            if src not in collapsed_child_labels:
                errors.append(f"Edge source node '{src}' does not exist")
        if tgt not in node_dict:
            if tgt not in collapsed_child_labels:
                errors.append(f"Edge target node '{tgt}' does not exist")
        # If either endpoint is missing (or hidden), skip further validation for this edge
        if src not in node_dict or tgt not in node_dict:
            continue

        src_labels = set(node_dict[src]["data"].get("source_labels", []))
        tgt_labels = set(node_dict[tgt]["data"].get("target_labels", []))
        # Skip handle validation if the node has no explicit source ports (i.e., only the implicit 'self' label)
        if src_labels and src_labels != {"self"} and src_handle not in src_labels:
            errors.append(
                f"Edge source handle '{src_handle}' not found in source node '{src}' labels."
            )
        # Skip validation if the target node has no explicit target ports
        if tgt_labels and tgt_handle not in tgt_labels:
            errors.append(
                f"Edge target handle '{tgt_handle}' not found in target node '{tgt}' labels."
            )
    return errors


class GuiGraph:
    def __init__(self, graph: Graph, sleep=0.5, width=800, height=600):
        self.graph = graph

        self._width = width
        self._height = height

        self._reactor_status = "ina"
        self._sleep = sleep

    def on_value_change(self, change):
        command, node_name = change["new"].split(":")
        if command == "finished":
            self._reactor_status = "done"

    def _update_graph_view(self, w):
        w.observe(self.on_value_change, names="commands")
        self._reactor_status = "running"

        nodes = _nodes_to_gui(self.graph)
        try:
            import pandas as pd

            if isinstance(nodes, pd.DataFrame):
                nodes = nodes.to_dict(orient="records")
        except ImportError:
            pass
        data = {
            "nodes": nodes,
            "edges": _edges_to_gui(self.graph),
        }
        w.mydata = json.dumps(data)
        with open("data.json", "w") as f:
            json.dump(data, f)

        time.sleep(self._sleep)  # wait to give the gui time to finalize the graph

    def _repr_html_(self):
        """
        Display the graph using the ReactFlowWidget.

        This method initializes a ReactFlowWidget, updates the graph view in a separate thread,
        and returns the widget for display.
        """

        w = ReactFlowWidget(
            layout={"width": f"{self._width}px", "height": f"{self._height}px"}
        )
        if not hasattr(self, "_thread") or not self._thread.is_alive():
            self._thread = threading.Thread(target=self._update_graph_view, args=(w,))
            self._thread.start()
        return display(w)


class PyironFlowWidget:
    def __init__(
        self,
        workflow_path: str,
        nodes_path: str,
        wf: Optional[Union[Workflow, Graph]] = None,
        gui_layout: GUILayout | None = None,
        main_widget: Optional[PyironFlow] = None,
        db=None,
    ):
        gui_layout = GUILayout() if gui_layout is None else gui_layout
        # Apply layout settings from the configuration (loaded into the class attributes).
        if isinstance(gui_layout, GUILayout):
            gui_layout.flow_widget_width = GUILayout.flow_widget_width
            gui_layout.flow_widget_height = GUILayout.flow_widget_height
            gui_layout.output_widget_width = GUILayout.output_widget_width

        if wf is None:
            graph = Graph("Workflow")
        elif isinstance(wf, Workflow):
            graph = wf._graph.copy()
        elif isinstance(wf, Graph):
            graph = wf.copy()
        else:
            raise ValueError("wf must be a Workflow or Graph object")

        self.graph = graph
        self.main_widget = main_widget
        self.db = db
        self.workflow_path = workflow_path

        self.flow_widget = ReactFlowWidget(
            layout={"width": "100%", "height": f"{gui_layout.flow_widget_height}px"}
        )
        self.flow_widget.observe(self.on_value_change, names="commands")

        layout_accordion_widgets = {
            "border": "1px solid black",
            "width": "100%",
            "max_height": f"{gui_layout.flow_widget_height}px",
            # Enable both horizontal and vertical scrolling when content exceeds the widget size.
            "overflow": "auto",
        }

        self.log_widget = widgets.Output(layout=layout_accordion_widgets)

        # Button to clear the log output
        self.clear_log_button = widgets.Button(
            description="Clear Log", icon="trash", layout=widgets.Layout(width="100%")
        )
        self.clear_log_button.on_click(lambda _: self.log_widget.clear_output())

        # Container combining button and log output
        self.log_container = widgets.VBox(
            [self.clear_log_button, self.log_widget], layout=layout_accordion_widgets
        )

        # Ensure the Output tab is scrollable both horizontally and vertically.
        self.out_widget = widgets.Output(layout=layout_accordion_widgets)

        # Create Output containers for the tree views
        self._workflow_tree_output = widgets.Output()
        self._node_tree_output = widgets.Output()

        # Node Library tree view – uses the node output widget
        self.tree_widget = TreeView(
            log=self.log_widget,
            flow_widget=self,
            layout=layout_accordion_widgets,
            root_path=nodes_path,
            output_widget=self._node_tree_output,
        )

        # Workflow Library tree view – uses the workflow output widget
        self.workflow_tree_widget = TreeView(
            log=self.log_widget,
            flow_widget=self,
            layout=layout_accordion_widgets,
            root_path=self.workflow_path,
            extensions=[".json"],
            output_widget=self._workflow_tree_output,
        )

        self.node_collection = None

        # Accordion widget containing the workflow and node libraries, output, and log tabs
        self.accordion_widget = widgets.Accordion(
            layout={"height": f"{gui_layout.flow_widget_height}px", "overflow": "auto"}
        )
        # ----------------------------------------------------------------------
        # AI chat widget – placeholder implementation
        # ----------------------------------------------------------------------
        self.ai_input = widgets.Textarea(
            placeholder="Type your prompt here...",
            layout=widgets.Layout(width="100%", height="80px"),
        )
        self.ai_send = widgets.Button(description="Send", icon="paper-plane")
        self.ai_clear = widgets.Button(description="Clear", icon="trash")
        self.ai_output = widgets.Output(
            layout=widgets.Layout(width="100%", height="200px")
        )

        # Connect buttons to handlers
        self.ai_send.on_click(self._handle_ai_send)
        self.ai_clear.on_click(lambda _: self.ai_output.clear_output())

        # Include the clear button in the AI container
        self.ai_container = widgets.VBox(
            [self.ai_input, widgets.HBox([self.ai_send, self.ai_clear]), self.ai_output]
        )

        # Containers for accordion tabs – each contains its toolbar and the corresponding Output widget
        self.workflow_container = widgets.VBox(
            [
                self.workflow_tree_widget.toolbar,
                self._workflow_tree_output,
            ]
        )
        self.node_container = widgets.VBox(
            [
                self.tree_widget.toolbar,
                self._node_tree_output,
            ]
        )
        # Output and Logging Info tabs are directly scrollable via their own layout.
        self.accordion_widget.children = [
            self.workflow_container,
            self.node_container,
            self.ai_container,
            self.out_widget,
            self.log_container,
        ]
        self.accordion_widget.titles = [
            "Workflow Library",
            "Node Library",
            "AI",
            "Output",
            "Logging Info",
        ]

        # Re‑attach tree views now that the containers exist.
        # This ensures the toolbar (search + Refresh + Delete) is added to the
        # appropriate container (workflow_container for the workflow library,
        # node_container for the node library). The TreeView's _build_tree()
        # method will handle the proper attachment based on its _target_container
        # logic.
        self.workflow_tree_widget._build_tree()
        self.tree_widget._build_tree()

        self._counter = 0
        # Immediately send graph data to the frontend.
        self.update_gui(export_data=True, sleep_time=0)
        self._selected_nodes = None

    def _parse_edge_string(self, edge_str):
        """
        Convert a string representation of an edge to a GraphEdge object.

        Parameters:
        edge_str (str): The string representation of the edge in the format 'source/source_handle>target/target_handle'.

        Returns:
        GraphEdge: The GraphEdge object created from the string.
        """
        source, target = edge_str.split(">")
        source, source_handle = source.split("/")
        target, target_handle = target.split("/")
        return Edge(
            source=source.strip(),
            target=target.strip(),
            sourceHandle=source_handle.strip(),
            targetHandle=target_handle.strip(),
        )

    # handle the commands from the ReactFlowWidget
    def on_value_change(self, change):
        print("on_value_change: ", change["new"], change["old"], change["name"])

        import logging

        out = None
        with self.log_widget:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")

                # Suppress DEBUG messages from pyiron_log
                logging.getLogger("pyiron_log").setLevel(logging.WARNING)

                command, node_name = change["new"].split(":", 1)
                # print("command0: ", command, node_name)
                command = command.strip()
                node_name = node_name.rsplit("-", 1)[0].strip()
                # print("command1: ", command, node_name)

                if command == "renameNode":
                    payload = json.loads(node_name)
                    self.graph.rename_node(payload["oldLabel"], payload["newLabel"])
                    self.update_gui()
                elif command == "refreshGraphView":
                    self.update_gui()
                elif command == "saveFlow":
                    # Save the current workflow to a JSON file in the workflow directory.
                    save_path = (
                        pathlib.Path(self.workflow_path) / f"{self.graph.label}.json"
                    )
                    try:
                        self.graph.save(str(save_path))
                        print(f"Workflow saved to {save_path}")
                    except Exception as e:
                        print(f"Error saving workflow: {e}")
                    self.workflow_tree_widget._build_tree()
                elif command == "restoreFlow":
                    # Load a saved workflow from a JSON file in the workflow directory.
                    load_path = (
                        pathlib.Path(self.workflow_path) / f"{self.graph.label}.json"
                    )
                    if load_path.is_file():
                        try:
                            # Get force_module_reload setting from main widget and pass it to Graph.load
                            force_reload = self.main_widget.force_module_reload if hasattr(self, 'main_widget') and self.main_widget else None
                            self.graph = Graph.load(str(load_path), force_module_reload=force_reload)
                            print(f"Workflow loaded from {load_path}")
                        except Exception as e:
                            print(f"Error loading workflow: {e}")
                    else:
                        print(f"No saved workflow found at {load_path}")
                    # Refresh the workflow library tree view so it reflects any changes (e.g., new files)
                    self.update_gui()
                elif command == "loadWorkflowFile":
                    # `node_name` contains the filename (with or without extension) as reported by the TreeView.
                    # Construct the absolute path to the JSON workflow file.
                    load_path = pathlib.Path(self.workflow_path) / node_name
                    if not load_path.is_file():
                        # Attempt to add .json extension if missing.
                        load_path = (
                            pathlib.Path(self.workflow_path) / f"{node_name}.json"
                        )
                    if load_path.is_file():
                        try:
                            # Get force_module_reload setting from main widget and pass it to Graph.load
                            force_reload = self.main_widget.force_module_reload if hasattr(self, 'main_widget') and self.main_widget else None
                            self.graph = Graph.load(str(load_path), force_module_reload=force_reload)
                            # Update the tab title to reflect the loaded workflow's label.
                            self.main_widget.tab_widget.set_title(
                                self.main_widget.tab_widget.selected_index,
                                self.graph.label,
                            )
                            print(f"Workflow loaded from {load_path}")
                        except Exception as e:
                            print(f"Error loading workflow from {load_path}: {e}")
                    else:
                        print(f"No workflow file found at {load_path}")

                    self.update_gui()
                elif command == "clearFlow":
                    self.graph = Graph(label=self.graph.label)
                    self.main_widget.tab_widget.set_title(
                        self.main_widget.tab_widget.selected_index, self.graph.label
                    )
                    self.update_gui()
                    # After clearing the workflow, also remove its tab using existing delete logic
                    self.main_widget.delete_tab()
                elif command == "saveWorkflowName":
                    self.graph.label = node_name
                    self.main_widget.tab_widget.set_title(
                        self.main_widget.tab_widget.selected_index, self.graph.label
                    )
                    self.update_gui()
                elif command == "selected_nodes":
                    self._selected_nodes = node_name.split(",")
                elif command == "groupSelectedNodes":
                    self.graph.group_nodes(self._selected_nodes)
                    self.update_gui()
                elif command == "add_node":
                    self.add_node(node_name, node_name)
                elif command == "add_edge":
                    self.graph.add_edge(self._parse_edge_string(node_name))
                    self.update_gui()
                elif command == "delete_node":
                    self.graph.remove_node(node_name)
                    self.update_gui()
                elif command == "delete_edge":
                    # Delete an edge and make sure the UI reflects the change.
                    # ``base.remove_edge`` resets the target port to its default
                    # value, but the frontend must be refreshed explicitly.
                    print("delete_edge: ", node_name)
                    edge = self._parse_edge_string(node_name)
                    self.graph.remove_edge(edge)
                    self.update_gui()
                elif command == "finished":
                    pass
                elif command == "change_node_value":
                    var_dict = json.loads(node_name)
                    self.graph.change_node_input(
                        node_label=var_dict["label"],
                        input_port_label=var_dict["handle"],
                        value=var_dict["value"],
                    )
                elif command == "convert_to_code":
                    # Switch to the Output tab
                    self.accordion_widget.selected_index = 3
                    self.out_widget.clear_output()
                    with self.out_widget:
                        # Import the graph_to_workflow_code function
                        from core.graph_to_workflow import graph_to_workflow_code
                        
                        # Generate the Python code from the graph
                        code = graph_to_workflow_code(
                            self.graph, 
                            workflow_name=self.graph.label
                        )
                        
                        # Display with syntax highlighting
                        highlighted_code = pygments.highlight(
                            code,
                            pygments.lexers.PythonLexer(),
                            pygments.formatters.TerminalFormatter(),
                        )
                        print(highlighted_code)
                elif node_name in self.graph.nodes:
                    node = self.graph.nodes[node_name]
                    if command == "source":
                        self.accordion_widget.selected_index = 3
                        if isinstance(node, GroupNode):
                            code = "# Needs implementation"
                        else:
                            code = f"# {node._module_path}\n{node._source}"
                        out = pygments.highlight(
                            code,
                            pygments.lexers.Python2Lexer(),
                            pygments.formatters.TerminalFormatter(),
                        )
                    elif command == "run":
                        # Switch to the Output tab when running a node
                        self.accordion_widget.selected_index = 3
                        self.out_widget.clear_output()
                        out_dict = self.graph.pull_node(node.label)
                        out = (
                            tuple(p for p in out_dict.values())
                            if len(out_dict) > 1
                            else list(out_dict.values())[0]
                        )
                        # out = run.pull_node(
                        #     base.get_updated_graph(self.graph), node.label, db=self.db
                        # )
                    elif command in ["expand", "collapse"]:
                        if self.graph.nodes[node_name].expanded:
                            self.graph.collapse(node_name)
                        else:
                            self.graph.expand(node_name)
                        self.update_gui()
                    elif command == "ungroup":
                        self.graph.ungroup_node(node_name)
                        self.update_gui()

        if out is not None:
            self.out_widget.clear_output()
            with self.out_widget:
                if command == "run":
                    display(out)
                elif command == "source":
                    print(out)

    def _handle_ai_send(self, b):
        """Handle AI prompt, display prompt, response and runtime."""
        # Attempt to load the node_store module from the AI_STORAGE directory first.
        try:
            from pathlib import Path
            import importlib.util
            import sys

            module_path = Path(paths.AI_STORAGE) / "node_store.py"
            if module_path.is_file():
                spec = importlib.util.spec_from_file_location(
                    "node_store_ai", module_path
                )
                mod = importlib.util.module_from_spec(spec)
                sys.modules["node_store_ai"] = mod
                spec.loader.exec_module(mod)  # type: ignore[assignment]
                handle = getattr(mod, "handle_ai_send")
            else:
                from pyiron_ai.node_store import handle_ai_send as handle
        except Exception:
            from pyiron_ai.node_store import handle_ai_send as handle
        handle(self)

    def update_gui(self, export_data=True, sleep_time=0.2):
        data = {
            "nodes": _nodes_to_gui(self.graph),
            "edges": _edges_to_gui(self.graph),
            "date": str(self._counter),
        }
        self._counter += 1

        # Validate GUI consistency before sending data to the frontend
        errors = validate_gui_consistency(self.graph)
        if errors:
            print("GUI validation errors:", errors)
            # Abort updating the GUI if validation fails
            return data

        time.sleep(sleep_time)
        if export_data:
            self.flow_widget.mydata = json.dumps(data)
            with open("data.json", "w") as f:
                json.dump(data, f)

        return data

    def update_graph_view(self, sleep_time=0.2):
        if not hasattr(self, "_thread") or not self._thread.is_alive():
            self._thread = threading.Thread(
                target=self.update_gui,
                kwargs={"export_data": True, "sleep_time": sleep_time},
            )
            self._thread.start()

    def add_node(self, node_path, label):
        """
        Load a node from the library and add it to the current graph.
        Provides detailed feedback via the widget's log area.
        """
        import os
        import sys
        
        # -----------------------------------------------------------------
        # Primary attempt: use the existing helper which supports .py files
        # and dotted import paths. Pass the graph instance for configuration.
        # -----------------------------------------------------------------
        try:
            # Get debug setting from main widget (if available)
            debug = self.main_widget.debug if self.main_widget else False
            node = get_node_from_path(node_path, log=self.log_widget, graph=self.graph, debug=debug)
            if debug:
                self.log_widget.append_stdout(f"  -> get_node_from_path returned: {node}\n")
                self.log_widget.append_stdout(f"  -> Node id: {id(node)}\n")
        except Exception:
            node = None
        # -----------------------------------------------------------------
        # Fallback: try importing the module directly and retrieve the node
        # class/function using the provided label.
        # -----------------------------------------------------------------
        if node is None:
            try:
                import importlib

                # Determine if we should reload modules based on graph configuration
                force_reload = self.graph.force_module_reload
                if force_reload is None:
                    # Fall back to environment variable
                    force_reload = os.getenv("PYIRONFLOW_RELOAD_MODULES", "false").lower() == "true"

                # Import the module specified by node_path (e.g., "my_pkg.my_node_module")
                module = None
                if force_reload and node_path in sys.modules:
                    module = importlib.reload(sys.modules[node_path])
                else:
                    module = importlib.import_module(node_path)
                
                # Attempt to get the attribute matching the label (class or function name)
                if module is not None:
                    candidate = getattr(module, label, None)
                    if candidate is None:
                        # As a fallback, try a capitalized version of the label
                        candidate = getattr(module, label.capitalize(), None)
                    if candidate is None:
                        raise ImportError(
                            f"Attribute '{label}' not found in module '{node_path}'."
                        )
                    # Instantiate if it is a class; otherwise assume it is already a node instance.
                    # If reloading is enabled and the candidate is a class, ensure we get the latest version
                    if force_reload and isinstance(candidate, type) and hasattr(candidate, '__module__'):
                        # Reload the module that defines this class
                        candidate_module = candidate.__module__
                        if candidate_module in sys.modules:
                            importlib.reload(sys.modules[candidate_module])
                            # Re-import the module and get the class again
                            module = importlib.import_module(node_path)
                            candidate = getattr(module, label, None) or getattr(module, label.capitalize(), None)

                    node = candidate() if isinstance(candidate, type) else candidate
            except Exception as e:
                msg = f"⚠ Failed to load node '{node_path}': {e}"
                if hasattr(self, "log_widget"):
                    self.log_widget.append_stdout(msg + "\n")
                else:
                    print(msg)
                return

        # -----------------------------------------------------------------
        # At this point we have a valid node instance. Assign the label
        # supplied by the UI and add it to the graph.
        # -----------------------------------------------------------------
        try:
            node.label = label
            self.graph.add_node(node)
        except Exception as e:
            err_msg = f"⚠ Error adding node to graph: {e}"
            if hasattr(self, "log_widget"):
                self.log_widget.append_stdout(err_msg + "\n")
            else:
                print(err_msg)
            return

        # Refresh the GUI to display the new node.
        self.update_gui()


############################################################################################################
# pyironflow_widget
############################################################################################################


class PyironFlow:
    def __init__(
        self,
        wf_list=None,
        hash_nodes=False,
        gui_layout: GUILayout | None = None,
        # db: pyiron_database.PostgreSQLInstanceDatabase | None = None,
        db=None,
        workflow_path: str | pathlib.Path = None,
        nodes_path: Optional[str | pathlib.Path] = None,
        force_module_reload: bool | None = None,
        debug: bool = False,
    ):
        # Resolve default paths from configuration if not provided.
        if workflow_path is None:
            workflow_path = paths.WORKFLOW_STORAGE
        if nodes_path is None:
            # Try to use pyiron_nodes path if available
            try:
                import pyiron_nodes
                nodes_path = pyiron_nodes.__path__[0]
            except ImportError:
                # Fall back to workflow storage if pyiron_nodes is not available
                nodes_path = paths.WORKFLOW_STORAGE
        gui_layout = GUILayout() if gui_layout is None else gui_layout

        # create empty workflow directory if it does not exist
        if not os.path.exists(workflow_path):
            os.makedirs(workflow_path)

        self.workflow_path = workflow_path
        if wf_list is None:
            wf_list = [Graph(label="Workflow")]

        self.hash_nodes = hash_nodes
        self.db = db
        # if hash_nodes:
        #     self.db = create_db() if db is None else db
        #     print(f"Database created: {self.db}")
        # else:
        #     self.db = None

        self.gui_layout = gui_layout
        self.nodes_path = nodes_path
        
        # Store settings for all graphs
        self.force_module_reload = force_module_reload
        self.debug = debug
        
        # Ensure the nodes_path is in sys.path for dynamic imports
        if self.nodes_path is not None:
            # Convert to an absolute path to avoid relative path issues
            nodes_path_str = str(self.nodes_path)
            nodes_path_abs = str(pathlib.Path(os.path.abspath(nodes_path_str)).parent)
            if nodes_path_abs not in sys.path:
                sys.path = [nodes_path_abs] + sys.path

        self.wf_widgets: List[PyironFlowWidget] = []  # list of PyironFlowWidget objects
        for wf in wf_list:
            # if isinstance(wf, str):
            #     wf = graph_json._load_graph(pathlib.Path(workflow_path) / wf)
            widget = PyironFlowWidget(
                wf=wf,
                gui_layout=gui_layout,
                main_widget=self,
                db=self.db,
                workflow_path=workflow_path,
                nodes_path=self.nodes_path,
            )
            # Apply force_module_reload setting to the widget's graph (after widget creation)
            # PyironFlowWidget creates a copy of the graph, so we need to set it on the copy
            widget.graph.force_module_reload = force_module_reload
            self.wf_widgets.append(widget)

        self.set_tab_widget()
        # Observe the selected_index attribute of the tab widget
        self.tab_widget.observe(self.on_tab_change, names="selected_index")

        selected_index = self.tab_widget.selected_index
        wf = self.wf_widgets[selected_index]
        # Give the frontend a moment to initialise before sending data
        import time

        time.sleep(0.5)
        wf.update_graph_view()
        self.accordion_widget = widgets.Output()
        with self.accordion_widget:
            display(wf.accordion_widget)

        # Immediately update the GUI after the accordion widget is displayed.
        # A short short pause gives the frontend a moment to render before data is sent.
        time.sleep(0.1)
        wf.update_gui(export_data=True, sleep_time=0)

        self.h_scroll = widgets.IntSlider(
            value=gui_layout.output_widget_width,
            min=0,
            max=gui_layout.flow_widget_width + gui_layout.output_widget_width,
            readout=False,
        )
        self.h_scroll.layout.width = (
            f"{gui_layout.flow_widget_width+gui_layout.output_widget_width+15}px"
        )
        self.h_scroll.layout.margin = "0px 0px 0px 0px"
        self.h_scroll.layout.border = "1px solid black"
        self.h_scroll.layout.height = "5px"

        self.h_scroll.observe(self.update_width, names="value")
        self.h_scroll.value = gui_layout.output_widget_width
        # Layout widths will be initialized by the update_width observer
        # Assemble the main GUI layout without a global delete button.
        self.gui = widgets.VBox(
            [
                widgets.HBox(
                    [self.accordion_widget, self.tab_widget],
                    layout=widgets.Layout(border="1px solid black", width="100%"),
                ),
                self.h_scroll,
            ]
        )
        # Ensure the VBox has a layout object (override with a minimal Layout stub)
        self.gui.layout = widgets.Layout()
        # Ensure layout widths are correctly applied at initialization
        self.update_width({"new": self.h_scroll.value})
        # Explicitly set the tab widget to full width to guarantee correct initial layout
        self.tab_widget.layout.width = f"{self.gui_layout.flow_widget_width + self.gui_layout.output_widget_width}px"
        # Explicitly set the overall GUI width to avoid narrow initial rendering
        self.gui.layout.width = f"{self.gui_layout.flow_widget_width + self.gui_layout.output_widget_width}px"
        # The explicit width setting for the tab widget ensures the GUI displays correctly without requiring the user to move the slider.
        # self.tab_widget.layout.width = f"{self.gui_layout.flow_widget_width + self.gui_layout.output_widget_width}px"

    def update_width(self, change):
        new_width = f'{change["new"]}px'
        # Adjust accordion visibility: hide completely when width is zero
        if change["new"] == 0:
            self.accordion_widget.layout.display = "none"
            # Collapse flex space when hidden
            self.accordion_widget.layout.flex = "0 0 0px"
        else:
            self.accordion_widget.layout.display = ""
            # Restore flex to allow accordion to occupy its width
            self.accordion_widget.layout.flex = "0 0 auto"
        self.accordion_widget.layout.width = new_width
        flow_width = (
            self.gui_layout.flow_widget_width
            + self.gui_layout.output_widget_width
            - change["new"]
        )
        self.tab_widget.layout.width = f"{flow_width}px"
        # Ensure the tab widget expands to fill remaining space
        self.tab_widget.layout.flex = "1 1 auto"

    def _make_tab_content(self, wf_widget, index):
        """Return the flow widget for the tab without extra buttons."""
        return wf_widget.flow_widget

    def _rebuild_tab_children(self):
        """Re‑build the Tab widget children with per‑tab close buttons."""
        children = [
            self._make_tab_content(wf, i) for i, wf in enumerate(self.wf_widgets)
        ]
        children.append(widgets.Output())  # placeholder for '+'
        self.tab_widget.children = tuple(children)
        # Update titles
        for i, wf in enumerate(self.wf_widgets):
            self.tab_widget.set_title(i, wf.graph.label)
        self.tab_widget.set_title(len(self.wf_widgets), "+")

    def set_tab_widget(self):
        self.tab_widget = widgets.Tab()
        self._rebuild_tab_children()
        return self.tab_widget

    def delete_tab(self, index: int = None):
        """
        Delete a workflow tab.

        If ``index`` is ``None``, the currently selected tab is used.
        The special ``+`` tab cannot be deleted.
        Guarantees at least one workflow tab remains – creates a default if none remain.
        """
        if index is None:
            index = self.tab_widget.selected_index

        # Identify the index of the “+” tab
        plus_index = len(self.wf_widgets)  # '+' tab is always after the last workflow
        if index == plus_index:
            # Do not delete the “+” tab
            return

        # Validate index bounds
        if index < 0 or index >= len(self.wf_widgets):
            return

        # Remove the workflow widget and its corresponding tab
        del self.wf_widgets[index]
        children = list(self.tab_widget.children)
        del children[index]
        self.tab_widget.children = tuple(children)

        # Reset titles list to avoid duplicate '+' entries
        self.tab_widget.titles = []

        # Re‑assign titles for all remaining workflow tabs
        for i, wf in enumerate(self.wf_widgets):
            self.tab_widget.set_title(i, wf.graph.label)

        # Ensure the '+' placeholder tab remains at the end with the correct title
        self.tab_widget.set_title(len(self.wf_widgets), "+")

        # If no workflow tabs remain, create a default one
        if not self.wf_widgets:
            default_wf = Graph(label="Workflow", force_module_reload=self.force_module_reload)
            self.wf_widgets.append(
                PyironFlowWidget(
                    wf=default_wf,
                    gui_layout=self.gui_layout,
                    main_widget=self,
                    db=self.db,
                    workflow_path=self.workflow_path,
                    nodes_path=self.nodes_path,
                )
            )
            self.tab_widget.children = (
                self.wf_widgets[0].flow_widget,
                widgets.Output(),
            )
            self.tab_widget.set_title(0, default_wf.label)
            self.tab_widget.set_title(1, "+")

        # Adjust selected_index to point to a valid workflow tab
        if self.tab_widget.selected_index >= len(self.wf_widgets):
            self.tab_widget.selected_index = max(0, len(self.wf_widgets) - 1)

        # Ensure layout widths are consistent after any tab change or deletion
        self.update_width({"new": self.h_scroll.value})

    def on_tab_change(self, change):
        """Handle tab selection changes, including adding new tabs."""
        new_index = change["new"]
        if change["name"] == "selected_index":
            # If the user clicked the '+' placeholder tab, create a new workflow tab
            if self.tab_widget.titles[new_index] == "+":
                new_wf = Graph(label=f"Workflow_{len(self.wf_widgets)}", force_module_reload=self.force_module_reload)
                self.wf_widgets.append(
                    PyironFlowWidget(
                        wf=new_wf,
                        gui_layout=self.gui_layout,
                        main_widget=self,
                        db=self.db,
                        workflow_path=self.workflow_path,
                        nodes_path=self.nodes_path,
                    )
                )
                # Rebuild tab children to include per‑tab close button
                self._rebuild_tab_children()
            # After any tab change (including addition), update the displayed workflow
            selected_index = self.tab_widget.selected_index
            wf_widget = self.wf_widgets[selected_index]
            wf_widget.update_gui()
            self.graph = wf_widget.graph  # make it accessible to the pyiron_flow object
            with self.accordion_widget:
                self.accordion_widget.clear_output()
                display(wf_widget.accordion_widget)

    def _repr_html_(self):
        # Ensure layout widths are correct before display
        self.update_width({"new": self.h_scroll.value})
        # Display the GUI and immediately push the graph data to the frontend.
        display(self.gui)

        selected_index = self.tab_widget.selected_index
        wf = self.wf_widgets[selected_index]
        wf.update_gui(export_data=True, sleep_time=0.2)
