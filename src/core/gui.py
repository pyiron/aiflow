from __future__ import annotations

from dataclasses import dataclass, field, asdict
from .edge import Edge
from .node import GroupNode, Node, Port, get_node_from_path
from .graph import Graph
from .workflow import Workflow
# Attempt to import pandas; if unavailable, provide a minimal stub.
try:
    import pandas as pd
except ImportError:  # pragma: no cover
    class _DummyDataFrame(list):
        """Fallback DataFrame implementation providing only the methods used in the GUI code."""

        def __init__(self, data):
            super().__init__(data)

        def __repr__(self):
            return f"_DummyDataFrame({list(self)})"

        def _repr_html_(self):
            return self.__repr__()

        def to_dict(self, orient=None):
            if orient == "records" or orient is None:
                return list(self)
            return {"data": list(self)}

        def to_json(self, *args, **kwargs):
            import json

            return json.dumps(list(self))

    class _DummyPD:
        DataFrame = _DummyDataFrame

    pd = _DummyPD()

# Attempt to import numpy; if unavailable, provide a minimal stub.
try:
    import numpy as np
except ImportError:  # pragma: no cover
    class _DummyNDArray(list):
        """A minimal stand‑in for numpy.ndarray used only for type checks."""
        pass

    class _DummyNP:
        ndarray = _DummyNDArray

    np = _DummyNP()

import time
import json
import threading
import sys
from IPython.display import display

try:
    from src.pyironflow.reactflow import ReactFlowWidget
    from src.pyironflow.treeview import TreeView
except ImportError:
    # Minimal stubs for environments where pyironflow is unavailable (e.g., unit tests)
    print("Import of pyironflow failed")
    class ReactFlowWidget:
        def __init__(self, *args, **kwargs):
            self.mydata = None

    class TreeView:
        def __init__(self, *args, **kwargs):
            self.gui = None
            self.flow_widget = None

import inspect
import json
import os
import pathlib
import threading
import time
from typing import Optional, Union, List
import pygments
import warnings

# Attempt to import ipywidgets; if unavailable, provide minimal stubs.
try:
    import ipywidgets as widgets
except ImportError:  # pragma: no cover
    class _DummyWidget:
        def __init__(self, *args, **kwargs):
            pass

        def observe(self, *args, **kwargs):
            pass

        def __setattr__(self, name, value):
            # Allow setting arbitrary attributes on dummy widgets.
            super().__setattr__(name, value)

    class _DummyWidgetsModule:
        Output = _DummyWidget
        Accordion = _DummyWidget
        VBox = _DummyWidget
        HBox = _DummyWidget
        IntSlider = _DummyWidget

    widgets = _DummyWidgetsModule()
# numpy already imported via fallback stub above; no need to import again.
# The display function is already imported earlier.

NotData = "NotData"


@dataclass
class GUILayout:
    flow_widget_width: int = 1200
    flow_widget_height: int = 800
    output_widget_width: int = 400


@dataclass
class paths:
    PYIRON_CORE_ROOT: str = pathlib.Path.home() / "pyiron_core_data"
    WORKFLOW_STORAGE: str = PYIRON_CORE_ROOT / "workflows"
    DATA_STORAGE: str = PYIRON_CORE_ROOT / ".storage"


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


def gui_data(node: Node, key: str = None, expanded: bool = False) -> GuiData:
    """Create GuiData for a node, correctly flagging groups."""
    label = key
    if node is None:
        return GuiData(label=label)

    port_types = [str(p.type) for p in node.inputs.values()]
    port_values = [p.value for p in node.inputs.values()]
    target_values = [
        (_to_jsonifyable(v) if not isinstance(v, Node) else NotData)
        for v in port_values
    ]
    is_connected = [isinstance(v, (Port, Node)) for v in port_values]
    target_types = [
        "None" if (t == "builtins.NoneType") or connected else t
        for t, connected in zip(port_types, is_connected)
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
        from .node import GroupNode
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

    max_x = max(
        (getattr(v, "position", {}).get("x", 0) for v in sorted_nodes),
        default=0,
    )
    for i, node in enumerate(sorted_nodes):
        if not _is_visible(node):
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
            parent_label = v.parent if isinstance(v.parent, str) else getattr(v.parent, "label", None)
            if parent_label in graph.nodes:
                gui_node.parentId = parent_label
                gui_node.extent = "parent"
        if hasattr(v, "subgraph"):
            gui_node.style.backgroundColor = "rgba(255, 165, 0, 0.3)"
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
        from .node import GroupNode
    except Exception:
        GroupNode = None

    def _collect_hidden(node, parent_collapsed=False):
        """Collect labels of nodes that are hidden because they belong to a collapsed group."""
        hidden = set()
        is_collapsed = parent_collapsed or (isinstance(node, GroupNode) and not getattr(node, "expanded", False))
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
        if edge.source in collapsed_child_labels or edge.target in collapsed_child_labels:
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
            if isinstance(node, GroupNode) and getattr(node, "expanded", False) and node.label not in collapsed_child_labels:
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
        from .node import GroupNode
    except Exception:
        GroupNode = None

    def _collect_hidden(node, parent_collapsed=False):
        """Collect labels of nodes that are hidden because they belong to a collapsed group."""
        hidden = set()
        # If this node is a GroupNode and either it is collapsed or its parent is collapsed,
        # all of its children are hidden.
        is_collapsed = parent_collapsed or (isinstance(node, GroupNode) and not getattr(node, "expanded", False))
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
                errors.append(f"Parent node '{parent_id}' appears after child node '{nid}' in GUI order.")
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

        self._reactflow_widget_status = "ina"
        self._sleep = sleep

    def on_value_change(self, change):
        command, node_name = change["new"].split(":")
        if command == "finished":
            self._reactflow_widget_status = "done"

    def _update_graph_view(self, w):
        w.observe(self.on_value_change, names="commands")
        self._reactflow_widget_status = "running"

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
        # time.sleep(0.2)

        w.mydata = json.dumps(data)

        time.sleep(self._sleep)  # wait to give the gui time to finalize the graph

    def _repr_html_(self):
        """
        Display the graph using the ReactFlowWidget.

        This method initializes a ReactFlowWidget, updates the graph view in a separate thread,
        and returns the widget for display.
        """

        w = ReactFlowWidget(
            layout={
                "width": f"{self._width}px",
                "height": f"{self._height}px",
            }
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

        if wf is None:
            graph = Graph("Workflow")
        elif isinstance(wf, Workflow):
            graph = wf._graph.copy()
        elif isinstance(wf, Graph):
            graph = wf.copy()  # TODO: copy
        else:
            raise ValueError("wf must be a Workflow or Graph object")

        self.graph = graph
        self.main_widget = main_widget
        self.db = db
        self.workflow_path = workflow_path

        self.flow_widget = ReactFlowWidget(
            layout={
                "width": "100%",
                "height": f"{gui_layout.flow_widget_height}px",
            }
        )
        self.flow_widget.observe(self.on_value_change, names="commands")

        layout_accordion_widgets = {
            "border": "1px solid black",
            "width": "100%",
            "max_height": f"{gui_layout.flow_widget_height}px",
            "overflow": "auto",
        }

        self.log_widget = widgets.Output(layout=layout_accordion_widgets)

        # Button to clear the log output
        self.clear_log_button = widgets.Button(
            description="Clear Log",
            icon="trash",
            layout=widgets.Layout(width="100%")
        )
        self.clear_log_button.on_click(lambda _: self.log_widget.clear_output())

        # Container combining button and log output
        self.log_container = widgets.VBox([self.clear_log_button, self.log_widget])

        self.out_widget = widgets.Output(layout=layout_accordion_widgets)
        self.tree_widget = TreeView(
            log=self.log_widget,
            layout=layout_accordion_widgets,
            root_path=nodes_path,
        )
        self.tree_widget.flow_widget = self

        self.accordion_widget = widgets.Accordion(
            layout={
                "height": f"{gui_layout.flow_widget_height}px",
                "overflow": "auto",
            },
        )
        self.accordion_widget.children = [
            self.tree_widget.gui,
            self.out_widget,
            self.log_container,
        ]
        self.accordion_widget.titles = ["Node Library", "Output", "Logging Info"]
        self._counter = 0
        # Immediately send graph data to the frontend to avoid an empty initial view.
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
                    print("refreshGraphView")
                    self.update_gui()
                elif command == "saveFlow":
                    print("saveFlow")
                    # graph_json._save_graph(
                    #     self.graph, overwrite=True, workflow_dir=self.workflow_path
                    # )
                elif command == "restoreFlow":
                    print("restoreFlow")
                    # self.graph = graph_json._load_graph(
                    #     f"{self.graph.label}.json", workflow_dir=self.workflow_path
                    # )
                    self.update_gui()
                elif command == "clearFlow":
                    print("clearFlow")
                    label = self.graph.label
                    self.graph = Graph(label=label)
                    tab = self.main_widget.tab_widget
                    tab.set_title(tab.selected_index, self.graph.label)
                    self.update_gui()
                elif command == "saveWorkflowName":
                    print("saveWorkflowName: ", node_name)
                    self.graph.label = node_name
                    tab = self.main_widget.tab_widget
                    tab.set_title(tab.selected_index, self.graph.label)
                    self.update_gui()  # ???
                elif command == "selected_nodes":
                    self._selected_nodes = node_name.split(",")
                elif command == "groupSelectedNodes":
                    print("group_nodes: ", self._selected_nodes)
                    self.graph.group_nodes(self._selected_nodes)
                    self.update_gui()

                elif command == "add_node":
                    print("add_node: ", node_name)
                    self.add_node(node_name, node_name)
                elif command == "add_edge":
                    print("add_edge: ", node_name)
                    self.graph.add_edge(self._parse_edge_string(node_name))
                    self.update_gui()
                elif command == "delete_node":
                    print("delete_node: ", node_name)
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
                    print("finished")
                elif command == "change_node_value":
                    print("change_node_value1: ", node_name, type(node_name))
                    var_dict = json.loads(node_name)
                    print("var_dict: ", var_dict)
                    self.graph.change_node_input(
                        node_label=var_dict["label"],
                        input_port_label=var_dict["handle"],
                        value=var_dict["value"],
                    )
                elif node_name in self.graph.nodes.keys():
                    node = self.graph.nodes[node_name]
                    if command == "source":
                        self.accordion_widget.selected_index = 1
                        if isinstance(node, GroupNode):
                            code = "# Needs implementation"
                        elif isinstance(node, Node):
                            code = f"# {node._module_path} \n" 
                            code += node._source   

                        out = pygments.highlight(
                            code,
                            pygments.lexers.Python2Lexer(),
                            pygments.formatters.TerminalFormatter(),
                        )

                    elif command == "run":
                        self.accordion_widget.selected_index = 1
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
                        print("expanded: ", self.graph.nodes[node_name].expanded, node_name)
                        if self.graph.nodes[node_name].expanded:
                            self.graph.collapse(node_name)
                        else:
                            self.graph.expand(node_name)
                        self.main_widget.redraw()
                    elif command == "ungroup":
                        self.graph.ungroup_node(node_name)
                        self.main_widget.redraw()

        if out is not None:
            self.out_widget.clear_output()
            with self.out_widget:
                if command == "run":
                    display(out)
                elif command == "source":
                    print(out)

    def update_gui(self, export_data=True, sleep_time=0.2):
        # opt_graph = base.get_updated_graph(self.graph)
        opt_graph = self.graph
        data = {
            "nodes": _nodes_to_gui(opt_graph),
            "edges": _edges_to_gui(opt_graph),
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

        return data

    def update_graph_view(self, sleep_time=0.2):
        if not hasattr(self, "_thread") or not self._thread.is_alive():
            self._thread = threading.Thread(
                target=self.update_gui,
                kwargs={"export_data": True, "sleep_time": sleep_time},
            )
            self._thread.start()

    def add_node(self, node_path, label):
        print(f"Adding node {label} from {node_path}")
        node = get_node_from_path(node_path)
        node.label = label
        self.graph.add_node(node)
        if not hasattr(self.graph, "_new_nodes"):
            self.graph._new_nodes = set()
        self.graph._new_nodes.add(label)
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
        workflow_path: str | pathlib.Path = paths.WORKFLOW_STORAGE,
        nodes_path: Optional[str | pathlib.Path] = None,
    ):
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
        # Ensure the nodes_path is in sys.path for dynamic imports
        if self.nodes_path is not None:
            # Convert to an absolute path to avoid relative path issues
            nodes_path_str = str(self.nodes_path)
            nodes_path_abs = str(pathlib.Path(os.path.abspath(nodes_path_str)).parent)
            if nodes_path_abs not in sys.path:
                print("added node path: ", nodes_path_abs)
                sys.path = [nodes_path_abs] + sys.path

        self.wf_widgets: List[PyironFlowWidget] = [] # list of PyironFlowWidget objects
        for wf in wf_list:
            # if isinstance(wf, str):
            #     wf = graph_json._load_graph(pathlib.Path(workflow_path) / wf)
            self.wf_widgets.append(
                PyironFlowWidget(
                    wf=wf,
                    gui_layout=gui_layout,
                    main_widget=self,
                    db=self.db,
                    workflow_path=workflow_path,
                    nodes_path=self.nodes_path,
                )
            )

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
        import time
        time.sleep(0.1)
        wf.update_gui(export_data=True, sleep_time=0)

        self.h_scroll = widgets.IntSlider(
            value=10,
            min=0,
            max=gui_layout.flow_widget_width + gui_layout.output_widget_width,
            readout=False,
        )
        self.h_scroll.layout.width = (
            f"{gui_layout.flow_widget_width+ gui_layout.output_widget_width+15}px"
        )
        self.h_scroll.layout.margin = "0px 0px 0px 0px"
        self.h_scroll.layout.border = "1px solid black"
        self.h_scroll.layout.height = "5px"

        self.h_scroll.observe(self.update_width, names="value")

        self.gui = widgets.VBox(
            [
                widgets.HBox(
                    [
                        self.accordion_widget,
                        self.tab_widget,
                    ],
                    layout={"border": "1px solid black"},
                ),
                self.h_scroll,
            ]
        )
        # call h_scroll event to set the initial width
        self.h_scroll.value = gui_layout.output_widget_width

    def update_width(self, change):
        new_width = f'{change["new"]}px'
        self.accordion_widget.layout.width = new_width
        flow_width = (
            self.gui_layout.flow_widget_width
            + self.gui_layout.output_widget_width
            - change["new"]
        )
        self.tab_widget.layout.width = f"{flow_width}px"

    def set_tab_widget(self):
        self.tab_widget = widgets.Tab()
        self.tab_widget.children = [
            widget.flow_widget for widget in self.wf_widgets
        ] + [widgets.Output()]

        self.tab_widget.titles = [wf.graph.label for wf in self.wf_widgets] + ["+"]
        return self.tab_widget

    def delete_tab(self, index):
        print(f"Deleting tab {index}")
        self.tab_widget.children = (
            self.tab_widget.children[:index] + self.tab_widget.children[index + 2 :]
        )
        self.tab_widget.titles = (
            self.tab_widget.titles[:index] + self.tab_widget.titles[index + 2 :]
        )
        self.wf_widgets = self.wf_widgets[:index] + self.wf_widgets[index + 1 :]
        self.update_accordion(0)

    def on_tab_change(self, change):
        new_index = change["new"]
        if change["name"] == "selected_index":
            if self.tab_widget.titles[new_index] == "+":
                # Create a new tab
                new_index = len(self.tab_widget.children) - 1
                new_wf = Graph(label="Workflow_" + str(new_index))
                print(
                    f"Creating new tab for {new_wf.label}",
                    len(self.wf_widgets),
                    new_index,
                )
                self.wf_widgets.append(
                    PyironFlowWidget(
                        workflow_path=self.workflow_path,
                        wf=new_wf,
                        gui_layout=self.gui_layout,
                        main_widget=self,
                        nodes_path=self.nodes_path,
                    )
                )

                # Add the new tab to the list of children of an ipywidgets.Tab widget
                self.tab_widget.children = self.tab_widget.children[:-1] + (
                    self.wf_widgets[-1].flow_widget,
                    widgets.Output(),
                )

                for i, title in enumerate(
                    list(self.tab_widget.titles[:-2])
                    + [self.wf_widgets[-1].graph.label, "+"]
                ):
                    self.tab_widget.set_title(i, title)

            selected_index = self.tab_widget.selected_index
            wf_widget = self.wf_widgets[selected_index]
            wf_widget.update_gui()
            self.graph = wf_widget.graph  # make it accessible to the pyiron_flow object
            with self.accordion_widget:
                self.accordion_widget.clear_output()
                display(wf_widget.accordion_widget)

    def redraw(self):
        print("redraw", self.tab_widget.selected_index)
        wf_widget = self.wf_widgets[self.tab_widget.selected_index]

        # graph = base.copy_graph(wf_widget.graph)
        graph = wf_widget.graph  # TODO: copy
        wf_widget.graph = Graph(label=graph.label)
        wf_widget.update_graph_view(sleep_time=0.1)
        time.sleep(0.2)
        print("redraw_reset: ", wf_widget.graph.label)
        wf_widget.graph = graph
        wf_widget.update_graph_view()

    def update_tab_children(self):
        tab_children = list(self.tab_widget.children)
        for i, wf_widget in enumerate(self.wf_widgets):
            if i == self.tab_widget.selected_index:
                print("Updating tab ", i)
                tab_children[i] = wf_widget.flow_widget
        self.tab_widget.children = tab_children

    def _repr_html_(self):
        # Display the GUI and immediately push the graph data to the frontend.
        display(self.gui)

        selected_index = self.tab_widget.selected_index
        wf = self.wf_widgets[selected_index]
        wf.update_gui(export_data=True, sleep_time=0.2)
