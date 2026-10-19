# import json
# import tempfile

# import pytest
# import ipytree
# import ipywidgets as widgets

# from aiflow.core.graph import Graph, Node, GroupNode
# from aiflow.core.edge import Edge
# from aiflow.gui.gui import PyironFlowWidget
# from aiflow.gui.treeview import TreeView
 

# def _create_dummy_flow():
#     """Create a minimal dummy flow_widget with a tree_container attribute."""
#     class DummyContainer:
#         def __init__(self):
#             self.children = []

#     class DummyFlow:
#         def __init__(self):
#             self.tree_container = DummyContainer()

#     return DummyFlow()

# def test_treeview_basic_widget():
#     """TreeView should instantiate its search box and tree widget."""
#     with tempfile.TemporaryDirectory() as tmpdir:
#         log_widget = widgets.Output()
#         layout = {"width": "100%"}
#         tv = TreeView(log=log_widget, layout=layout, root_path=tmpdir)

#         # Basic attributes
#         assert isinstance(tv.search_box, widgets.Text)
#         assert isinstance(tv.gui, ipytree.Tree)

#         # flow_widget is None until the surrounding widget sets it
#         assert tv.flow_widget is None

# def test_treeview_search_clears_previous_trees():
#     """Calling a search should clear any previous tree and show only one."""
#     with tempfile.TemporaryDirectory() as tmpdir:
#         log_widget = widgets.Output()
#         layout = {"width": "100%"}
#         tree = TreeView(log=log_widget, layout=layout, root_path=tmpdir)

#         # Attach a dummy flow widget that mimics the container used by PyironFlow
#         dummy_flow = _create_dummy_flow()
#         tree.flow_widget = dummy_flow

#         # Simulate a search change – this rebuilds the tree
#         tree._on_search_change({"new": "Bulk"})

#         # The dummy flow's container should now have exactly two children:
#         # the search box and a single Tree widget.
#         children = dummy_flow.tree_container.children
#         # Ensure the container was updated
#         assert len(children) == 2, f"Expected 2 children, got {len(children)}"
#         assert children[0] is tree.search_box, "First child should be the search box"
#         assert isinstance(children[1], ipytree.Tree), "Second child should be a Tree widget"

# def test_pyironflowwidget_updates_gui_correctly():
#     """PyironFlowWidget should serialize a simple graph into the ReactFlow payload."""
#     with tempfile.TemporaryDirectory() as tmpdir:
#         # Build a simple graph with two nodes and an edge
#         g = Graph(label="testgraph")
#         n_a = Node(label="A")
#         n_a.add_input("inp", int, value=1)
#         n_a.add_output("out", int, value=0)

#         n_b = Node(label="B")
#         n_b.add_input("inp", int, value=2)
#         n_b.add_output("out", int, value=0)

#         g.add_node(n_a)
#         g.add_node(n_b)
#         g.add_edge(Edge(source=n_a.label, sourceHandle="out", target=n_b.label, targetHandle="inp"))

#         # Instantiate the widget (main_widget not needed for this test)
#         widget = PyironFlowWidget(
#             workflow_path="dummy",
#             nodes_path=tmpdir,
#             wf=g,
#             gui_layout=None,
#             main_widget=None,
#             db=None,
#         )

#         # Force a GUI update and capture the JSON payload
#         widget.update_gui(export_data=True, sleep_time=0)
#         payload = json.loads(widget.flow_widget.mydata)

#         # Verify nodes are present
#         ids = {node["id"] for node in payload["nodes"]}
#         assert "A" in ids
#         assert "B" in ids

#         # Verify the single edge is present with correct handles
#         assert len(payload["edges"]) == 1
#         edge = payload["edges"][0]
#         assert edge["source"] == "A"
#         assert edge["target"] == "B"
#         assert edge["sourceHandle"] == "out"
#         assert edge["targetHandle"] == "inp"

# def test_collapsed_group_node_is_hidden_in_gui():
#     """When a GroupNode is collapsed, its children should not appear in the GUI output."""
#     with tempfile.TemporaryDirectory() as tmpdir:
#         # Create a collapsed group with a child node
#         child = Node(label="child")
#         child.add_input("inp", int, value=5)
#         child.add_output("out", int, value=0)

#         group = GroupNode(label="grp", subgraph=Graph())
#         group.subgraph.add_node(child)
#         group.expanded = False
#         group.parent = None  # ensure no parent is set

#         # Build the graph containing only the group (child stays inside the subgraph)
#         g = Graph(label="collapsed")
#         g.add_node(group)

#         # Instantiate the widget
#         widget = PyironFlowWidget(
#             workflow_path="dummy",
#             nodes_path=tmpdir,
#             wf=g,
#             gui_layout=None,
#             main_widget=None,
#             db=None,
#         )

#         # Update GUI and inspect the payload
#         widget.update_gui(export_data=True, sleep_time=0)
#         payload = json.loads(widget.flow_widget.mydata)

#         ids = {node["id"] for node in payload["nodes"]}

#         # The group node should be present, but the child should be hidden
#         assert "grp" in ids
#         assert "child" not in ids
