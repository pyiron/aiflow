# import json
# import tempfile

# import pytest
# import ipywidgets as widgets

# from aiflow.core.graph import Graph, Node, GroupNode
# from aiflow.core.edge import Edge
# from aiflow.gui.gui import PyironFlowWidget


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
