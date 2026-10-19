# import json
# import pytest

# from aiflow.core.graph import Graph
# from aiflow.core.node import Node, Port, GroupNode
# from aiflow.core.edge import Edge
# from aiflow.gui.gui import (
#     gui_data,
#     _nodes_to_gui,
#     _edges_to_gui,
#     validate_gui_consistency,
#     NotData,
# )

# def test_gui_data_basic_node():
#     # Create a simple node with one input and one output
#     node = Node(label="n1")
#     node.add_input("in", str, value=42)
#     node.add_output("out", int, value=0)

#     # Set a dummy status attribute used in gui_data
#     node.last_run_status = "Done"

#     data = gui_data(node, key="n1", expanded=False)

#     # Basic fields should be set correctly
#     assert data.label == "n1"
#     assert "out" in data.source_labels
#     assert "self" in data.source_labels
#     assert "in" in data.target_labels
#     # The input value should be converted to a JSON‑serialisable form
#     assert data.target_values == [42]
#     # The input type should be string representation
#     assert data.target_types == ["str"]
#     # Source values list last entry should be the node status
#     assert data.source_values[-1] == "Done"
#     # Not a group node
#     assert not data.is_group

# def test_nodes_and_edges_to_gui_and_validation():
#     # Build a minimal graph with two nodes and one edge
#     g = Graph(label="testgraph")
#     n_a = Node(label="A")
#     n_a.add_input("inp", int, value=1)
#     n_a.add_output("out", int, value=0)

#     n_b = Node(label="B")
#     n_b.add_input("inp", int, value=2)
#     n_b.add_output("out", int, value=0)

#     g.add_node(n_a)
#     g.add_node(n_b)
#     # Create edge A/out -> B/inp
#     g.add_edge(Edge(source=n_a.label, sourceHandle="out", target=n_b.label, targetHandle="inp"))

#     # Convert to GUI structures
#     nodes_gui = _nodes_to_gui(g)
#     edges_gui = _edges_to_gui(g)

#     # Nodes should be a list of dicts containing expected keys
#     assert isinstance(nodes_gui, list)
#     node_ids = {n["id"] for n in nodes_gui}
#     assert {"A", "B"} <= node_ids

#     # Edges should reference existing node ids
#     assert isinstance(edges_gui, list)
#     for e in edges_gui:
#         assert e["source"] in node_ids
#         assert e["target"] in node_ids

#     # Validation should return an empty list (no errors)
#     errors = validate_gui_consistency(g)
#     assert errors == []

# def test_group_node_collapsed_hides_children():
#     # Create a group node with a child node inside
#     g = Graph(label="groupgraph")
#     child = Node(label="child")
#     child.add_input("inp", int, value=5)
#     child.add_output("out", int, value=0)

#     group = GroupNode(label="grp", subgraph=Graph())
#     # Attach child to group
#     group.subgraph.add_node(child)
#     # Also add child to top-level graph for GUI visibility
#     g.add_node(child)
#     # The group itself must have a parent attribute for proper handling in GUI
#     group.parent = None
#     group.expanded = False  # Collapsed

#     g.add_node(group)

#     # The group contains a subgraph node; ensure the child is hidden in GUI
#     nodes_gui = _nodes_to_gui(g)
#     node_ids = {n["id"] for n in nodes_gui}
#     # Only the group node should be present, child should be omitted because group is collapsed
#     assert "grp" in node_ids
#     assert "child" not in node_ids

#     # Validation should not report missing child nodes because they are hidden
#     errors = validate_gui_consistency(g)
#     assert errors == []

# def test_group_node_expanded_shows_children_and_internal_edges():
#     # Create a group node with two children and an internal edge
#     g = Graph(label="expgroup")
#     child1 = Node(label="c1")
#     child1.add_input("inp", int, value=1)
#     child1.add_output("out", int, value=0)

#     child2 = Node(label="c2")
#     child2.add_input("inp", int, value=2)
#     child2.add_output("out", int, value=0)

#     group = GroupNode(label="grp", subgraph=Graph())
#     group.subgraph.add_node(child1)
#     group.subgraph.add_node(child2)
#     # Children will be shown automatically when the group is expanded
 
#     # internal edge within group (use positional arguments for Edge)
#     group.subgraph.add_edge(Edge(child1.label, "out", child2.label, "inp"))
#     group.expanded = True

#     g.add_node(group)

#     # When expanded, both children and the internal edge should appear in GUI
#     nodes_gui = _nodes_to_gui(g)
#     node_ids = {n["id"] for n in nodes_gui}
#     assert {"grp", "c1", "c2"} <= node_ids

#     edges_gui = _edges_to_gui(g)
#     # Should contain the internal edge from c1 to c2
#     internal_edges = [
#         e for e in edges_gui if e["source"] == "c1" and e["target"] == "c2"
#     ]
#     assert len(internal_edges) == 1

#     # Validation should still succeed
#     errors = validate_gui_consistency(g)
#     assert errors == []
