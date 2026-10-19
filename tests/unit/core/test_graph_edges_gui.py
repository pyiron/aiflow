# import pytest

# def test_edges_hidden_in_collapsed_group():
#     """
#     Verify that after grouping nodes and collapsing the group,
#     internal edges between child nodes are not present in the GUI edge list.
#     """
#     # Import core classes through the re-exported package
#     from aiflow.core.graph import Graph, Node, Edge
#     from aiflow.gui.gui import _nodes_to_gui, _edges_to_gui

#     # Create a simple graph with three nodes forming internal connections
#     graph = Graph()
#     a = Node("A")
#     a.add_output("out")
#     b = Node("B")
#     b.add_input("in")
#     b.add_output("out")
#     c = Node("C")
#     c.add_input("in")
#     # Connect A -> B and B -> C (both internal)
#     graph.add_node(a)
#     graph.add_node(b)
#     graph.add_node(c)
#     graph.add_edge(Edge("A", "out", "B", "in"))
#     graph.add_edge(Edge("B", "out", "C", "in"))

#     # Group the three nodes together
#     group_node = graph.group_nodes(["A", "B", "C"])

#     # Ensure the group is collapsed (expanded=False by default)
#     assert not getattr(group_node, "expanded", False)

#     # GUI representations after grouping (collapsed)
#     gui_nodes = _nodes_to_gui(graph)
#     gui_edges = _edges_to_gui(graph)

#     # Only the group node should be present in the GUI node list
#     node_ids = [node["id"] for node in gui_nodes]
#     assert len(node_ids) == 1
#     assert node_ids[0].startswith("group_")

#     # No edges should be present because internal edges are hidden
#     assert len(gui_edges) == 0, f"Expected no GUI edges, got {len(gui_edges)}"

#     # Now expand the group and verify that internal edges become visible
#     graph.expand(group_node.label)
#     expanded_gui_edges = _edges_to_gui(graph)
#     # After expansion, the internal edges should be present (both A->B and B->C)
#     expected_edges = {("A", "out", "B", "in"), ("B", "out", "C", "in")}
#     actual_edges = {(e["source"], e["sourceHandle"], e["target"], e["targetHandle"]) for e in expanded_gui_edges}
#     assert expected_edges.issubset(actual_edges), "Internal edges missing after expanding group"
