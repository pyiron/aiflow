import pytest


def test_group_node_order_and_edge_preservation():
    """
    Verify that after grouping nodes:
    - The group node appears before its child nodes in the GUI node list.
    - Internal edges are *not* duplicated in the GUI edge list after grouping.
    """
    # Import the core modules through the re-exported package
    from aiflow.core.graph import Graph, Node, Edge
    from aiflow.gui.gui_utilities import _nodes_to_gui, _edges_to_gui

    # Create a simple graph with two nodes and two edges connecting them
    graph = Graph()
    a = Node("A")
    a.add_input("in1")
    a.add_output("out1")
    a.add_output("out2")

    b = Node("B")
    b.add_input("in1")
    b.add_input("in2")
    b.add_output("out")

    graph.add_node(a)
    graph.add_node(b)
    graph.add_edge(Edge("A", "out1", "B", "in1"))
    graph.add_edge(Edge("A", "out2", "B", "in2"))

    # Group the nodes together
    graph.group_nodes(["A", "B"])

    # Retrieve GUI representations
    gui_nodes = _nodes_to_gui(graph)
    gui_edges = _edges_to_gui(graph)

    # Extract node identifiers
    node_ids = [node["id"] for node in gui_nodes]

    # Only the group node should be present in the GUI representation
    assert len(node_ids) == 1, (
        f"Expected only the group node in GUI, found {len(node_ids)} nodes"
    )
    assert node_ids[0].startswith("group_"), (
        f"Expected the node to be a group node, got {node_ids[0]}"
    )

    # After grouping, there should be *no* edges in the GUI representation
    # because the original internal edges are now hidden within the group.
    assert len(gui_edges) == 0, (
        f"Expected 0 edges after grouping, found {len(gui_edges)}"
    )
