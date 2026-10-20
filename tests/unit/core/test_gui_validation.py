import pytest


def test_validate_gui_consistency_success():
    """
    A simple graph with matching node labels and ports should pass validation.
    """
    from aiflow.core.graph import Graph, Node, Edge
    from aiflow.gui.gui_utilities import validate_gui_consistency

    # Build a minimal graph
    graph = Graph()
    node_a = Node("A")
    node_a.add_input("in1")
    node_a.add_output("out1")
    node_b = Node("B")
    node_b.add_input("in1")
    node_b.add_output("out1")
    graph.add_node(node_a)
    graph.add_node(node_b)
    graph.add_edge(Edge("A", "out1", "B", "in1"))

    # Validation should return an empty list (no errors)
    errors = validate_gui_consistency(graph)
    assert errors == [], f"Unexpected validation errors: {errors}"


def test_validate_gui_consistency_missing_node():
    """
    An edge that references a non‑existent node should be reported.
    """
    from aiflow.core.graph import Graph, Node, Edge
    from aiflow.gui.gui_utilities import validate_gui_consistency

    graph = Graph()
    node_a = Node("A")
    node_a.add_output("out")
    graph.add_node(node_a)
    # Edge points to node "B" which does not exist
    graph.add_edge(Edge("A", "out", "B", "in"))

    errors = validate_gui_consistency(graph)
    assert any("does not exist" in e for e in errors), "Missing node error not reported"


def test_validate_gui_consistency_invalid_handles():
    """
    Edges with source or target handles that are not defined on the respective nodes should be reported.
    """
    from aiflow.core.graph import Graph, Node, Edge
    from aiflow.gui.gui_utilities import validate_gui_consistency

    graph = Graph()
    node_a = Node("A")
    node_a.add_output("valid_out")
    node_b = Node("B")
    node_b.add_input("valid_in")
    graph.add_node(node_a)
    graph.add_node(node_b)
    # Edge uses a non‑existent source handle and a non‑existent target handle
    graph.add_edge(Edge("A", "invalid_out", "B", "invalid_in"))

    errors = validate_gui_consistency(graph)
    assert any("source handle" in e for e in errors), (
        "Invalid source handle not reported"
    )
    assert any("target handle" in e for e in errors), (
        "Invalid target handle not reported"
    )
