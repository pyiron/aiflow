import pytest

from src.core.graph import Graph
from src.core.node import Node, GroupNode
from src.core.gui import validate_gui_consistency


def test_serialization_nested_groups():
    # Create a simple graph with plain Node instances
    g = Graph()
    plot = Node("plot")
    plot.add_input("structure")
    bulk = Node("bulk")
    bulk.add_output("output")
    repeat_1 = Node("repeat_1")
    repeat_1.add_input("input")
    repeat_1.add_output("output")
    repeat_2 = Node("repeat_2")
    repeat_2.add_input("input")
    repeat_2.add_output("structure")

    # Add nodes to the graph
    g.add_node(plot)
    g.add_node(bulk)
    g.add_node(repeat_1)
    g.add_node(repeat_2)

    # Create edges (the actual ports are irrelevant for this test)
    from src.core.edge import Edge
    g.add_edge(Edge("repeat_2", "structure", "plot", "structure"))
    g.add_edge(Edge("bulk", "output", "repeat_1", "input"))
    g.add_edge(Edge("repeat_1", "output", "repeat_2", "input"))

    # First level grouping: group bulk and repeat_1
    group1 = g.group_nodes(["bulk", "repeat_1"])
    # Expand the group to expose internal edges
    g.expand(group1.label)

    # Verify hierarchy before serialization
    assert isinstance(group1, GroupNode)
    assert bulk.parent == group1
    assert repeat_1.parent == group1
    assert repeat_2.parent is None
    assert plot.parent is None

    # Validate original graph before serialization
    valid, errors = g.validate()
    assert valid, errors
    gui_errors = validate_gui_consistency(g)
    assert not gui_errors, gui_errors

def test_save_and_load(tmp_path):
    """Test the Graph.save and Graph.load methods."""
    # Build a simple graph (same as in the nested groups test)
    g = Graph()
    plot = Node("plot")
    plot.add_input("structure")
    bulk = Node("bulk")
    bulk.add_output("output")
    repeat_1 = Node("repeat_1")
    repeat_1.add_input("input")
    repeat_1.add_output("output")
    repeat_2 = Node("repeat_2")
    repeat_2.add_input("input")
    repeat_2.add_output("structure")

    g.add_node(plot)
    g.add_node(bulk)
    g.add_node(repeat_1)
    g.add_node(repeat_2)

    from src.core.edge import Edge
    g.add_edge(Edge("repeat_2", "structure", "plot", "structure"))
    g.add_edge(Edge("bulk", "output", "repeat_1", "input"))
    g.add_edge(Edge("repeat_1", "output", "repeat_2", "input"))

    # Group nodes to create hierarchy
    group1 = g.group_nodes(["bulk", "repeat_1"])
    g.expand(group1.label)
    group2 = g.group_nodes([group1.label, repeat_2.label])

    # Save to a temporary file
    save_path = tmp_path / "graph.json"
    g.save(str(save_path))

    # Load from the file
    loaded_g = Graph.load(str(save_path))

    # Verify that the loaded graph matches the original structure
    # Nodes
    expected_labels = {
        plot.label,
        bulk.label,
        repeat_1.label,
        repeat_2.label,
        group1.label,
        group2.label,
    }
    assert set(loaded_g.nodes.keys()) == expected_labels

    # Parent relationships
    assert loaded_g.nodes[bulk.label].parent == loaded_g.nodes[group1.label]
    assert loaded_g.nodes[repeat_1.label].parent == loaded_g.nodes[group1.label]
    assert loaded_g.nodes[group1.label].parent == loaded_g.nodes[group2.label]
    assert loaded_g.nodes[repeat_2.label].parent == loaded_g.nodes[group2.label]
    assert loaded_g.nodes[plot.label].parent is None
    assert loaded_g.nodes[group2.label].parent is None

    # Edges
    edge_tuples = {
        (e.source, e.sourceHandle, e.target, e.targetHandle) for e in loaded_g.edges
    }
    expected_edges = {
        ("repeat_2", "structure", "plot", "structure"),
        ("bulk", "output", "repeat_1", "input"),
        ("repeat_1", "output", "repeat_2", "input"),
    }
    assert edge_tuples == expected_edges

    # Validate loaded graph
    valid, errors = loaded_g.validate()
    assert valid, errors
    gui_errors = validate_gui_consistency(loaded_g)
    assert not gui_errors, gui_errors
