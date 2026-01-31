import pytest

from project_directory.core.graph import Graph
from project_directory.core.node import Node, GroupNode
from project_directory.core.gui import validate_gui_consistency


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
    from project_directory.core.edge import Edge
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

    # Add a second‑level grouping to test hidden edges handling
    group2 = g.group_nodes([group1.label, repeat_2.label])
    # Validate after creating the nested group
    valid2, errors2 = g.validate()
    assert valid2, errors2
    gui_errors2 = validate_gui_consistency(g)
    assert not gui_errors2, gui_errors2

    # Serialize and deserialize
    state = g.__getstate__()
    new_g = Graph()
    new_g.__setstate__(state)

    # After deserialization, all nodes should be accessible via the NodesDict
    # Compute expected labels dynamically based on the generated group names
    expected_labels = {
        plot.label,
        bulk.label,
        repeat_1.label,
        repeat_2.label,
        group1.label,
        group2.label,
    }
    assert set(new_g.nodes.keys()) == expected_labels

    # Verify parent relationships are restored correctly
    assert new_g.nodes[bulk.label].parent == new_g.nodes[group1.label]
    assert new_g.nodes[repeat_1.label].parent == new_g.nodes[group1.label]
    assert new_g.nodes[group1.label].parent == new_g.nodes[group2.label]
    assert new_g.nodes[repeat_2.label].parent == new_g.nodes[group2.label]
    assert new_g.nodes[plot.label].parent is None
    assert new_g.nodes[group2.label].parent is None

    # Verify edges are restored (they are retained after deserialization)
    edge_tuples = {(e.source, e.sourceHandle, e.target, e.targetHandle) for e in new_g.edges}
    expected_edges = {
        ("repeat_2", "structure", "plot", "structure"),
        ("bulk", "output", "repeat_1", "input"),
        ("repeat_1", "output", "repeat_2", "input")
    }
    assert edge_tuples == expected_edges

    # Validate graph structure and GUI consistency after deserialization
    valid, errors = new_g.validate()
    assert valid, errors
    gui_errors = validate_gui_consistency(new_g)
    assert not gui_errors, gui_errors
