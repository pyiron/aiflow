"""
Unit tests for the port synchronization logic added to ``Graph.add_edge``,
``Graph.delete_edge`` and ``Graph.__setstate__``.

These tests verify that:
1. Adding an edge updates the target input port to reference the source
   output ``Port`` object and marks the port as ready.
2. Deleting an edge resets the target input port to its default value and
   clears the ready flag.
3. Loading a graph from disk restores the same synchronization.
"""

import json
import os
import tempfile

import pytest

from core.graph import Graph
from core.node import as_function_node, Port, NotData
from core.edge import Edge


# Helper functions -----------------------------------------------------------

def make_simple_nodes():
    """
    Create two simple function nodes:
    - ``src``: produces a constant integer output ``value``.
    - ``tgt``: adds two inputs ``a`` and ``b`` and produces an output ``sum``.
    Returns the pair (src_node, tgt_node).
    """
    @as_function_node(output_label=["value"])
    def source():
        """Return a constant integer."""
        return 5

    @as_function_node(output_label=["sum"])
    def target(a, b):
        """Add two numbers."""
        return a + b

    src_node = source()
    tgt_node = target()
    return src_node, tgt_node


# Tests ---------------------------------------------------------------------

def test_add_edge_synchronises_target_port():
    graph = Graph()
    src_node, tgt_node = make_simple_nodes()

    graph.add_node(src_node)
    graph.add_node(tgt_node)

    # Initially the target input ports are unready and hold the ``NotData`` sentinel.
    assert not tgt_node.inputs["a"].ready
    assert tgt_node.inputs["a"].value is NotData

    # Add an edge from src_node's output ``value`` to tgt_node's input ``a``.
    graph.add_edge(
        Edge(
            source=src_node.label,
            sourceHandle="value",
            target=tgt_node.label,
            targetHandle="a"
        )
    )

    # After adding the edge the target port should reference the source port.
    target_port = tgt_node.inputs["a"]
    source_port = src_node.outputs["value"]
    assert target_port.ready
    assert isinstance(target_port.value, Port)
    assert target_port.value is source_port  # direct reference

def test_delete_edge_resets_target_port():
    graph = Graph()
    src_node, tgt_node = make_simple_nodes()

    graph.add_node(src_node)
    graph.add_node(tgt_node)

    # Create the edge.
    graph.add_edge(
        Edge(
            source=src_node.label,
            sourceHandle="value",
            target=tgt_node.label,
            targetHandle="a"
        )
    )

    # Verify synchronization before deletion.
    assert tgt_node.inputs["a"].ready
    assert isinstance(tgt_node.inputs["a"].value, Port)

    # Delete the edge.
    graph.delete_edge(
        source=src_node.label,
        sourceHandle="value",
        target=tgt_node.label,
        targetHandle="a"
    )

    # After deletion the target port should be reset to its default value
    # and the ready flag cleared. For nodes without explicit defaults, this is None.
    target_port = tgt_node.inputs["a"]
    assert not target_port.ready
    assert target_port.value is None  # Default value for this port

def test_delete_edge_resets_to_explicit_default():
    """Test that deleting an edge resets the port to its explicit default value.
    
    When a port has an explicit default value (like `a=10`), resetting it should:
    1. Set the value to the default (10)
    2. Set ready=True (because the default is a valid, non-None value)
    3. Set connected=False (because it's no longer connected to an edge)
    """
    from core.node import as_function_node
    
    # Create a node with an input that has an explicit default value
    @as_function_node(output_label=["sum"])
    def add_with_default(a=10, b=20):
        """Add two numbers with defaults."""
        return a + b

    tgt_node = add_with_default()
    graph = Graph()
    graph.add_node(tgt_node)
    
    # Verify initial state - should have default values
    assert tgt_node.inputs["a"].value == 10
    assert tgt_node.inputs["b"].value == 20
    assert tgt_node.inputs["a"].ready  # Ready because it has a default
    assert tgt_node.inputs["b"].ready  # Ready because it has a default
    
    # Create a source node and connect it to the target
    @as_function_node(output_label=["value"])
    def source():
        return 5
    
    src_node = source()
    graph.add_node(src_node)
    graph.add_edge(
        Edge(
            source=src_node.label,
            sourceHandle="value",
            target=tgt_node.label,
            targetHandle="a"
        )
    )
    
    # After adding the edge, the target port should reference the source port
    assert tgt_node.inputs["a"].ready
    assert isinstance(tgt_node.inputs["a"].value, Port)
    assert tgt_node.inputs["a"].connected  # Should be connected
    
    # Delete the edge
    graph.delete_edge(
        source=src_node.label,
        sourceHandle="value",
        target=tgt_node.label,
        targetHandle="a"
    )
    
    # After deletion, the port should be reset to its explicit default value
    # The port should be ready because it has a valid, non-None default value
    assert tgt_node.inputs["a"].ready  # Ready because default=10 is valid and not None
    assert tgt_node.inputs["a"].value == 10  # Reset to default
    assert not tgt_node.inputs["a"].connected  # No longer connected
    # Port b should remain unchanged
    assert tgt_node.inputs["b"].value == 20
    assert tgt_node.inputs["b"].ready

def test_deserialization_restores_port_links():
    graph = Graph()
    src_node, tgt_node = make_simple_nodes()

    graph.add_node(src_node)
    graph.add_node(tgt_node)

    # Add an edge connecting the nodes.
    graph.add_edge(
        Edge(
            source=src_node.label,
            sourceHandle="value",
            target=tgt_node.label,
            targetHandle="a"
        )
    )

    # Save the graph to a temporary file.
    with tempfile.TemporaryDirectory() as td:
        file_path = os.path.join(td, "graph.json")
        graph.save(file_path)

        # Load a fresh graph instance from disk.
        loaded_graph = Graph.load(file_path)

        # Retrieve the corresponding nodes from the loaded graph.
        loaded_src = loaded_graph.nodes[src_node.label]
        loaded_tgt = loaded_graph.nodes[tgt_node.label]

        # The target input port should again reference the source output port.
        target_port = loaded_tgt.inputs["a"]
        source_port = loaded_src.outputs["value"]
        assert target_port.ready
        assert isinstance(target_port.value, Port)
        assert target_port.value is source_port