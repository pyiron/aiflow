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

import os
import tempfile


from aiflow.core.graph import Graph
from aiflow.core.node import as_function_node, Port, NotData
from aiflow.core.edge import Edge
from aiflow.core import group_node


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
            targetHandle="a",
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
            targetHandle="a",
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
        targetHandle="a",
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
    from aiflow.core.node import as_function_node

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
            targetHandle="a",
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
        targetHandle="a",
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
            targetHandle="a",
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


def test_decorator_group_node_outputs_survive_downstream_deletion():
    """Ports declared via @group_node must persist when the last downstream
    edge is removed — they are the group's fixed API, not transient artifacts."""

    @as_function_node("result")
    def double(x=1.0):
        return x * 2.0

    @as_function_node("out")
    def consume(val=0.0):
        return val

    @group_node("result")
    def my_group(x=1.0):
        from aiflow.core import Workflow

        inner = Workflow("g")
        inner.d = double(x=x)
        return inner.d.outputs.result

    graph = Graph()
    grp = my_group()
    sink = consume()
    graph.add_node(grp)
    graph.add_node(sink)
    grp_label = grp.label
    sink_label = sink.label
    graph.add_edge(
        Edge(
            source=grp_label,
            sourceHandle="result",
            target=sink_label,
            targetHandle="val",
        )
    )

    assert "result" in grp.outputs.ports, "port should exist while connected"

    graph.delete_node(sink_label)

    assert "result" in grp.outputs.ports, (
        "port must survive after downstream node deleted"
    )
    assert "result" in grp._output_boundaries, "_output_boundaries must survive"
    assert "result" in grp.output_aliases._aliases, "output_aliases must survive"


def test_decorator_group_node_two_outputs_survive_downstream_deletion():
    """Multi-output @group_node: both declared ports survive when the only
    downstream consumer is removed."""

    @as_function_node("result")
    def grain_growth(time_min=60.0, temperature_K=1023.0):
        return time_min**0.5 * temperature_K / 1000.0

    @as_function_node("result")
    def hall_petch(grain_size_um=10.0):
        return 100.0 + 500.0 / grain_size_um**0.5

    @as_function_node("out")
    def plot(grain_size_um=0.0, sigma_y_MPa=0.0):
        return True

    @group_node("grain_size_um", "sigma_y_MPa")
    def group_grain_strength(time_min=60.0, temperature_K=1023.0):
        from aiflow.core import Workflow

        inner = Workflow("gs")
        inner.grain = grain_growth(temperature_K=temperature_K, time_min=time_min)
        inner.strength = hall_petch(grain_size_um=inner.grain.outputs.result)
        return inner.grain.outputs.result, inner.strength.outputs.result

    graph = Graph()
    grp = group_grain_strength()
    plt = plot()
    graph.add_node(grp)
    graph.add_node(plt)
    grp_label = grp.label
    plt_label = plt.label
    graph.add_edge(
        Edge(
            source=grp_label,
            sourceHandle="grain_size_um",
            target=plt_label,
            targetHandle="grain_size_um",
        )
    )
    graph.add_edge(
        Edge(
            source=grp_label,
            sourceHandle="sigma_y_MPa",
            target=plt_label,
            targetHandle="sigma_y_MPa",
        )
    )

    graph.delete_node(plt_label)

    for port_name in ("grain_size_um", "sigma_y_MPa"):
        assert port_name in grp.outputs.ports, (
            f"{port_name} must survive in outputs.ports"
        )
        assert port_name in grp._output_boundaries, (
            f"{port_name} must survive in _output_boundaries"
        )
        assert port_name in grp.output_aliases._aliases, (
            f"{port_name} must survive in output_aliases"
        )


def test_interactively_grouped_node_outputs_survive_downstream_deletion():
    """Output ports created via Graph.group_nodes() (the GUI 'Group Selected Nodes'
    path) must also survive when the last downstream consumer is removed.
    These ports have output_aliases._aliases == {} (empty), so the fix must
    be unconditional, not just guard decorator-declared ports."""

    @as_function_node("a_out")
    def node_a(x=1.0):
        return x * 2.0

    @as_function_node("b_out")
    def node_b(y=1.0):
        return y + 1.0

    @as_function_node("result")
    def consumer(val=0.0):
        return val

    graph = Graph()
    na = node_a()
    nb = node_b()
    cons = consumer()
    graph.add_node(na)
    graph.add_node(nb)
    graph.add_node(cons)

    graph.group_nodes([na.label, nb.label])
    grp_label = [
        lbl for lbl in graph.nodes if graph.nodes[lbl].__class__.__name__ == "GroupNode"
    ][0]
    grp = graph.nodes[grp_label]

    output_ports_before = set(grp.outputs.ports.keys())
    assert output_ports_before, (
        "group should have at least one output port after grouping"
    )

    # Connect first available output port to consumer
    out_handle = next(iter(output_ports_before))
    graph.add_edge(
        Edge(
            source=grp_label,
            sourceHandle=out_handle,
            target=cons.label,
            targetHandle="val",
        )
    )

    graph.delete_node(cons.label)

    assert out_handle in grp.outputs.ports, (
        f"interactively-grouped output port '{out_handle}' must survive "
        "after downstream consumer deleted"
    )
    assert out_handle in grp._output_boundaries, (
        f"_output_boundaries entry for '{out_handle}' must survive"
    )
