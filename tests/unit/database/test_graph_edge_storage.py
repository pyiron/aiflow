"""
tests/unit/database/test_graph_edge_storage.py
──────────────────────────────────────────────────────
Tests for graph-edge–based storage of pre-resolved inputs.

After Node.copy() the port collection is rebuilt from port.value (which is
NotData for connected ports), so copied ports have connected=False even though
the internal _graph still carries the original edges.  After pull() the port
values are pre-resolved but connected stays False.

The three code paths that were fixed:

1. resolve_connections (inside node_inputs_to_jsongroup) – should return a
   hash reference for an unconnected port that has a matching edge in _graph.

2. node_to_jsongroup – should include such ports in connected_inputs.

3. store_node_in_database (store_input_nodes_recursively=True) – should
   recursively store the source node discovered via _graph edges, even when
   the port is not marked as connected.
"""

import pytest

from aiflow.core import Workflow
from aiflow.core.identity import (
    get_hash,
    node_inputs_to_jsongroup,
    node_to_jsongroup,
)
from aiflow.database.instance_database.node import (
    restore_node_from_database,
    store_node_in_database,
)
from fixtures.memory_db import MemoryDB

# ---------------------------------------------------------------------------
# Re-use the in-memory mock DB from the sibling test module
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# Shared fixture helpers
# ---------------------------------------------------------------------------


def _make_workflow():
    """Return (wf, copy) where copy.inputs['x'].connected is False
    but copy._graph has the edge upstream.result → downstream.x."""
    from fixtures.nodes import Add, Mul

    wf = Workflow("test_wf")
    wf.upstream = Add(x=1.0, y=2.0)
    wf.downstream = Mul(x=wf.upstream, y=3.0)

    # copy() copies _graph but re-creates ports from port.value (NotData),
    # so connected=False on the copy while edges are preserved.
    copy = wf.downstream.copy()
    return wf, copy


# ---------------------------------------------------------------------------
# 1. resolve_connections via graph edges
# ---------------------------------------------------------------------------


def test_resolve_connections_returns_hash_ref_for_unconnected_port_with_graph_edge():
    """resolve_connections must return a hash-reference string for an unconnected
    port whose source can be found via node._graph.edges."""
    wf, copy = _make_workflow()

    assert not copy.inputs["x"].connected, "sanity: copy port should be unconnected"

    inputs_jg = node_inputs_to_jsongroup(copy)
    x_val = inputs_jg.data.get("x")

    upstream_hash = get_hash(wf.upstream)
    expected = f"{upstream_hash}@result"
    assert x_val == expected, (
        f"Expected hash reference '{upstream_hash[:8]}...@result', got {x_val!r}"
    )


def test_resolve_connections_unchanged_for_plain_unconnected_port():
    """Ports with no matching graph edge still return their plain value."""
    from fixtures.nodes import Add

    node = Add(x=5.0, y=7.0)
    # No graph means no edges to trace.
    assert node._graph is None
    inputs_jg = node_inputs_to_jsongroup(node)

    assert inputs_jg.data["x"] == 5.0
    assert inputs_jg.data["y"] == 7.0


def test_resolve_connections_do_not_serialize_fallback_without_graph():
    """_do_not_serialize values produce an <unserializable:…> marker when
    there is no graph edge to trace."""
    from fixtures.nodes import Add

    class _FakeEngine:
        _do_not_serialize = True
        __module__ = "fake_module"
        __qualname__ = "FakeEngine"

    node = Add(x=1.0, y=2.0)
    node.inputs["x"]._value = _FakeEngine()
    node.inputs["x"].ready = True
    node._graph = None

    inputs_jg = node_inputs_to_jsongroup(node)
    x_val = inputs_jg.data.get("x", "")
    assert isinstance(x_val, str) and x_val.startswith("<unserializable:"), (
        f"Expected unserializable marker for _do_not_serialize value, got {x_val!r}"
    )


# ---------------------------------------------------------------------------
# 2. node_to_jsongroup – connected_inputs augmentation
# ---------------------------------------------------------------------------


def test_node_to_jsongroup_adds_graph_edge_port_to_connected_inputs():
    """Graph-edge–traced ports must appear in connected_inputs even when
    port.connected is False on the copy."""
    _, copy = _make_workflow()

    assert not copy.inputs["x"].connected

    jg = node_to_jsongroup(copy)
    connected_inputs = jg.data["node"]["connected_inputs"]

    assert "x" in connected_inputs, (
        f"'x' should be in connected_inputs after graph-edge tracing, "
        f"got: {connected_inputs}"
    )


def test_node_to_jsongroup_plain_port_not_in_connected_inputs():
    """A plain unconnected port with no graph edge must NOT be in connected_inputs."""
    from fixtures.nodes import Add

    node = Add(x=5.0, y=7.0)
    jg = node_to_jsongroup(node)
    assert "x" not in jg.data["node"]["connected_inputs"]
    assert "y" not in jg.data["node"]["connected_inputs"]


def test_node_to_jsongroup_connected_inputs_includes_both_sources():
    """When both inputs of a node come from different graph-edge sources,
    both should appear in connected_inputs."""
    from aiflow.core import Workflow
    from fixtures.nodes import Add, Mul

    wf = Workflow("t2")
    wf.a = Add(x=1.0, y=2.0)
    wf.b = Add(x=3.0, y=4.0)
    wf.m = Mul(x=wf.a, y=wf.b)

    copy = wf.m.copy()
    assert not copy.inputs["x"].connected
    assert not copy.inputs["y"].connected

    jg = node_to_jsongroup(copy)
    ci = jg.data["node"]["connected_inputs"]
    assert "x" in ci, f"'x' should be in connected_inputs, got {ci}"
    assert "y" in ci, f"'y' should be in connected_inputs, got {ci}"


# ---------------------------------------------------------------------------
# 3. store_node_in_database – recursive storage via graph edges
# ---------------------------------------------------------------------------


def test_store_node_recursively_stores_graph_edge_source(tmp_path):
    """When store_input_nodes_recursively=True, source nodes discovered via
    graph edges are stored even if the consuming port has connected=False."""
    db = MemoryDB(storage_path=tmp_path)
    wf, copy = _make_workflow()

    store_node_in_database(db, copy, store_input_nodes_recursively=True)

    upstream_hash = get_hash(wf.upstream)
    assert db.read(upstream_hash) is not None, (
        "Upstream node should be stored recursively via graph-edge tracing"
    )


def test_store_node_without_recursion_does_not_store_source(tmp_path):
    """Without store_input_nodes_recursively the source node is not stored."""
    db = MemoryDB(storage_path=tmp_path)
    wf, copy = _make_workflow()

    store_node_in_database(db, copy, store_input_nodes_recursively=False)

    upstream_hash = get_hash(wf.upstream)
    assert db.read(upstream_hash) is None, (
        "Upstream node should NOT be stored when recursion is disabled"
    )


def test_store_node_multiple_graph_edge_sources_stored(tmp_path):
    """All source nodes referenced via graph edges are stored recursively."""
    from aiflow.core import Workflow
    from fixtures.nodes import Add, Mul

    db = MemoryDB(storage_path=tmp_path)

    wf = Workflow("multi")
    wf.a = Add(x=1.0, y=2.0)
    wf.b = Add(x=3.0, y=4.0)
    wf.m = Mul(x=wf.a, y=wf.b)

    copy = wf.m.copy()
    store_node_in_database(db, copy, store_input_nodes_recursively=True)

    assert db.read(get_hash(wf.a)) is not None, "Node 'a' should be stored"
    assert db.read(get_hash(wf.b)) is not None, "Node 'b' should be stored"


# ---------------------------------------------------------------------------
# 4. Full store → restore round-trip
# ---------------------------------------------------------------------------


def test_round_trip_restores_graph_edge_connection(tmp_path):
    """Full store/restore cycle: the edge inferred from graph-edge tracing
    is preserved in the restored graph."""
    db = MemoryDB(storage_path=tmp_path)
    wf, copy = _make_workflow()

    store_node_in_database(db, copy, store_input_nodes_recursively=True)

    copy_hash = get_hash(copy)
    restored_node, graph = restore_node_from_database(db, copy_hash)

    # Both downstream (copy) and upstream must be in the graph.
    assert len(graph.nodes) == 2, (
        f"Expected 2 nodes, got {len(graph.nodes)}: {list(graph.nodes)}"
    )

    # The edge connecting upstream to downstream must be present.
    assert len(graph.edges) == 1, (
        f"Expected 1 edge, got {len(graph.edges)}: {graph.edges}"
    )
    edge = graph.edges[0]
    assert edge.targetHandle == "x", (
        f"Edge target handle should be 'x', got {edge.targetHandle!r}"
    )
    assert edge.sourceHandle == "result", (
        f"Edge source handle should be 'result', got {edge.sourceHandle!r}"
    )


def test_round_trip_two_sources_both_restored(tmp_path):
    """Both source nodes referenced via graph edges appear after restoration."""
    from aiflow.core import Workflow
    from fixtures.nodes import Add, Mul

    db = MemoryDB(storage_path=tmp_path)

    wf = Workflow("multi2")
    wf.a = Add(x=1.0, y=2.0)
    wf.b = Add(x=3.0, y=4.0)
    wf.m = Mul(x=wf.a, y=wf.b)

    copy = wf.m.copy()
    store_node_in_database(db, copy, store_input_nodes_recursively=True)

    copy_hash = get_hash(copy)
    _, graph = restore_node_from_database(db, copy_hash)

    assert len(graph.nodes) == 3, (
        f"Expected 3 nodes (a + b + m), got {len(graph.nodes)}: {list(graph.nodes)}"
    )
    assert len(graph.edges) == 2, f"Expected 2 edges, got {len(graph.edges)}"
    handles = {e.targetHandle for e in graph.edges}
    assert handles == {"x", "y"}, f"Expected edges for 'x' and 'y', got {handles}"


def test_round_trip_hash_reference_in_inputs_column(tmp_path):
    """The stored DB entry's inputs column contains a hash reference
    (not a serialised value) for the graph-edge–traced port."""
    db = MemoryDB(storage_path=tmp_path)
    wf, copy = _make_workflow()

    copy_hash = store_node_in_database(db, copy, store_input_nodes_recursively=True)
    db_data = db.read(copy_hash)

    x_stored = db_data.inputs.get("x", "")
    upstream_hash = get_hash(wf.upstream)
    assert x_stored == f"{upstream_hash}@result", (
        f"inputs['x'] should be a hash reference, got {x_stored!r}"
    )
    # Must also appear in connected_inputs so the restore loop adds the edge.
    assert "x" in db_data.connected_inputs, (
        f"'x' must be in connected_inputs, got {db_data.connected_inputs}"
    )


def _int_in_float_port():
    """What a run leaves in a ``float`` port fed an ``int`` by the node
    upstream.  The ``value`` setter would coerce it, and ``Port.restore`` is
    what is under test, so the value is put in place directly."""
    from fixtures.nodes import Add

    node = Add(y=0.5)
    node.inputs["x"]._value = 300
    return node


def _restorable_nodes():
    from fixtures.nodes import Add, AddGroup

    return {
        "defaults": Add,
        "explicit-values": lambda: Add(x=1.5, y=2.5),
        "value-equal-to-default": lambda: Add(x=0.0),
        "int-in-float-port": _int_in_float_port,
        "group-node": lambda: AddGroup(x=2.0),
    }


@pytest.mark.parametrize("kind", list(_restorable_nodes()))
def test_a_restored_node_hashes_as_the_stored_one_and_keeps_its_run(tmp_path, kind):
    """A node rebuilt from its row is the node that was stored: same hash, and
    the same run metadata, so storing it again (a collected queue job, a sweep
    cell) does not rewrite its row as a different run."""
    db = MemoryDB(storage_path=tmp_path)
    node = _restorable_nodes()[kind]()
    node.run()
    node.run_info.parent_hash = "p" * 64

    node_hash = store_node_in_database(db, node)
    restored, _ = restore_node_from_database(db, node_hash)

    assert get_hash(restored) == node_hash
    assert restored.run_info == node.run_info
    assert restored.run_info.start_time is not None


@pytest.mark.parametrize("edited", [True, False], ids=["edited", "unchanged"])
def test_running_a_restored_node_again_starts_a_new_run_record(tmp_path, edited):
    """What the row said describes the stored run.  Run again, edited in the
    GUI or not, it is a new run: the parent the stored one had (a sweep's
    Cells view) is not carried over; only a sweep links its own cells.  An
    unchanged node has the stored node's hash, and a row is written once, so
    the stored row, and its link, stay as they were."""
    from fixtures.nodes import Add

    db = MemoryDB(storage_path=tmp_path)
    node = Add(x=1.0)
    node.run()
    node.run_info.parent_hash = "p" * 64
    restored, _ = restore_node_from_database(db, store_node_in_database(db, node))

    if edited:
        restored.inputs["x"].value = 2.0
    restored.run()

    assert restored.run_info.parent_hash is None
    assert restored.run_info.start_time > node.run_info.start_time
    rerun = db.read(store_node_in_database(db, restored))
    assert rerun.master_hash == (None if edited else "p" * 64)


def test_a_port_an_older_row_left_out_comes_back_at_its_default(tmp_path):
    """Every port is stored today, but older rows left out the ones at their
    default.  Such a port comes back at its default and not explicit, so it
    stays out of the restored hash as it was out of the stored one, rather
    than holding the ``NotData`` a fresh node starts with."""
    from fixtures.nodes import Need

    db = MemoryDB(storage_path=tmp_path)
    node_hash = store_node_in_database(db, Need())
    db.update(node_hash, inputs={})

    restored, _ = restore_node_from_database(db, node_hash)

    port = restored.inputs["x"]
    assert port.value == port.default
    assert not port.has_explicit_default


# ---------------------------------------------------------------------------
# 5. _recreate_node_from_source — lazy annotation support
# ---------------------------------------------------------------------------


def test_recreate_node_from_source_with_unannotated_types():
    """_recreate_node_from_source must succeed even when type annotations
    reference names not in the exec namespace (e.g. pd.DataFrame, np.ndarray).

    The fix: the source is compiled with 'from __future__ import annotations'
    prepended so that all annotations are lazy strings and never evaluated at
    function-definition time.
    """
    from aiflow.database.instance_database.node import _recreate_node_from_source

    source = (
        "@as_function_node('result')\n"
        "def MyNode(x: SomeUnknownType, y: another.nested.Type = None) -> AnotherUnknown:\n"
        "    return x\n"
    )
    node, err = _recreate_node_from_source(source, "MyNode")
    assert node is not None, (
        f"_recreate_node_from_source returned None (error: {err}) — annotation "
        "evaluation likely raised NameError despite the __future__ fix"
    )
    assert err is None, f"Expected no error, got: {err}"
    assert "x" in node.inputs.ports, "Reconstructed node must have 'x' input port"
    assert "result" in node.outputs.ports, (
        "Reconstructed node must have 'result' output port"
    )


def test_recreate_node_from_source_with_pandas_annotation():
    """Simulates the RelaxStructuresDataFrame scenario: a node with a
    'df: pd.DataFrame' annotation that previously caused silent failure."""
    from aiflow.database.instance_database.node import _recreate_node_from_source

    source = (
        "@as_function_node('df')\n"
        "def RelaxStructuresDataFrame(df: pd.DataFrame, store: bool = True) -> pd.DataFrame:\n"
        "    return df\n"
    )
    node, err = _recreate_node_from_source(source, "RelaxStructuresDataFrame")
    assert node is not None, (
        f"Failed to recreate node with pd.DataFrame annotation (error: {err}) — "
        "ensure 'from __future__ import annotations' is prepended before exec"
    )
    assert err is None
    assert "df" in node.inputs.ports
    assert "df" in node.outputs.ports


def test_recreate_node_from_source_bad_source_returns_error_reason():
    """When exec fails, _recreate_node_from_source must return (None, reason)
    with a non-empty reason string — not silently (None, None)."""
    from aiflow.database.instance_database.node import _recreate_node_from_source

    source = "this is not valid python !!!"
    node, err = _recreate_node_from_source(source, "DoesNotMatter")
    assert node is None
    assert err is not None and len(err) > 0, (
        "Expected a non-empty error reason for invalid source, got None"
    )


def test_recreate_node_from_source_missing_qualname_returns_error_reason():
    """When exec succeeds but the expected name is not defined, the error
    reason must explain what names ARE available."""
    from aiflow.database.instance_database.node import _recreate_node_from_source

    source = "@as_function_node('result')\ndef ActualName(x: int = 0):\n    return x\n"
    node, err = _recreate_node_from_source(source, "WrongName")
    assert node is None
    assert err is not None
    assert "WrongName" in err, f"Error should mention the missing name, got: {err}"
    assert "ActualName" in err, f"Error should list available names, got: {err}"


# ---------------------------------------------------------------------------
# 6. Hash consistency — exec()'d vs notebook-defined classes
# ---------------------------------------------------------------------------


def test_exec_group_node_module_normalized_to_main():
    """GroupNode subclasses created via exec() have __class__.__module__=None.
    The stored module must be '__main__', not None, so hashes are identical
    regardless of whether the workflow was constructed in a notebook or loaded
    from a .py file."""
    from aiflow.core.graph import Graph
    from aiflow.core.node import GroupNode

    # Simulate an exec()'d GroupNode class by patching __module__ to None.
    class FakeExecGroupNode(GroupNode):
        pass

    FakeExecGroupNode.__module__ = None  # mimic exec()'d behaviour

    subgraph = Graph()
    node = FakeExecGroupNode.__new__(FakeExecGroupNode)
    GroupNode.__init__(node, label="fake", subgraph=subgraph)

    assert node._module_path.startswith("__main__."), (
        f"_module_path should start with '__main__.' for exec()'d GroupNode, "
        f"got {node._module_path!r}"
    )


def test_node_to_jsongroup_normalizes_none_module():
    """node_to_jsongroup must store module='__main__' (not None) for a node
    whose class was defined in an exec()'d namespace."""
    from aiflow.core.identity import node_to_jsongroup
    from fixtures.nodes import Add

    # Monkey-patch a plain node so its _module_path has 'None' as the module
    # component — the situation that arises for exec()'d GroupNodes.
    node = Add(x=1.0, y=2.0)
    node._module_path = "None.Add"  # simulate pre-fix behaviour

    jg = node_to_jsongroup(node)
    stored_module = jg.data["node"]["module"]
    assert stored_module == "__main__", (
        f"Expected module='__main__' after normalization, got {stored_module!r}"
    )


def test_hash_identical_for_none_and_main_module():
    """A node with _module_path='None.X' and one with _module_path='__main__.X'
    must produce the same hash after normalization in node_to_jsongroup."""
    from aiflow.core.identity import get_hash, node_to_jsongroup
    from fixtures.nodes import Add

    node_main = Add(x=1.0, y=2.0)
    node_main._module_path = "__main__.Add"

    node_none = Add(x=1.0, y=2.0)
    node_none._module_path = "None.Add"

    hash_main = get_hash(node_to_jsongroup(node_main))
    hash_none = get_hash(node_to_jsongroup(node_none))

    assert hash_main == hash_none, (
        f"Hashes differ: __main__.Add → {hash_main[:16]}..., "
        f"None.Add → {hash_none[:16]}..."
    )


# ---------------------------------------------------------------------------
# 7. GroupNode boundary forwarding — _source_hash propagation
# ---------------------------------------------------------------------------


def _make_group_workflow():
    """Return (wf,) with a GroupNode wrapping an Add; outer src connected to inner adder.x."""
    from aiflow.core import Workflow, group_node
    from fixtures.nodes import Add

    @group_node("result")
    def double_sum(x, y):
        from aiflow.core import Workflow

        inner = Workflow("double_sum")
        inner.adder = Add(x=x, y=y)
        return inner.adder

    wf = Workflow("gn_test")
    wf.src = Add(x=3.0, y=4.0)
    wf.gn = double_sum(x=wf.src, y=1.0)
    wf.run()
    return wf


def test_source_hash_propagated_through_group_boundary():
    """_sync_exposed_inputs must set child_port._source_hash when the group
    input port is connected to an outer node.  resolve_connections then uses
    that hash instead of falling back to <unserializable:…>."""
    wf = _make_group_workflow()

    inner_adder = wf.gn.subgraph.nodes.get("adder")
    assert inner_adder is not None, "Internal 'adder' node not found in subgraph"

    x_port = inner_adder.inputs.ports.get("x")
    assert x_port is not None, "Internal adder has no 'x' input port"

    src_hash = getattr(x_port, "_source_hash", None)
    outer_hash = get_hash(wf.src)
    assert src_hash is not None, (
        "_source_hash not set on inner port — GroupNode boundary forwarding did not propagate it"
    )
    assert src_hash == f"{outer_hash}@result", (
        f"Expected _source_hash='{outer_hash[:8]}...@result', got {src_hash!r}"
    )


def test_source_node_propagated_through_group_boundary():
    """_sync_exposed_inputs must also set child_port._source_node so that
    store_node_in_database can recursively store the outer source node."""
    wf = _make_group_workflow()

    inner_adder = wf.gn.subgraph.nodes.get("adder")
    x_port = inner_adder.inputs.ports.get("x")

    src_node = getattr(x_port, "_source_node", None)
    assert src_node is wf.src, f"_source_node should be wf.src, got {src_node!r}"


def test_group_boundary_source_stored_recursively(tmp_path):
    """When store_input_nodes_recursively=True for an inner GroupNode node,
    the outer source node referenced via _source_node must be stored too."""
    wf = _make_group_workflow()

    db = MemoryDB(storage_path=tmp_path)
    inner_adder = wf.gn.subgraph.nodes.get("adder")

    store_node_in_database(db, inner_adder, store_input_nodes_recursively=True)

    outer_hash = get_hash(wf.src)
    assert db.read(outer_hash) is not None, (
        "Outer source node (wf.src) should be stored recursively via _source_node"
    )


def test_resolve_connections_uses_source_hash_over_unserializable():
    """When a port's _source_hash is set, resolve_connections returns it instead
    of falling back to <unserializable:…>, even for _do_not_serialize values."""
    from aiflow.core.identity import node_inputs_to_jsongroup
    from fixtures.nodes import Add

    class _FakeEngine:
        _do_not_serialize = True
        __module__ = "fake_module"
        __qualname__ = "FakeEngine"

    node = Add(x=1.0, y=2.0)
    port = node.inputs.ports["x"]
    port._value = _FakeEngine()
    port.ready = True
    port._source_hash = "deadbeef1234@out"

    inputs_jg = node_inputs_to_jsongroup(node)
    assert inputs_jg.data.get("x") == "deadbeef1234@out", (
        f"Expected _source_hash to be returned for the port, got {inputs_jg.data.get('x')!r}"
    )
