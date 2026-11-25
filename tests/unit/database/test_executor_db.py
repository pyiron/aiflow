"""
tests/unit/database/test_executor_db.py
───────────────────────────────────────────────
Tests for executor port record/recover functionality in store_node_in_database
and restore_node_from_database.

Scenarios covered
-----------------
1. Plain executor (FunctionNode connected directly) — store writes the executor
   hash, restore wires the executor node back and dynamically adds the port when
   it is absent from the function signature.

2. GroupNode executor, connect-after-group — GroupNode is created first; then its
   output is wired to the consumer's executor port via add_edge.

3. GroupNode executor, group-after-connect — plain executor is wired first; THEN
   the plain node is grouped.  group_nodes() moves it into GroupNode.subgraph and
   rewires the edge to come from the GroupNode, so the executor column must hold
   the GroupNode hash, not the inner node's.
"""

from aiflow.core.graph import Edge, Graph
from aiflow.core.identity import get_hash
from aiflow.database.instance_database.InstanceDatabase import InstanceDatabase
from aiflow.database.instance_database.node import (
    restore_node_from_database,
    store_node_in_database,
)

# ---------------------------------------------------------------------------
# In-memory mock DB (mirrors the one in test_graph_edge_storage.py)
# ---------------------------------------------------------------------------


class MockDB(InstanceDatabase):
    def __init__(self, storage_path=None):
        self._data = {}
        self.storage_path = storage_path

    def create(self, node_data) -> str:
        self._data[node_data.hash] = node_data
        return node_data.hash

    def read(self, hash):
        return self._data.get(hash)

    def update(self, hash, **kwargs):
        if hash in self._data:
            for k, v in kwargs.items():
                setattr(self._data[hash], k, v)

    def delete(self, hash):
        self._data.pop(hash, None)

    def init(self):
        pass

    def drop(self):
        self._data.clear()


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _add_executor_port(node):
    """Dynamically add an executor input port, mirroring what the GUI does."""
    node.inputs.add(
        "executor",
        port_type=object,
        default=None,
        value=None,
        has_explicit_default=True,
    )
    return node.inputs.ports["executor"]


def _wire_executor(graph, src_node, src_handle, tgt_node):
    """Wire src_node.src_handle → tgt_node.executor via graph.add_edge.

    add_edge sets tgt_port._connected=True; the edge records src_node as the source.
    """
    graph.add_edge(
        Edge(
            source=src_node.label,
            sourceHandle=src_handle,
            target=tgt_node.label,
            targetHandle="executor",
        )
    )


# ---------------------------------------------------------------------------
# 1. Plain executor — store / restore roundtrip
# ---------------------------------------------------------------------------


def test_plain_executor_hash_stored(tmp_path):
    """executor column holds the hash of the directly-connected executor node."""
    from fixtures.nodes import Add, Mul

    db = MockDB(storage_path=tmp_path)

    g = Graph()
    exec_node = Add(x=1.0, y=2.0)
    exec_node.label = "exec_node"
    main_node = Mul(x=3.0, y=4.0)
    main_node.label = "main_node"
    g.nodes["exec_node"] = exec_node
    g.nodes["main_node"] = main_node
    exec_node._graph = g
    main_node._graph = g

    _add_executor_port(main_node)
    _wire_executor(g, exec_node, "result", main_node)

    store_node_in_database(db, main_node, store_input_nodes_recursively=True)

    main_hash = get_hash(main_node)
    row = db.read(main_hash)

    assert row is not None, "main_node should be stored"
    exec_hash = get_hash(exec_node)
    assert row.executor == exec_hash, (
        f"executor column should hold exec_node hash ({exec_hash[:8]}...), "
        f"got {row.executor!r}"
    )


def test_plain_executor_node_stored_recursively(tmp_path):
    """When store_input_nodes_recursively=True, the executor node is also in DB."""
    from fixtures.nodes import Add, Mul

    db = MockDB(storage_path=tmp_path)

    g = Graph()
    exec_node = Add(x=1.0, y=2.0)
    exec_node.label = "exec_node"
    main_node = Mul(x=3.0, y=4.0)
    main_node.label = "main_node"
    g.nodes["exec_node"] = exec_node
    g.nodes["main_node"] = main_node
    exec_node._graph = g
    main_node._graph = g

    _add_executor_port(main_node)
    _wire_executor(g, exec_node, "result", main_node)

    store_node_in_database(db, main_node, store_input_nodes_recursively=True)

    exec_hash = get_hash(exec_node)
    assert db.read(exec_hash) is not None, "exec_node should be stored recursively"


def test_plain_executor_restore_adds_port_dynamically(tmp_path):
    """Restore dynamically adds the executor port when it is absent from
    the function signature (mirroring the GUI's toggle_reserved_port)."""
    from fixtures.nodes import Add, Mul

    db = MockDB(storage_path=tmp_path)

    g = Graph()
    exec_node = Add(x=1.0, y=2.0)
    exec_node.label = "exec_node"
    main_node = Mul(x=3.0, y=4.0)
    main_node.label = "main_node"
    g.nodes["exec_node"] = exec_node
    g.nodes["main_node"] = main_node
    exec_node._graph = g
    main_node._graph = g

    _add_executor_port(main_node)
    _wire_executor(g, exec_node, "result", main_node)

    store_node_in_database(db, main_node, store_input_nodes_recursively=True)

    main_hash = get_hash(main_node)
    restored, graph = restore_node_from_database(db, main_hash)

    assert "executor" in restored.inputs.ports, (
        "executor port must be dynamically added on restore even though Mul "
        "does not declare it in its function signature"
    )


def test_plain_executor_restore_wires_edge(tmp_path):
    """Restore wires the executor node back to the consumer's executor port."""
    from fixtures.nodes import Add, Mul

    db = MockDB(storage_path=tmp_path)

    g = Graph()
    exec_node = Add(x=1.0, y=2.0)
    exec_node.label = "exec_node"
    main_node = Mul(x=3.0, y=4.0)
    main_node.label = "main_node"
    g.nodes["exec_node"] = exec_node
    g.nodes["main_node"] = main_node
    exec_node._graph = g
    main_node._graph = g

    _add_executor_port(main_node)
    _wire_executor(g, exec_node, "result", main_node)

    store_node_in_database(db, main_node, store_input_nodes_recursively=True)

    main_hash = get_hash(main_node)
    _, graph = restore_node_from_database(db, main_hash)

    executor_edges = [e for e in graph.edges if e.targetHandle == "executor"]
    assert len(executor_edges) == 1, (
        f"Expected exactly 1 executor edge after restore, got {executor_edges}"
    )
    assert executor_edges[0].sourceHandle == "result", (
        f"Executor edge source handle should be 'result', got {executor_edges[0].sourceHandle!r}"
    )


# ---------------------------------------------------------------------------
# 2. GroupNode executor, connect-after-group
#    add_edge is called with the GroupNode as source → connections[0].owner
#    IS the GroupNode → fix is a no-op; must not regress.
# ---------------------------------------------------------------------------


def test_groupnode_executor_connect_after_group_hash(tmp_path):
    """When the GroupNode is connected AFTER grouping (the normal path),
    the executor hash is the GroupNode hash and restore works correctly."""
    from fixtures.nodes import AddGroup, Mul

    db = MockDB(storage_path=tmp_path)

    g = Graph()
    exec_group = AddGroup(x=1.0, y=2.0)
    exec_group.label = "exec_group"
    main_node = Mul(x=3.0, y=4.0)
    main_node.label = "main_node"
    g.nodes["exec_group"] = exec_group
    g.nodes["main_node"] = main_node
    exec_group._graph = g
    main_node._graph = g

    _add_executor_port(main_node)
    _wire_executor(g, exec_group, "sum", main_node)

    store_node_in_database(db, main_node, store_input_nodes_recursively=True)

    main_hash = get_hash(main_node)
    row = db.read(main_hash)

    exec_group_hash = get_hash(exec_group)
    assert row.executor == exec_group_hash, (
        f"executor column should be the GroupNode hash ({exec_group_hash[:8]}...), "
        f"got {row.executor!r}"
    )


def test_groupnode_executor_connect_after_group_restore(tmp_path):
    """Restore for connect-after-group: GroupNode appears in recovered graph."""
    from fixtures.nodes import AddGroup, Mul

    db = MockDB(storage_path=tmp_path)

    g = Graph()
    exec_group = AddGroup(x=1.0, y=2.0)
    exec_group.label = "exec_group"
    main_node = Mul(x=3.0, y=4.0)
    main_node.label = "main_node"
    g.nodes["exec_group"] = exec_group
    g.nodes["main_node"] = main_node
    exec_group._graph = g
    main_node._graph = g

    _add_executor_port(main_node)
    _wire_executor(g, exec_group, "sum", main_node)

    store_node_in_database(db, main_node, store_input_nodes_recursively=True)

    main_hash = get_hash(main_node)
    _, graph = restore_node_from_database(db, main_hash)

    executor_edges = [e for e in graph.edges if e.targetHandle == "executor"]
    assert len(executor_edges) == 1, "Expected 1 executor edge in restored graph"

    src_label = executor_edges[0].source
    restored_executor = graph.nodes.get(src_label)
    assert restored_executor is not None, f"Executor node '{src_label}' not in graph"
    from aiflow.core.node import GroupNode

    assert isinstance(restored_executor, GroupNode), (
        f"Restored executor should be a GroupNode, got {type(restored_executor)}"
    )


# ---------------------------------------------------------------------------
# 3. GroupNode executor, group-after-connect
#    plain executor wired first → group_nodes() called → the edge now comes from
#    the GroupNode, whose hash the executor column must hold.
# ---------------------------------------------------------------------------


def _setup_group_after_connect(tmp_path):
    """Return (db, main_node, exec_group, exec_group_hash) for the group-after-connect
    scenario.

    Does what happens when:
      1. inner_exec is connected to main_node.executor via add_edge.
      2. inner_exec is then moved inside a GroupNode by group_nodes(), which
         rewires the edge to come from the GroupNode.
    """
    from fixtures.nodes import Add, Mul

    db = MockDB(storage_path=tmp_path)

    # main_node: the node that uses the executor
    main_node = Mul(x=3.0, y=4.0)
    main_node.label = "main_node"
    inner_exec = Add(x=1.0, y=2.0)
    inner_exec.label = "inner_exec"

    g = Graph()
    g.add_node(main_node)
    g.add_node(inner_exec)
    _add_executor_port(main_node)
    _wire_executor(g, inner_exec, "result", main_node)

    g.group_nodes(["inner_exec"], "exec_group")
    exec_group = g.nodes["exec_group"]

    return db, main_node, exec_group, get_hash(exec_group)


def test_groupnode_group_after_connect_stores_groupnode_hash(tmp_path):
    """group-after-connect: executor column stores the GroupNode hash, not the
    inner node's hash."""
    db, main_node, exec_group, exec_group_hash = _setup_group_after_connect(tmp_path)

    # Also pre-store the GroupNode so restore can look it up.
    store_node_in_database(db, exec_group, store_input_nodes_recursively=False)
    store_node_in_database(db, main_node, store_input_nodes_recursively=True)

    main_hash = get_hash(main_node)
    row = db.read(main_hash)

    assert row is not None, "main_node should be stored"
    assert row.executor == exec_group_hash, (
        f"executor column should be GroupNode hash ({exec_group_hash[:8]}...), "
        f"not inner node hash — fix did not apply"
    )


def test_groupnode_group_after_connect_not_inner_hash(tmp_path):
    """group-after-connect: executor column must NOT be the inner node's hash."""

    db, main_node, exec_group, exec_group_hash = _setup_group_after_connect(tmp_path)

    inner_node = list(exec_group.subgraph.nodes.values())[0]
    inner_hash = get_hash(inner_node)

    store_node_in_database(db, exec_group, store_input_nodes_recursively=False)
    store_node_in_database(db, main_node, store_input_nodes_recursively=True)

    main_hash = get_hash(main_node)
    row = db.read(main_hash)

    assert row.executor != inner_hash, (
        f"executor column must NOT be the inner node hash ({inner_hash[:8]}...) — "
        f"this means the GroupNode-substitution fix did not apply"
    )


def test_groupnode_group_after_connect_restore_yields_groupnode(tmp_path):
    """group-after-connect: restore produces a GroupNode in the graph, not the
    individual inner nodes."""
    from aiflow.core.node import GroupNode

    db, main_node, exec_group, exec_group_hash = _setup_group_after_connect(tmp_path)

    # Pre-store the GroupNode (in practice this is done when the GroupNode itself
    # is stored, e.g. because store=True is set on it or it is stored separately).
    store_node_in_database(db, exec_group, store_input_nodes_recursively=False)
    store_node_in_database(db, main_node, store_input_nodes_recursively=True)

    main_hash = get_hash(main_node)
    _, graph = restore_node_from_database(db, main_hash)

    executor_edges = [e for e in graph.edges if e.targetHandle == "executor"]
    assert len(executor_edges) == 1, (
        f"Expected 1 executor edge after restore, got {executor_edges}"
    )

    src_label = executor_edges[0].source
    restored_executor = graph.nodes.get(src_label)
    assert isinstance(restored_executor, GroupNode), (
        f"Restored executor should be a GroupNode, got {type(restored_executor).__name__!r}"
    )
