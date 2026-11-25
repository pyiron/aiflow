"""
tests/unit/database/test_storage_path_fixes.py
──────────────────────────────────────────────
Unit tests for storage through the instance database.

That a result is stored where it is later restored from, through every entry
point and storage configuration, is tested in
``tests/unit/core/test_storage_path_default.py``.  This suite verifies:
1. store_node_in_database() stores no outputs for a node with store=False
2. GroupNode definitions round-trip through the database
3. A row's output_path restores the node
4. The run status of a restored node, and of a second run of the same workflow
5. deserialize_obj() reads objects with __getstate__ but no __setstate__
"""

import pathlib

from aiflow import database
from aiflow.core import Graph
from aiflow.database.instance_database.InstanceDatabase import InstanceDatabase
from fixtures.nodes import Add

# =========================================================================== #
# Mock Database Implementation for Isolated Testing
# =========================================================================== #


class MockInstanceDatabase(InstanceDatabase):
    """
    Mock database implementation for testing without PostgreSQL.

    Stores NodeData instances in memory (self._data dict) keyed by hash.
    Provides all methods from InstanceDatabase interface.
    """

    def __init__(self, storage_path=None):
        """Initialize mock database with optional storage path."""
        self._data = {}
        self.storage_path = storage_path

    def create(self, node_data) -> str:
        """Store node data in memory."""
        self._data[node_data.hash] = node_data
        return node_data.hash

    def read(self, hash):
        """Read node data from memory."""
        return self._data.get(hash)

    def update(self, hash, **kwargs) -> None:
        """Update node data in memory."""
        if hash in self._data:
            for k, v in kwargs.items():
                setattr(self._data[hash], k, v)

    def delete(self, hash) -> None:
        """Delete node data from memory."""
        if hash in self._data:
            del self._data[hash]

    def init(self) -> None:
        """Initialize database (no-op for mock)."""
        pass

    def drop(self) -> None:
        """Drop database (clear memory for mock)."""
        self._data.clear()


# =========================================================================== #
# Test #2: store_node_in_database without outputs
# =========================================================================== #


def test_store_node_in_database_without_outputs(tmp_path):
    """
    Verify store_node_in_database() stores metadata only when store=False.
    """
    # Create mock database
    db = MockInstanceDatabase(storage_path=tmp_path)

    # Create and add node to graph
    graph = Graph(db=db)
    node = Add(x=2.0, y=3.0, store=False)  # Don't store outputs
    graph.add_node(node)
    node.run()

    # Store in database without outputs
    node_hash = database.store_node_in_database(
        db,
        node,
        store_outputs=True,  # Will check node.inputs.store.value
        storage_path=tmp_path,
        verbose=False,
    )

    # Get the stored data
    db_data = db.read(node_hash)
    assert db_data is not None, "Node should be in database"

    # output_path should be None because store=False
    assert db_data.output_path is None, "output_path should be None when store=False"


# ===========================================================================
# GroupNode database round-trip tests
# ===========================================================================


def _make_add_group():
    """Return a simple GroupNode with an Add child for testing."""
    from aiflow.core import Graph
    from aiflow.core.node import GroupNode
    from fixtures.nodes import Add

    subgraph = Graph()
    inner_add = Add(x=3.0, y=4.0)
    subgraph.add_node(inner_add)
    grp = GroupNode(label="grp", subgraph=subgraph)
    return grp


def test_groupnode_definition_stored_in_db(tmp_path):
    """store_node_in_database writes a JSON definition for GroupNodes."""
    import json

    from aiflow.database.instance_database.node import store_node_in_database

    db = MockInstanceDatabase(storage_path=tmp_path)
    grp = _make_add_group()

    node_hash = store_node_in_database(db, grp)
    db_data = db.read(node_hash)

    assert db_data is not None
    assert db_data.definition is not None, "GroupNode should have a definition"
    state = json.loads(db_data.definition)
    assert "subgraph" in state
    assert "input_ports" in state


def test_groupnode_definition_not_stored_for_function_node(tmp_path):
    """FunctionNodes should have definition=None."""
    from aiflow.database.instance_database.node import store_node_in_database
    from fixtures.nodes import Add

    db = MockInstanceDatabase(storage_path=tmp_path)
    node = Add(x=1.0, y=2.0)

    node_hash = store_node_in_database(db, node)
    db_data = db.read(node_hash)

    assert db_data.definition is None, "FunctionNode should not have a definition"


def test_groupnode_restored_with_subgraph(tmp_path):
    """restore_node_from_database rebuilds the GroupNode's inner structure."""
    from aiflow.core.node import GroupNode
    from aiflow.database.instance_database.node import (
        restore_node_from_database,
        store_node_in_database,
    )

    db = MockInstanceDatabase(storage_path=tmp_path)
    grp = _make_add_group()
    node_hash = store_node_in_database(db, grp)

    restored, _ = restore_node_from_database(db, node_hash)

    assert isinstance(restored, GroupNode)
    assert list(restored.subgraph.nodes.keys()) == list(grp.subgraph.nodes.keys())


def test_groupnode_restored_inner_node_values(tmp_path):
    """Inner node input values survive the DB round-trip."""
    from aiflow.database.instance_database.node import (
        restore_node_from_database,
        store_node_in_database,
    )

    db = MockInstanceDatabase(storage_path=tmp_path)
    grp = _make_add_group()
    inner = list(grp.subgraph.nodes.values())[0]
    inner.inputs["x"].value = 7.5

    node_hash = store_node_in_database(db, grp)
    restored, _ = restore_node_from_database(db, node_hash)

    inner2 = list(restored.subgraph.nodes.values())[0]
    assert abs(inner2.inputs["x"].value - 7.5) < 1e-9


def test_shared_upstream_node_not_duplicated(tmp_path):
    """An upstream node referenced by two inputs must appear exactly once."""
    from aiflow.database.instance_database.node import (
        restore_node_from_database,
        store_node_in_database,
    )
    from fixtures.nodes import Add

    db = MockInstanceDatabase(storage_path=tmp_path)

    # Upstream node whose hash will be referenced twice
    upstream = Add(x=1.0, y=2.0)
    up_hash = store_node_in_database(db, upstream)

    # Downstream node: both inputs wired to the same upstream hash.
    # We fake the DB entry directly so we can control connected_inputs and inputs.
    downstream_hash = "deadbeef" * 8  # 64-char fake hash
    fake_inputs = {
        "x": f"{up_hash}@result",
        "y": f"{up_hash}@result",
    }
    from aiflow.database.instance_database.InstanceDatabase import InstanceDatabase

    db.create(
        InstanceDatabase.NodeData(
            hash=downstream_hash,
            qualname="Add",
            module="fixtures.nodes",
            version="not_defined",
            connected_inputs=["x", "y"],
            inputs=fake_inputs,
            outputs=["result"],
            output_path=None,
        )
    )

    _, graph = restore_node_from_database(db, downstream_hash)

    # Downstream is also named "Add", so allow for at most 2 nodes total
    # (the downstream Add + the upstream Add) but NOT 3 or more.
    assert len(graph.nodes) == 2, (
        f"Expected 2 nodes (upstream + downstream), got {len(graph.nodes)}: "
        f"{list(graph.nodes.keys())}"
    )


# =========================================================================== #
# Test: output_path round-trip — restore uses parent directory correctly
# =========================================================================== #


def test_handle_node_storage_restores_from_db_output_path(tmp_path):
    """_handle_node_storage must successfully restore a node whose output was
    stored via store_node_in_database.

    Regression test: db_result.output_path is the FULL HDF5 file path, but
    restore_node_outputs expects a DIRECTORY.  _handle_node_storage used to
    pass the full path directly, causing restore_node_outputs to append the
    hash again → nonexistent path → restore always returned False → node
    always re-executed even when the DB had a valid cached entry.
    """
    from aiflow import database
    from aiflow.database.instance_database.node import (
        store_node_in_database,
    )
    from fixtures.nodes import Add

    db = MockInstanceDatabase(storage_path=tmp_path)

    # Build a node and give it a store port + output value so outputs are stored.
    node = Add(x=3.0, y=4.0)
    node.inputs.add(
        "store", port_type=bool, default=False, value=True, has_explicit_default=True
    )
    node.outputs.ports["result"]._value = 7.0
    node.outputs.ports["result"].ready = True

    node_hash = store_node_in_database(
        db, node, store_outputs=True, storage_path=tmp_path
    )
    db_result = db.read(node_hash)
    assert db_result is not None
    assert db_result.output_path is not None, (
        "output_path should be set after store_outputs=True"
    )

    # output_path is a full file path, not a directory.

    full_path = pathlib.Path(db_result.output_path)
    assert full_path.suffix == ".hdf5", f"Expected .hdf5 suffix, got {full_path}"
    assert full_path.exists(), "HDF5 file must exist after storing"

    # Now restore: simulate the same node before execution (output cleared).
    node2 = Add(x=3.0, y=4.0)
    node2.inputs.add(
        "store", port_type=bool, default=False, value=True, has_explicit_default=True
    )

    # restore_node_outputs with the PARENT directory must find the file.
    ok = database.restore_node_outputs(node2, full_path.parent)
    assert ok, (
        "restore_node_outputs must return True when given the parent directory "
        f"of db_result.output_path. output_path={full_path}"
    )
    assert node2.outputs.ports["result"]._value == 7.0, (
        "Restored output value should be 7.0"
    )

    # Passing the full file path directly (old buggy call) must NOT silently
    # produce a wrong path — the file at 'full_path / hash.hdf5' doesn't exist.
    ok_buggy = database.restore_node_outputs(node2, full_path)
    assert not ok_buggy, (
        "restore_node_outputs with a full .hdf5 path as storage_path must "
        "return False (the computed sub-path does not exist), confirming the "
        "bug that _handle_node_storage previously triggered."
    )


# =========================================================================== #
# Test #6: Run status on a cache hit
# =========================================================================== #


def test_a_restored_node_reports_loaded_from_cache(tmp_path):
    """
    A second run that comes back from storage must be distinguishable on the
    canvas from one that actually computed — the GUI paints LoadedFromCache
    amber rather than Success green.
    """
    from aiflow.core import NodeStatus, Workflow

    storage = tmp_path / "cache_status"
    storage.mkdir(exist_ok=True)
    db = MockInstanceDatabase(storage_path=storage)

    def _build():
        wf = Workflow("cache_status", db=db)
        wf.add = Add(x=7.0, y=8.0, store=True)
        return wf

    first = _build()
    first.run()
    assert first.add.last_run_status == NodeStatus.SUCCESS

    # Same inputs → same hash → the second workflow restores instead of running.
    second = _build()
    seen = []
    second._graph.run(status_cb=lambda label, status: seen.append((label, status)))

    assert second.add.last_run_status == NodeStatus.CACHED
    assert ("add", NodeStatus.CACHED) in seen
    assert ("add", NodeStatus.SUCCESS) not in seen


# =========================================================================== #
# Test #7: deserialize_obj handles objects that have __getstate__ but not
#           __setstate__ (e.g. ASE Atoms) without raising AttributeError
# =========================================================================== #


def test_deserialize_obj_getstate_only_object():
    """
    Objects with __getstate__ but no __setstate__ must not raise AttributeError
    when deserializing old-format HDF5 entries that used the __getstate__ path.

    serialize_obj must NOT emit the __getstate__ dict format for such objects
    (fix for Bug 2).  But existing files might already contain that format,
    so deserialize_obj must handle it gracefully via __dict__.update (fix for
    Bug 1).
    """
    import types

    from aiflow.database.obj_reconstruction.util import deserialize_obj, serialize_obj

    # Build a class with __getstate__ but NO __setstate__ — like ASE Atoms.
    GetStateOnly = type(
        "GetStateOnly",
        (),
        {
            "__init__": lambda self, x=0: setattr(self, "x", x),
            "__getstate__": lambda self: {"x": self.x},
            # __setstate__ intentionally absent
        },
    )
    obj = GetStateOnly(x=42)

    # serialize_obj must fall through to the raw-object path (not __getstate__ dict)
    serialized = serialize_obj(obj)
    assert not isinstance(serialized, dict) or "__getstate__" not in serialized, (
        "serialize_obj must not use __getstate__ format for objects without __setstate__"
    )

    # Simulate an old HDF5 entry that was written before the fix using the
    # __getstate__ dict format.  deserialize_obj must return the object, not raise.
    import sys

    # Register the ephemeral class so recreate_type can import it.
    mod = types.ModuleType("_test_getstate_only_mod")
    mod.GetStateOnly = GetStateOnly
    sys.modules["_test_getstate_only_mod"] = mod
    GetStateOnly.__module__ = "_test_getstate_only_mod"
    GetStateOnly.__qualname__ = "GetStateOnly"

    old_format = {
        "__import_path__": {
            "module": "_test_getstate_only_mod",
            "qualname": "GetStateOnly",
            "version": "not_defined",
        },
        "__getstate__": {"x": 99},
    }

    result = deserialize_obj(old_format)
    assert result is not None, (
        "deserialize_obj must not return None for a recoverable __getstate__-only object"
    )
    assert result.x == 99, (
        "deserialize_obj must restore field values via __dict__.update"
    )

    # Clean up the ephemeral module.
    del sys.modules["_test_getstate_only_mod"]


# =========================================================================== #
# Test #8: Same workflow object run twice uses cache on second run
# =========================================================================== #


def test_same_workflow_object_second_run_loads_from_cache(tmp_path):
    """
    Running the same Workflow instance a second time with identical inputs must
    restore outputs from the cache rather than re-executing the node.

    This is the regression that was reported: store=True nodes appeared in the
    DB on first run but re-executed on the second run instead of being restored.
    """
    from aiflow.core import NodeStatus, Workflow

    storage = tmp_path / "same_obj_cache"
    storage.mkdir(exist_ok=True)
    db = MockInstanceDatabase(storage_path=storage)

    wf = Workflow("same_obj", db=db)
    wf.add = Add(x=5.0, y=6.0, store=True)

    wf.run()
    assert wf.add.last_run_status == NodeStatus.SUCCESS

    wf.run()
    assert wf.add.last_run_status == NodeStatus.CACHED, (
        "Second run with identical inputs must restore from cache, not re-execute"
    )
