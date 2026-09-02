"""
tests/pyiron_database/test_storage_path_fixes.py
──────────────────────────────────────────────
Unit tests for storage path functionality.

This test suite verifies:
1. restore_node_outputs() correctly returns False when file is missing
2. restore_node_outputs() correctly returns True when file exists
3. store_node_in_database() properly handles storage_path parameter
4. Multiple database instances can use separate storage directories
"""

import pathlib
import pytest

import pyiron_database
from pyiron_database.instance_database.InstanceDatabase import InstanceDatabase
from fixtures.nodes import Add, Mul
from core import Graph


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
# Test #1: restore_node_outputs Behavior
# =========================================================================== #


def test_restore_node_outputs_returns_false_for_missing_file(tmp_path):
    """
    Verify restore_node_outputs() returns False when file doesn't exist.
    """
    # Create a node
    node = Add(x=3.0, y=4.0)
    
    # Point to an empty storage directory
    empty_storage = tmp_path / "empty_storage"
    empty_storage.mkdir(exist_ok=True)
    
    # Try to restore from empty storage
    result = pyiron_database.restore_node_outputs(
        node, 
        storage_path=empty_storage,
        verbose=False
    )
    
    # Should return False
    assert result is False, "restore_node_outputs should return False when file is missing"
    
    # Verify no file exists
    node_hash = pyiron_database.get_hash(node)
    expected_file = empty_storage / f"{node_hash}.hdf5"
    assert not expected_file.exists(), "File should not exist in empty storage"


def test_restore_node_outputs_returns_true_when_file_exists(tmp_path):
    """
    Verify restore_node_outputs() returns True and restores data when file exists.
    """
    # Create and execute a node
    storage_path = tmp_path / "storage"
    storage_path.mkdir(exist_ok=True)
    
    node = Add(x=5.0, y=7.0)
    node.run()
    
    # Store outputs
    stored_path = pyiron_database.store_node_outputs(
        node,
        storage_path=storage_path,
        verbose=False
    )
    
    # Verify file was created
    assert pathlib.Path(stored_path).exists(), "Storage should have created a file"
    
    # Create a new node with same hash (same inputs)
    # Use the exact same inputs to ensure hash matches
    new_node = Add(x=5.0, y=7.0)  # Same inputs = same hash
    
    # Restore from storage
    result = pyiron_database.restore_node_outputs(
        new_node,
        storage_path=storage_path,
        verbose=False
    )
    
    # Should return True
    assert result is True, "restore_node_outputs should return True when file exists"
    
    # Verify the output was restored (should be 12.0 from 5+7)
    assert new_node.outputs.result.value == 12.0, "Restored value should match stored value"


# =========================================================================== #
# Test #2: store_node_in_database with storage_path
# =========================================================================== #


def test_store_node_in_database_with_custom_storage_path(tmp_path):
    """
    Verify store_node_in_database() stores outputs in custom storage_path.
    """
    # Create mock database
    custom_storage = tmp_path / "custom_storage"
    custom_storage.mkdir(exist_ok=True)
    db = MockInstanceDatabase(storage_path=custom_storage)
    
    # Create and add node to graph
    graph = Graph(db=db)
    node = Add(x=3.0, y=4.0, store=True)
    graph.add_node(node)
    node.run()
    
    # Store in database with custom storage_path
    node_hash = pyiron_database.store_node_in_database(
        db,
        node,
        store_outputs=True,
        storage_path=custom_storage,
        verbose=False
    )
    
    # Get the stored data
    db_data = db.read(node_hash)
    assert db_data is not None, "Node should be in database"
    
    # Verify output_path points to custom storage
    assert db_data.output_path is not None, "output_path should be set"
    assert custom_storage in pathlib.Path(db_data.output_path).parents, \
        f"output_path should be in custom_storage"
    
    # Verify the file exists
    assert pathlib.Path(db_data.output_path).exists(), \
        f"HDF5 file should exist at {db_data.output_path}"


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
    node_hash = pyiron_database.store_node_in_database(
        db,
        node,
        store_outputs=True,  # Will check node.inputs.store.value
        storage_path=tmp_path,
        verbose=False
    )
    
    # Get the stored data
    db_data = db.read(node_hash)
    assert db_data is not None, "Node should be in database"
    
    # output_path should be None because store=False
    assert db_data.output_path is None, "output_path should be None when store=False"


# =========================================================================== #
# Test #3: Separate Storage Directories Don't Interfere
# =========================================================================== #


def test_separate_storage_directories_dont_interfere(tmp_path):
    """
    Verify multiple databases with different storage paths don't interfere.
    
    This tests the core use case: test database vs production database
    are completely isolated.
    """
    # Create two separate storage directories
    test_storage = tmp_path / "test_storage"
    prod_storage = tmp_path / "prod_storage"
    test_storage.mkdir(exist_ok=True)
    prod_storage.mkdir(exist_ok=True)
    
    # Create two separate databases
    test_db = MockInstanceDatabase(storage_path=test_storage)
    prod_db = MockInstanceDatabase(storage_path=prod_storage)
    
    # Create same node with same inputs
    test_graph = Graph(db=test_db)
    test_node = Add(x=5.0, y=3.0, store=True)
    test_graph.add_node(test_node)
    test_node.run()
    
    prod_graph = Graph(db=prod_db)
    prod_node = Add(x=5.0, y=3.0, store=True)
    prod_graph.add_node(prod_node)
    prod_node.run()
    
    # Store in both databases
    test_hash = pyiron_database.store_node_in_database(
        test_db, test_node, store_outputs=True, 
        storage_path=test_storage, verbose=False
    )
    
    prod_hash = pyiron_database.store_node_in_database(
        prod_db, prod_node, store_outputs=True,
        storage_path=prod_storage, verbose=False
    )
    
    # Hashes should be identical (same inputs)
    assert test_hash == prod_hash, "Same inputs should produce same hash"
    
    # Get database records
    test_data = test_db.read(test_hash)
    prod_data = prod_db.read(prod_hash)
    
    # Output paths should be DIFFERENT
    assert test_data.output_path != prod_data.output_path, \
        "Different databases should use different file paths"
    
    # Both files should exist in their respective locations
    assert pathlib.Path(test_data.output_path).exists()
    assert pathlib.Path(prod_data.output_path).exists()
    
    # Files should be in different directories
    test_path = pathlib.Path(test_data.output_path)
    prod_path = pathlib.Path(prod_data.output_path)
    assert test_storage in test_path.parents
    assert prod_storage in prod_path.parents
    assert test_path.parent != prod_path.parent, \
        "Files should be in completely different directories"


def test_multiple_nodes_with_custom_path(tmp_path):
    """
    Verify multiple nodes can be stored in the same custom path.
    """
    # Create mock database
    custom_storage = tmp_path / "multi_node_storage"
    custom_storage.mkdir(exist_ok=True)
    db = MockInstanceDatabase(storage_path=custom_storage)
    
    # Create and execute two independent nodes
    graph = Graph(db=db)
    node1 = Add(x=2.0, y=3.0, store=True)
    node2 = Mul(x=5.0, y=6.0, store=True)
    
    graph.add_node(node1)
    graph.add_node(node2)
    
    node1.run()
    node2.run()
    
    # Store both nodes
    hash1 = pyiron_database.store_node_in_database(
        db, node1, store_outputs=True, storage_path=custom_storage, verbose=False
    )
    hash2 = pyiron_database.store_node_in_database(
        db, node2, store_outputs=True, storage_path=custom_storage, verbose=False
    )
    
    # Both should be in database
    assert db.read(hash1) is not None
    assert db.read(hash2) is not None
    
    # Both should have output_path in custom_storage
    data1 = db.read(hash1)
    data2 = db.read(hash2)
    
    assert data1.output_path is not None
    assert data2.output_path is not None
    
    # Both files should exist in custom_storage
    assert custom_storage in pathlib.Path(data1.output_path).parents
    assert custom_storage in pathlib.Path(data2.output_path).parents
    
    assert pathlib.Path(data1.output_path).exists()
    assert pathlib.Path(data2.output_path).exists()


# =========================================================================== #
# Test #4: Workflow Integration
# =========================================================================== #


def test_workflow_uses_database_storage_path(tmp_path):
    """
    Verify workflow uses db.storage_path when storing nodes.
    """
    from core import Workflow
    
    # Create custom storage path
    workflow_storage = tmp_path / "workflow_test"
    workflow_storage.mkdir(exist_ok=True)
    
    # Create mock database with storage path
    db = MockInstanceDatabase(storage_path=workflow_storage)
    
    # Create workflow with database
    wf = Workflow("storage_test", db=db)
    
    # Add node with store=True
    wf.add = Add(x=7.0, y=8.0, store=True)
    
    # Execute workflow
    wf.run()
    
    # Get the node hash
    node_hash = pyiron_database.get_hash(wf.add)
    
    # Verify node is in database
    db_data = db.read(node_hash)
    assert db_data is not None, "Node should be stored in database"
    
    # Verify output_path points to workflow_storage
    assert db_data.output_path is not None
    assert workflow_storage in pathlib.Path(db_data.output_path).parents
    
    # Verify file exists
    assert pathlib.Path(db_data.output_path).exists()


def test_database_attribute_accessible(tmp_path):
    """
    Verify database storage_path attribute is accessible and used correctly.
    """
    # Create mock database with storage path
    custom_storage = tmp_path / "db_attribute_test"
    custom_storage.mkdir(exist_ok=True)
    db = MockInstanceDatabase(storage_path=custom_storage)
    
    # Verify storage_path is set
    assert db.storage_path == custom_storage, "Database storage_path should be set correctly"
    
    # Create graph with database
    graph = Graph(db=db)
    node = Add(x=10.0, y=20.0, store=True)
    graph.add_node(node)
    node.run()
    
    # Store with database's storage path
    node_hash = pyiron_database.store_node_in_database(
        db,
        node,
        store_outputs=True,
        storage_path=db.storage_path,  # Explicitly use db.storage_path
        verbose=False
    )
    
    # Verify node is stored
    db_data = db.read(node_hash)
    assert db_data is not None
    assert db_data.output_path is not None
    
    # Verify file is in db.storage_path
    assert custom_storage in pathlib.Path(db_data.output_path).parents
    assert pathlib.Path(db_data.output_path).exists()


# ===========================================================================
# GroupNode database round-trip tests
# ===========================================================================


def _make_add_group():
    """Return a simple GroupNode with an Add child for testing."""
    from core import Graph
    from core.node import GroupNode
    from fixtures.nodes import Add

    subgraph = Graph()
    inner_add = Add(x=3.0, y=4.0)
    subgraph.add_node(inner_add)
    grp = GroupNode(label="grp", subgraph=subgraph)
    return grp


def test_groupnode_definition_stored_in_db(tmp_path):
    """store_node_in_database writes a JSON definition for GroupNodes."""
    from pyiron_database.instance_database.node import store_node_in_database, get_hash
    from pyiron_database.instance_database.node import node_to_jsongroup
    import json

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
    from pyiron_database.instance_database.node import store_node_in_database
    from fixtures.nodes import Add

    db = MockInstanceDatabase(storage_path=tmp_path)
    node = Add(x=1.0, y=2.0)

    node_hash = store_node_in_database(db, node)
    db_data = db.read(node_hash)

    assert db_data.definition is None, "FunctionNode should not have a definition"


def test_groupnode_restored_with_subgraph(tmp_path):
    """restore_node_from_database rebuilds the GroupNode's inner structure."""
    from pyiron_database.instance_database.node import (
        store_node_in_database,
        restore_node_from_database,
        get_hash,
        node_to_jsongroup,
    )
    from core.node import GroupNode

    db = MockInstanceDatabase(storage_path=tmp_path)
    grp = _make_add_group()
    node_hash = store_node_in_database(db, grp)

    restored, _ = restore_node_from_database(db, node_hash)

    assert isinstance(restored, GroupNode)
    assert list(restored.subgraph.nodes.keys()) == list(grp.subgraph.nodes.keys())


def test_groupnode_restored_inner_node_values(tmp_path):
    """Inner node input values survive the DB round-trip."""
    from pyiron_database.instance_database.node import (
        store_node_in_database,
        restore_node_from_database,
    )
    from core.node import GroupNode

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
    from pyiron_database.instance_database.node import (
        store_node_in_database,
        restore_node_from_database,
        node_inputs_to_jsongroup,
        get_hash,
    )
    from pyiron_database.generic_storage import JSONGroup
    from core import Graph, Edge
    from fixtures.nodes import Add, Mul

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
    from pyiron_database.instance_database.InstanceDatabase import InstanceDatabase
    db.create(InstanceDatabase.NodeData(
        hash=downstream_hash,
        qualname="Add",
        module="fixtures.nodes",
        version="not_defined",
        connected_inputs=["x", "y"],
        inputs=fake_inputs,
        outputs=["result"],
        output_path=None,
    ))

    _, graph = restore_node_from_database(db, downstream_hash)

    upstream_labels = [l for l in graph.nodes if l == "Add" or l.startswith("Add_")]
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
    from pyiron_database.instance_database.node import (
        store_node_in_database,
        restore_node_outputs,
        get_hash,
    )
    from core.graph import Graph
    from fixtures.nodes import Add
    import pyiron_database

    db = MockInstanceDatabase(storage_path=tmp_path)

    # Build a node and give it a store port + output value so outputs are stored.
    node = Add(x=3.0, y=4.0)
    node.inputs.add("store", port_type=bool, default=False, value=True, has_explicit_default=True)
    node.outputs.ports["result"]._value = 7.0
    node.outputs.ports["result"].ready = True

    node_hash = store_node_in_database(
        db, node, store_outputs=True, storage_path=tmp_path
    )
    db_result = db.read(node_hash)
    assert db_result is not None
    assert db_result.output_path is not None, "output_path should be set after store_outputs=True"

    # output_path is a full file path, not a directory.
    import pathlib
    full_path = pathlib.Path(db_result.output_path)
    assert full_path.suffix == ".hdf5", f"Expected .hdf5 suffix, got {full_path}"
    assert full_path.exists(), "HDF5 file must exist after storing"

    # Now restore: simulate the same node before execution (output cleared).
    node2 = Add(x=3.0, y=4.0)
    node2.inputs.add("store", port_type=bool, default=False, value=True, has_explicit_default=True)

    # restore_node_outputs with the PARENT directory must find the file.
    ok = pyiron_database.restore_node_outputs(node2, full_path.parent)
    assert ok, (
        "restore_node_outputs must return True when given the parent directory "
        f"of db_result.output_path. output_path={full_path}"
    )
    assert node2.outputs.ports["result"]._value == 7.0, (
        "Restored output value should be 7.0"
    )

    # Passing the full file path directly (old buggy call) must NOT silently
    # produce a wrong path — the file at 'full_path / hash.hdf5' doesn't exist.
    ok_buggy = pyiron_database.restore_node_outputs(node2, full_path)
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
    from core import NodeStatus, Workflow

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
    from pyiron_database.obj_reconstruction.util import serialize_obj, deserialize_obj
    import types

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
    import importlib, sys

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
    assert result.x == 99, "deserialize_obj must restore field values via __dict__.update"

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
    from core import NodeStatus, Workflow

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
