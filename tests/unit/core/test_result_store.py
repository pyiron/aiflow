"""The contract every result store keeps, checked over every store.

* What a store saves under a key, it returns for that key, and for no other.
* ``exists`` agrees with ``lookup``: before a save, after a save and after a
  save without outputs.
* A save without outputs never makes a hit: PostgreSQL writes a row without
  outputs, ``FileStore`` writes nothing.
* A check-point is not a result: after ``mark_submitted`` neither the node nor
  its upstream nodes are found, even with their result files already written,
  and their rows say submitted and pending.
* A stored result that cannot be read raises, rather than looking like a miss.
* A check-point store's row records what was saved: no status, the output
  file, and whether the node was terminal.
* A store's outputs land in the directory its configuration names: a
  ``FileStore`` path given as ``str``, ``Path`` or ``~/…`` is the same
  directory as its ``Path`` equivalent, and ``FileStore()`` is the data
  directory configured when the store is used, not when it was made.

Every case runs in the test's own ``HOME`` (``tests/unit/conftest.py``).
"""

import dataclasses
import pathlib

import numpy as np
import pytest

from aiflow.core import (
    CheckpointStore,
    FileStore,
    ResultStore,
    Workflow,
    as_function_node,
    get_hash,
)
from aiflow.core.result_store import STATUS_PENDING, STATUS_SUBMITTED
from aiflow.core.settings import save_section, storage_paths
from fixtures.nodes import Add, MulAddGroup


@dataclasses.dataclass
class Point:
    x: float
    y: float


#: The output values a store must give back, by kind.
VALUES = {
    "int": 3,
    "float": 2.5,
    "numpy array": np.arange(4.0),
    "list": [1, "a", 2.0],
    "dict": {"a": 1, "b": [2, 3]},
    "dataclass": Point(1.0, 2.0),
}


@as_function_node("value")
def Emit(kind: str = "int", store=False):
    value = VALUES[kind]
    return value


def _ran(kind):
    """A node, run in a workflow, whose outputs are of the given kind."""
    wf = Workflow("contract")
    if kind == "GroupNode":
        wf.node = MulAddGroup(x=2.0, y=3.0, z=1.0)
    else:
        wf.node = Emit(kind=kind)
    wf.run()
    return wf.node


# ---------------------------------------------------------------------------
# The stores
# ---------------------------------------------------------------------------


@dataclasses.dataclass
class Case:
    store: ResultStore
    #: Where the store must put its outputs, resolved when the test looks.
    directory: object


def _file_str(home):
    return Case(FileStore(str(home / "by_str")), lambda: home / "by_str")


def _file_path(home):
    return Case(FileStore(home / "by_path"), lambda: home / "by_path")


def _file_tilde(home):
    return Case(FileStore("~/by_tilde"), lambda: home / "by_tilde")


def _file_default(home):
    return Case(FileStore(), lambda: storage_paths().data)


def _file_default_root_changed(home):
    store = FileStore()
    # Changed after the store was made, as saving the settings does.
    save_section("core", {"root": str(home / "later_root")})
    return Case(store, lambda: storage_paths().data)


def _postgres(home):
    pytest.importorskip("sqlalchemy")
    from aiflow.database import PostgreSQLInstanceDatabase

    db = PostgreSQLInstanceDatabase(f"sqlite:///{home / 'x.sqlite'}")
    db.init()
    return Case(db, lambda: pathlib.Path(db.storage_path))


STORES = {
    "FileStore(str)": _file_str,
    "FileStore(Path)": _file_path,
    "FileStore(~/...)": _file_tilde,
    "FileStore()": _file_default,
    "FileStore(), root changed after": _file_default_root_changed,
    "PostgreSQL on SQLite": _postgres,
}
CHECKPOINT_STORES = ["PostgreSQL on SQLite"]


@pytest.fixture
def case(request):
    case = STORES[request.param](pathlib.Path.home())
    yield case
    if hasattr(case.store, "close"):
        case.store.close()


def _key(store, node):
    """The key to save *node* under.

    PostgreSQL checks that a saved row rebuilds a node whose hash is the key,
    so it gets the node's hash.  A ``FileStore`` takes any key; it gets one that
    is not the hash, so a store that keys on a hash of its own is caught.
    """
    key = get_hash(node)
    return key if isinstance(store, CheckpointStore) else f"pinned-{key}"


def _assert_agree(store, key):
    assert store.exists(key) == (store.lookup(key) is not None)


def _stored_files():
    return set(pathlib.Path.home().rglob("*.hdf5"))


# ---------------------------------------------------------------------------
# The rules
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("kind", [*VALUES, "GroupNode"])
@pytest.mark.parametrize("case", STORES, indirect=True)
def test_a_store_returns_what_it_saved_under_a_key(case, kind):
    store = case.store
    node = _ran(kind)
    key = _key(store, node)
    other = _key(store, Add(x=7.0))
    assert isinstance(store, ResultStore)
    assert store.lookup(key) is None
    _assert_agree(store, key)
    # A record of an earlier run without outputs does not hide the result.
    store.save(node, key, outputs=False)

    store.save(node, key, outputs=True)

    hit = store.lookup(key)
    assert hit is not None
    expected = {label: port.value for label, port in node.outputs.items()}
    assert hit.outputs.keys() == expected.keys()
    for label, value in expected.items():
        assert type(hit.outputs[label]) is type(value)
        np.testing.assert_equal(hit.outputs[label], value)
    _assert_agree(store, key)
    assert store.lookup(other) is None
    _assert_agree(store, other)
    assert _stored_files() == {case.directory() / f"{key}.hdf5"}


@pytest.mark.parametrize("is_terminal", [False, True])
@pytest.mark.parametrize("case", STORES, indirect=True)
def test_a_save_without_outputs_never_makes_a_hit(case, is_terminal):
    store = case.store
    node = _ran("float")
    key = _key(store, node)

    store.save(node, key, outputs=False, is_terminal=is_terminal)

    assert store.lookup(key) is None
    _assert_agree(store, key)
    assert _stored_files() == set()
    if isinstance(store, CheckpointStore):
        record = store.record(key)
        assert record["status"] is None
        assert record["output_path"] is None
        assert record["is_terminal"] is is_terminal


@pytest.mark.parametrize("is_terminal", [False, True])
@pytest.mark.parametrize("case", CHECKPOINT_STORES, indirect=True)
def test_a_checkpoint_store_records_what_it_saved(case, is_terminal):
    store = case.store
    node = _ran("float")
    key = _key(store, node)
    assert store.record(key) is None

    store.save(node, key, outputs=True, is_terminal=is_terminal)

    record = store.record(key)
    assert record["status"] is None
    assert record["is_terminal"] is is_terminal
    assert pathlib.Path(record["output_path"]) == case.directory() / f"{key}.hdf5"


@pytest.mark.parametrize("case", STORES, indirect=True)
def test_an_unreadable_stored_result_raises_rather_than_misses(case):
    """The engine, not the store, turns a broken file into a warning and a miss."""
    store = case.store
    node = _ran("float")
    key = _key(store, node)
    store.save(node, key, outputs=True)
    (case.directory() / f"{key}.hdf5").write_bytes(b"not an HDF5 file")

    with pytest.raises(Exception):  # the rule is "raises", not which error
        store.lookup(key)
    assert store.exists(key)


@pytest.mark.parametrize("case", CHECKPOINT_STORES, indirect=True)
def test_a_checkpoint_is_not_a_result(case):
    store = case.store
    wf = Workflow("checkpointed")
    wf.first = Add(x=1.0, y=1.0)
    wf.second = Add(x=wf.first, y=1.0, store=True)
    wf.run()
    key, upstream = get_hash(wf.second), get_hash(wf.first)

    store.mark_submitted(wf.second, key)
    # A readable result where a store that ignored the check-point would find
    # it: the remote side may write it before the row is completed.
    files = FileStore(store.storage_path)
    files.save(wf.second, key, outputs=True)
    files.save(wf.first, upstream, outputs=True)

    for k in (key, upstream):
        assert store.lookup(k) is None
        _assert_agree(store, k)
    assert store.record(key)["status"] == STATUS_SUBMITTED
    assert store.record(upstream)["status"] == STATUS_PENDING


def test_a_file_store_is_not_a_checkpoint_store():
    """File-based check-pointing is out of scope (brief #161)."""
    assert not isinstance(FileStore(), CheckpointStore)
