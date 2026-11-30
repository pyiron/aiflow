"""The result-store contract, as a suite every store implementation runs.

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
* A store's outputs land in the directory its configuration names.

To run it, a test module imports everything from here and defines ``STORES``,
a dict of ``{id: factory}``, and ``CHECKPOINT_STORES``, the ids of the stores
that are :class:`~aiflow.core.CheckpointStore`\\ s::

    from contracts.result_store import *  # noqa: F403

    def _file_store(home):  # a factory gets the test's HOME
        return Case(FileStore(home / "x"), lambda: home / "x")

    STORES = {"FileStore(Path)": _file_store}
    CHECKPOINT_STORES = []

:func:`pytest_generate_tests` runs each test on every store listed.  A new
store implementation adds itself as a factory; nothing else lists them.  Every
case runs in the test's own ``HOME`` (``tests/unit/conftest.py``).
"""

import dataclasses
import pathlib
from collections.abc import Callable

import numpy as np
import pytest

from aiflow.core import (
    CheckpointStore,
    FileStore,
    ResultStore,
    Workflow,
    as_function_node,
    get_hash,
    group_node,
)
from aiflow.core.result_store import STATUS_PENDING, STATUS_SUBMITTED


@as_function_node
def Add(x: float = 0.0, y: float = 0.0, store=False) -> float:
    result = x + y
    return result


@as_function_node
def Mul(x: float = 1.0, y: float = 1.0, store=False) -> float:
    result = x * y
    return result


@group_node("product", "total")
def MulAddGroup(x: float = 1.0, y: float = 1.0, z: float = 0.0):
    wf = Workflow("inner")
    wf.mul = Mul(x=x, y=y)
    wf.add = Add(x=wf.mul.outputs.result, y=z)
    return wf.mul, wf.add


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
    """A store, and where it must put its outputs."""

    store: ResultStore
    #: Where the store must put its outputs, resolved when the test looks.
    directory: Callable[[], pathlib.Path]


def _case(request):
    return request.module.STORES[request.param](pathlib.Path.home())


def pytest_generate_tests(metafunc):
    """Run each test on the ``STORES`` its module lists (``CHECKPOINT_STORES``
    for a test that needs a :class:`CheckpointStore`)."""
    for fixture, listed in (
        ("case", "STORES"),
        ("checkpoint_case", "CHECKPOINT_STORES"),
    ):
        if fixture in metafunc.fixturenames:
            ids = list(getattr(metafunc.module, listed))
            metafunc.parametrize(fixture, ids, indirect=True)


@pytest.fixture
def case(request):
    case = _case(request)
    yield case
    if hasattr(case.store, "close"):
        case.store.close()


@pytest.fixture
def checkpoint_case(request):
    case = _case(request)
    assert isinstance(case.store, CheckpointStore)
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
def test_a_checkpoint_store_records_what_it_saved(checkpoint_case, is_terminal):
    store = checkpoint_case.store
    node = _ran("float")
    key = _key(store, node)
    assert store.record(key) is None

    store.save(node, key, outputs=True, is_terminal=is_terminal)

    record = store.record(key)
    assert record["status"] is None
    assert record["is_terminal"] is is_terminal
    assert (
        pathlib.Path(record["output_path"])
        == checkpoint_case.directory() / f"{key}.hdf5"
    )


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


def test_a_checkpoint_is_not_a_result(checkpoint_case):
    store = checkpoint_case.store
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


def _checkpointed():
    """``second`` (with ``first`` upstream) in a workflow that has run."""
    wf = Workflow("checkpointed")
    wf.first = Add(x=1.0, y=1.0)
    wf.second = Add(x=wf.first, y=1.0)
    wf.run()
    return wf.first, wf.second


def test_a_save_completes_a_checkpoint(checkpoint_case):
    store = checkpoint_case.store
    first, second = _checkpointed()
    key, upstream = get_hash(second), get_hash(first)
    store.mark_submitted(second, key)

    store.save(second, key, outputs=True)
    store.save(first, upstream, outputs=True)

    for k in (key, upstream):
        assert store.lookup(k) is not None
        assert store.record(k)["status"] is None
        assert pathlib.Path(store.record(k)["output_path"]).name == f"{k}.hdf5"


def test_a_finished_record_is_not_overwritten_by_another_save(checkpoint_case):
    store = checkpoint_case.store
    node = _ran("float")
    key = get_hash(node)
    store.save(node, key, outputs=True)
    finished = store.record(key)

    store.save(node, key, outputs=False)

    assert store.record(key) == finished
    assert store.lookup(key) is not None
