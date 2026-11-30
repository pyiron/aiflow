"""Trimming never drops the inputs of a node that then isn't restored.

Before a run, the graph engine prunes the nodes whose only consumers will be
restored from the store instead of executed.  Two things are checked through
``Workflow.run()``, with nodes that record their calls:

* which nodes a second run executes: the restored nodes and their exclusive
  upstream do not run, everything else does;
* that the decision to prune agrees with the decision to restore, over the
  storage states where the two used to disagree: a result stored somewhere
  else than where the run looks (the configured data directory, while the
  workflow has its own store), and database rows without outputs: a
  check-point, and a finished node whose outputs could not be stored.  Such a
  row stands in for a *terminal* node only.

The cases that need a store with rows run on ``database``, a fixture: here an
in-memory check-point store, in ``tests/unit/database`` the PostgreSQL one.
"""

from __future__ import annotations

import pathlib

import pytest

from aiflow.core import FileStore, Workflow, as_function_node, group_node
from aiflow.core.settings import storage_paths
from fixtures.memory_store import MemoryStore
from fixtures.nodes import Add

#: The name of every node below that executed, in order.
CALLS = []


# Not from ``fixtures/nodes.py``: telling restore from recompute needs a node
# that records its calls.
@as_function_node("y")
def Counted(name: str = "", x: float = 0.0, store=False) -> float:
    CALLS.append(name)
    y = x + 1
    return y


class Unpicklable:
    def __reduce_ex__(self, protocol):
        raise TypeError("Unpicklable cannot be pickled")


@as_function_node("figure")
def Plot(name: str = "", x: float = 0.0, store=False):
    CALLS.append(name)
    figure = Unpicklable()
    return figure


def _run(build, **construct):
    """Build a fresh workflow, run it and return it with what it executed."""
    wf = Workflow("trim", **construct)
    build(wf)
    CALLS.clear()
    wf.run()
    return wf, list(CALLS)


def _node(wf, name, x, store=False):
    setattr(wf, name, Counted(name=name, x=x, store=store))
    return getattr(wf, name)


# ── Which nodes a second run executes ────────────────────────────────────────


def _chain(stored):
    """a → b → c, with the nodes in *stored* keeping their outputs."""

    def build(wf):
        a = _node(wf, "a", 1.0, "a" in stored)
        b = _node(wf, "b", a, "b" in stored)
        _node(wf, "c", b, "c" in stored)

    return build


def _shared_ancestor(wf):
    """a feeds b (stored) and d; both feed c, so d still needs a."""
    a = _node(wf, "a", 1.0)
    b = _node(wf, "b", a, store=True)
    d = _node(wf, "d", a)
    wf.c = Add(x=b, y=d)


def _default():
    return {}


def _directory():
    return {"store": FileStore(pathlib.Path.home() / "results")}


def _on_database(database):
    # Every node gets a row here, also those without ``store=True``.
    return {"store": database}


@pytest.fixture
def database():
    """A check-point store, over a database's rows or not."""
    return MemoryStore()


@pytest.fixture
def edit_row():
    """``edit_row(store, key, **columns)`` changes columns of the store's row."""

    def edit(store, key, **columns):
        for name, value in columns.items():
            setattr(store.rows[key], name, value)

    return edit


@pytest.mark.parametrize("storage", [_default, _directory, _on_database])
@pytest.mark.parametrize(
    "build, executed",
    [
        pytest.param(_chain({"b"}), ["c"], id="stored middle: upstream pruned"),
        pytest.param(_chain({"c"}), [], id="stored sink: nothing runs"),
        pytest.param(_chain({"a", "b"}), ["c"], id="stored chain"),
        pytest.param(_shared_ancestor, ["a", "d"], id="shared ancestor kept"),
    ],
)
def test_a_second_run_executes_only_what_was_not_stored(
    build, executed, storage, database
):
    construct = storage(database) if storage is _on_database else storage()
    _, first = _run(build, **construct)
    assert set(first) >= set(executed)

    _, second = _run(build, **construct)

    assert second == executed


# ── Pruning agrees with restoring ────────────────────────────────────────────


def _source_and_stored(sink: bool, store: bool = True):
    """source → stored (keeps its outputs), optionally → sink."""

    def build(wf):
        source = _node(wf, "source", 1.0)
        stored = _node(wf, "stored", source, store=store)
        if sink:
            _node(wf, "sink", stored)

    return build


def _stored_elsewhere(build, database, edit_row):
    """Stored in the data directory; the workflow looks in its own."""
    _run(build)
    assert list(storage_paths().data.glob("*.hdf5"))
    return {"store": FileStore(pathlib.Path.home() / "own")}


def _row(**columns):
    """Stored on a database, then the row loses its outputs."""

    def state(build, database, edit_row):
        wf, _ = _run(build, store=database)
        key = wf.stored._pre_exec_hash
        pathlib.Path(database.record(key)["output_path"]).unlink()
        edit_row(database, key, output_path=None, **columns)
        return {"store": database}

    return state


def _check_point(build, database, edit_row):
    from aiflow.core.result_store import STATUS_SUBMITTED

    return _row(status=STATUS_SUBMITTED)(build, database, edit_row)


def _outputs_skipped(build, database, edit_row):
    from aiflow.core.result_store import STATUS_OUTPUTS_SKIPPED

    return _row(status=STATUS_OUTPUTS_SKIPPED)(build, database, edit_row)


def _recorded_only(build, database, edit_row):
    """Run on a database without ``store=True`` first: only recorded."""
    _run(_source_and_stored(sink=False, store=False), store=database)
    return {"store": database}


#: storage state -> how to set it up before the second run
STATES = {
    "stored elsewhere": _stored_elsewhere,
    "check-point row": _check_point,
    "row without outputs": _row(),
    "recorded without store=True": _recorded_only,
    "outputs could not be stored": _outputs_skipped,
}


@pytest.mark.parametrize("sink", [True, False], ids=["feeds a sink", "terminal"])
@pytest.mark.parametrize("state", STATES)
def test_trimming_never_drops_the_inputs_of_a_node_that_then_runs(
    state, sink, database, edit_row
):
    build = _source_and_stored(sink)
    construct = STATES[state](build, database, edit_row)

    wf, executed = _run(build, **construct)

    if state == "outputs could not be stored" and not sink:
        # A finished terminal node whose outputs could not be stored: the row
        # stands in for it, so neither it nor its upstream runs.
        assert executed == []
    else:
        assert executed[:2] == ["source", "stored"]
        assert wf.stored.outputs.y.value == 3.0
        # ... and its result is stored now, so the next run restores it.
        assert "stored" not in _run(build, **construct)[1]


def test_a_terminal_node_whose_outputs_cannot_be_stored_runs_once(database, recwarn):
    """How a row that stands in comes about: an unpicklable sink."""
    from aiflow.core.result_store import STATUS_OUTPUTS_SKIPPED

    db = database

    def build(wf):
        source = _node(wf, "source", 1.0)
        wf.plot = Plot(name="plot", x=source, store=True)

    wf, executed = _run(build, store=db)
    assert executed == ["source", "plot"]
    row = db.record(wf.plot._pre_exec_hash)
    assert row["output_path"] is None and row["status"] == STATUS_OUTPUTS_SKIPPED
    assert _run(build, store=db)[1] == []


@group_node("figure")
def PlotGroup(x: float = 0.0):
    inner = Workflow("inner")
    inner.source = Counted(name="source", x=x)
    inner.plot = Plot(name="plot", x=inner.source, store=True)
    return inner.plot


def test_a_node_feeding_a_group_output_is_not_terminal(database):
    """Its outputs leave the subgraph, so a row stands in for it only as for a
    node with consumers: never.  The group's output must be produced."""
    db = database

    def build(wf):
        wf.group = PlotGroup(x=1.0)

    _run(build, store=db)
    wf, executed = _run(build, store=db)

    assert executed == ["source", "plot"]
    assert isinstance(wf.group.outputs.figure.value, Unpicklable)
