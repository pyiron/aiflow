"""Trimming never drops the inputs of a node that then isn't restored.

Before a run, the graph engine prunes the nodes whose only consumers will be
restored from the store instead of executed.  Two things are checked through
``Workflow.run()``, with nodes that record their calls:

* which nodes a second run executes: the restored nodes and their exclusive
  upstream do not run, everything else does;
* that the decision to prune agrees with the decision to restore, over the
  storage states where the two used to disagree: a result stored somewhere
  else than where the run looks (the configured data directory, while the
  workflow has its own ``storage_path``), and database rows without outputs: a
  check-point, and a finished node whose outputs could not be stored.  Such a
  row stands in for a *terminal* node only.
"""

from __future__ import annotations

import pathlib
import unittest
from unittest.mock import MagicMock, patch

import pytest

from aiflow.core import Workflow, as_function_node
from aiflow.core.settings import storage_paths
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


@pytest.mark.parametrize(
    "build, executed",
    [
        pytest.param(_chain({"b"}), ["c"], id="stored middle: upstream pruned"),
        pytest.param(_chain({"c"}), [], id="stored sink: nothing runs"),
        pytest.param(_chain({"a", "b"}), ["c"], id="stored chain"),
        pytest.param(_shared_ancestor, ["a", "d"], id="shared ancestor kept"),
    ],
)
def test_a_second_run_executes_only_what_was_not_stored(build, executed):
    _, first = _run(build)
    assert set(first) >= set(executed)

    _, second = _run(build)

    assert second == executed


# ── Pruning agrees with restoring ────────────────────────────────────────────


def _source_and_stored(sink: bool):
    """source → stored (keeps its outputs), optionally → sink."""

    def build(wf):
        source = _node(wf, "source", 1.0)
        stored = _node(wf, "stored", source, store=True)
        if sink:
            _node(wf, "sink", stored)

    return build


def _database():
    pytest.importorskip("sqlalchemy")
    from aiflow.database import PostgreSQLInstanceDatabase

    db = PostgreSQLInstanceDatabase(f"sqlite:///{pathlib.Path.home() / 'trim.sqlite'}")
    db.init()
    return db


def _stored_elsewhere(build):
    """Stored in the data directory; the workflow looks in its own."""
    _run(build)
    assert list(storage_paths().data.glob("*.hdf5"))
    return {"storage_path": pathlib.Path.home() / "own"}


def _row(**columns):
    """Stored on a database, then the row loses its outputs."""

    def state(build):
        db = _database()
        wf, _ = _run(build, db=db)
        key = wf.stored._pre_exec_hash
        pathlib.Path(db.read(key).output_path).unlink()
        db.update(key, output_path=None, **columns)
        return {"db": db}

    return state


def _check_point(build):
    from aiflow.database import STATUS_SUBMITTED

    return _row(status=STATUS_SUBMITTED)(build)


#: storage state -> how to set it up before the second run
STATES = {
    "stored elsewhere": _stored_elsewhere,
    "check-point row": _check_point,
    "row without outputs": _row(),
}


@pytest.mark.parametrize("sink", [True, False], ids=["feeds a sink", "terminal"])
@pytest.mark.parametrize("state", STATES)
def test_trimming_never_drops_the_inputs_of_a_node_that_then_runs(state, sink):
    build = _source_and_stored(sink)
    construct = STATES[state](build)

    wf, executed = _run(build, **construct)

    if state == "row without outputs" and not sink:
        # A finished terminal node whose outputs could not be stored: the row
        # stands in for it, so neither it nor its upstream runs.
        assert executed == []
    else:
        assert executed[:2] == ["source", "stored"]
        assert wf.stored.outputs.y.value == 3.0
    if "db" in construct:
        construct["db"].close()


def test_a_terminal_node_whose_outputs_cannot_be_stored_runs_once(recwarn):
    """How a row without outputs comes about: an unpicklable sink."""
    db = _database()

    def build(wf):
        source = _node(wf, "source", 1.0)
        wf.plot = Plot(name="plot", x=source, store=True)

    assert _run(build, db=db)[1] == ["source", "plot"]
    assert _run(build, db=db)[1] == []
    db.close()


# ── The database row for an unpicklable output ───────────────────────────────


class TestTerminalNodeStorage(unittest.TestCase):
    def test_store_node_in_database_creates_db_entry_when_output_unpicklable(self):
        """When store_node_outputs raises StorageSkippedWarning, db.create()
        must still be called with output_path=None."""
        from aiflow.core.storage.outputs import StorageSkippedWarning
        from aiflow.database.instance_database.node import store_node_in_database

        node = Add(store=True)
        node.inputs.ports["x"].set_value(1.0)
        node.inputs.ports["y"].set_value(2.0)
        node.outputs.ports["result"].set_value(3.0)

        mock_db = MagicMock()
        mock_db.create = MagicMock()

        with (
            patch(
                "aiflow.database.instance_database.node.store_node_outputs",
                side_effect=StorageSkippedWarning("cannot pickle"),
            ),
            patch(
                "aiflow.database.instance_database.node.get_hash",
                return_value="deadbeef" * 8,
            ),
        ):
            import warnings

            with warnings.catch_warnings(record=True):
                warnings.simplefilter("always")
                store_node_in_database(mock_db, node, store_outputs=True)

        mock_db.create.assert_called_once()
        node_data = mock_db.create.call_args[0][0]
        self.assertIsNone(
            node_data.output_path,
            "DB entry must have output_path=None when pickling failed",
        )
