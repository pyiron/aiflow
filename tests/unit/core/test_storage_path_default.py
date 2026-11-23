"""Hash-based storage without a database or an explicit storage path uses the
configured ``paths.DATA_STORAGE``, through every entry point that defaults to
it: the stored file lands there, and a later run finds it instead of
recomputing — for ``Workflow.run`` already in the checks that run before
anything executes.

Characterization for #137: ``storage_paths()`` replaces ``paths`` in #141, and
these tests must keep passing across that change.
"""

import pathlib

import pytest

from aiflow import database
from aiflow.core import Workflow, as_function_node
from aiflow.core.executor import GraphExecutor

#: The ``x`` of every ``Counted`` that actually executed.
CALLS = []


@as_function_node("y")
def Counted(x: float = 0.0, store=False) -> float:
    CALLS.append(x)
    y = x + 1
    return y


def _workflow():
    """``source`` (x=1) feeds ``stored`` (x=2), the only node that stores."""
    wf = Workflow("stored_result")
    wf.source = Counted(x=1.0)
    wf.stored = Counted(x=wf.source, store=True)
    return wf


def _workflow_run():
    wf = _workflow()
    wf.run()
    return wf.stored.outputs.y.value


def _graph_executor():
    wf = _workflow()
    GraphExecutor(wf._graph).run()
    return wf.stored.outputs.y.value


def _store_node_outputs():
    node = Counted(x=2.0, store=True)
    if not database.restore_node_outputs(node):
        node.run()
        database.store_node_outputs(node)
    return node.outputs.y.value


@pytest.mark.parametrize(
    "run, recomputed",
    [
        # The upstream of a restorable node is pruned before anything runs.
        pytest.param(_workflow_run, [], id="Workflow.run"),
        # No pruning: ``source`` runs again, ``stored`` is restored.
        pytest.param(_graph_executor, [1.0], id="GraphExecutor"),
        pytest.param(_store_node_outputs, [], id="store_node_outputs"),
    ],
)
def test_a_stored_result_lands_in_the_data_directory_and_is_restored(run, recomputed):
    # Imported here: it must be the module the isolation fixture patched.
    from aiflow.core.config import paths

    data = paths.DATA_STORAGE
    CALLS.clear()

    assert run() == 3.0
    stored = sorted(data.glob("*.hdf5"))
    assert len(stored) == 1, f"expected one stored result in {data}"
    # ``HOME`` is the test's own (see ``tests/unit/conftest.py``).
    elsewhere = [p for p in pathlib.Path.home().rglob("*.hdf5") if p.parent != data]
    assert not elsewhere, "a result was stored outside the data directory"

    CALLS.clear()
    assert run() == 3.0
    assert CALLS == recomputed
    assert sorted(data.glob("*.hdf5")) == stored
