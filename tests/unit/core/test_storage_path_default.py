"""Hash-based storage without a database or an explicit storage path uses the
configured ``paths.DATA_STORAGE``, through every entry point that defaults to
it: the stored file lands there, and a later run finds it instead of
recomputing — for ``Workflow.run`` already in the checks that run before
anything executes.

Characterization for #137, including behaviour known to be wrong, marked
``KNOWN WRONG`` with the stage that fixes it: ``storage_paths()`` replaces
``paths`` in #141, and these tests must keep passing across that change.
"""

import pathlib

import pytest

from aiflow import database
from aiflow.core import Workflow, as_function_node

#: The ``x`` of every ``Counted`` that actually executed.
CALLS = []


# Not from ``fixtures/nodes.py``: telling restore from recompute needs a node
# that records its calls.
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
    wf.run(verbose=True)  # any of executor/store_path/verbose runs GraphExecutor
    return wf.stored.outputs.y.value


def _store_node_outputs():
    node = Counted(x=2.0, store=True)
    if not database.restore_node_outputs(node):
        node.run()
        database.store_node_outputs(node)
    return node.outputs.y.value


#: What the second run must not compute again: ``stored`` restores, and
#: ``Workflow.run`` also prunes its upstream ``source``.
STORED = [2.0]
EVERYTHING = [1.0, 2.0]


@pytest.mark.parametrize(
    "run, moved, lands_in, skipped",
    [
        (_workflow_run, False, "data", EVERYTHING),
        (_graph_executor, False, "data", STORED),
        (_store_node_outputs, False, "data", STORED),
        # ``paths.DATA_STORAGE`` changed after import, as a config file read
        # later does.
        (_workflow_run, True, "data", EVERYTHING),
        # KNOWN WRONG (#45, #136): fixed by #142.  ``store_node_outputs`` keeps
        # the ``DATA_STORAGE`` of import time as its default, so GraphExecutor
        # stores there but restores from the new one and recomputes.
        (_graph_executor, True, "import-time", None),
        # KNOWN WRONG (#45, #136): fixed by #142.  Should land in "data".
        (_store_node_outputs, True, "import-time", STORED),
    ],
    ids=[
        "Workflow.run",
        "GraphExecutor",
        "store_node_outputs",
        "moved-Workflow.run",
        "moved-GraphExecutor",
        "moved-store_node_outputs",
    ],
)
def test_a_stored_result_lands_in_the_data_directory_and_is_restored(
    run, moved, lands_in, skipped, monkeypatch
):
    # Imported here: it must be the module the isolation fixture patched.
    from aiflow.core.config import paths

    # The isolation fixture gives ``store_node_outputs`` this as its default,
    # standing in for the directory configured when aiflow was imported.
    import_time = paths.DATA_STORAGE
    if moved:
        monkeypatch.setattr(paths, "DATA_STORAGE", import_time.parent / "moved")
        paths.DATA_STORAGE.mkdir()
    data = paths.DATA_STORAGE
    expected = {"data": data, "import-time": import_time}[lands_in]
    CALLS.clear()

    assert run() == 3.0
    stored = sorted(expected.glob("*.hdf5"))
    assert len(stored) == 1, f"expected one stored result in {expected}"
    # ``HOME`` is the test's own (see ``tests/unit/conftest.py``).
    elsewhere = [p for p in pathlib.Path.home().rglob("*.hdf5") if p not in stored]
    assert not elsewhere, f"a result was stored outside {expected}"

    CALLS.clear()
    assert run() == 3.0
    if skipped is None:
        assert 2.0 in CALLS, "the stored result was restored"
    else:
        assert not set(skipped) & set(CALLS), f"recomputed {CALLS}"
    assert sorted(pathlib.Path.home().rglob("*.hdf5")) == stored
