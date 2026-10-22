"""
tests/unit/core/test_group_output_storage.py
────────────────────────────────────────────
Regression tests for a group node that published None instead of its settings.

``_trim_to_needed`` prunes a child whose every consumer can be restored from
storage.  A child that also feeds a *group output* port looks exactly like that
— it has no other consumer inside the subgraph — so on the second run it was
pruned, never ran, and the group published the port's default instead of its
value.  ``GroupNode._output_source_labels`` names those children so the
trimming keeps them.

The second test guards the other end of the same contract: a group stored under
``store=True`` must write every exposed output, not just the ones its own
execute() produced.
"""

from __future__ import annotations

import h5py
import pytest

from aiflow.core import Workflow, group_node
from aiflow.core.node import as_function_node, set_reserved_port


@as_function_node("scaled")
def Scale(x: float = 1.0, factor: float = 1.0):
    scaled = x * factor
    return scaled


@as_function_node("budget")
def Settings(budget: int = 3):
    budget = int(budget)
    return budget


@group_node("scaled", "budget")
def ScaleWithBudget(x, budget):
    """A stored child, plus a setting published straight to the surface.

    ``settings`` feeds nothing but ``heavy`` — which is restorable on the
    second run — and the group's own ``budget`` port.
    """
    inner = Workflow("ScaleWithBudget")
    inner.settings = Settings(budget=budget)
    inner.heavy = Scale(x=x, factor=inner.settings.outputs.budget, store=True)
    return inner.heavy, inner.settings.outputs.budget


@pytest.fixture
def storage(tmp_path, monkeypatch):
    """Point hash-based storage at a directory this test owns."""
    # Imported here: other tests re-import the config module, replacing ``paths``.
    from aiflow.core.config import paths

    monkeypatch.setattr(paths, "DATA_STORAGE", tmp_path)
    return tmp_path


def _run(label="group_budget"):
    wf = Workflow(label)
    wf.g = ScaleWithBudget(x=2.0, budget=5)
    wf.run()
    return wf


def test_a_published_setting_survives_the_cached_rerun(storage):
    first = _run()
    assert first.g.outputs.scaled.value == 10.0
    assert first.g.outputs.budget.value == 5

    assert list(storage.glob("*.hdf5")), "the stored child wrote nothing"

    # Same inputs, fresh objects: `heavy` restores from the file above, which
    # used to make `settings` look unnecessary.
    second = _run("group_budget_again")

    assert second.g.outputs.scaled.value == 10.0
    assert second.g.outputs.budget.value == 5
    assert second.g.subgraph.nodes["settings"].outputs.budget.value == 5


def test_every_exposed_output_of_a_stored_group_reaches_the_store(storage):
    wf = Workflow("stored_group")
    wf.g = ScaleWithBudget(x=2.0, budget=5)
    set_reserved_port(wf.g, "store", True)
    wf.run()

    stored = set()
    for path in storage.glob("*.hdf5"):
        with h5py.File(path, "r") as handle:
            stored |= set(handle.keys())

    assert {"scaled", "budget"} <= stored
