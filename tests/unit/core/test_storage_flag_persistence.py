"""The database storage switch travels with the workflow file.

``Graph._recording_enabled`` is what ``aiflow.core.executor`` consults before writing a
result, and the GUI exposes it per graph.  It used to live only in memory, so
switching storage off, saving and reopening quietly turned it back on.

The switch is written as ``wf.storage_enabled = …`` next to the ``Workflow(...)``
construction — an ordinary attribute assignment, which the ``.py`` loader picks
up for free because it execs the source.  It is emitted *only* when the graph
carries the attribute: nothing in ``core`` ever sets it, so its presence means
somebody made a decision, and code generated from plain library workflows is
unchanged.
"""

from __future__ import annotations

import json

from aiflow.core import Workflow
from aiflow.core.graph import Graph
from aiflow.core.graph_to_workflow import graph_to_workflow_code
from aiflow.core.workflow_to_graph import workflow_code_to_graph

from fixtures.nodes import Add


def _graph(recording=None) -> Graph:
    wf = Workflow("chain")
    wf.a = Add(x=1, y=2)
    graph = wf._graph
    if recording is not None:
        graph._recording_enabled = recording
    return graph


# --------------------------------------------------------------------------- #
#  Code generation                                                              #
# --------------------------------------------------------------------------- #


def test_a_graph_with_no_preference_emits_no_line():
    """The no-churn guarantee: library-built workflows generate as before."""
    code = graph_to_workflow_code(_graph(), workflow_name="chain")
    assert "storage_enabled" not in code


def test_storage_off_is_written_out():
    code = graph_to_workflow_code(_graph(False), workflow_name="chain")
    assert "wf.storage_enabled = False" in code


def test_storage_on_is_written_out():
    """Explicit both ways.  Recording only the "off" case would make a workflow
    saved with storage on inherit whatever the next session's default happens
    to be."""
    code = graph_to_workflow_code(_graph(True), workflow_name="chain")
    assert "wf.storage_enabled = True" in code


# --------------------------------------------------------------------------- #
#  Round trip through the .py format                                            #
# --------------------------------------------------------------------------- #


def test_off_survives_a_round_trip():
    code = graph_to_workflow_code(_graph(False), workflow_name="chain")
    restored = workflow_code_to_graph(code)
    assert restored._recording_enabled is False


def test_on_survives_a_round_trip():
    code = graph_to_workflow_code(_graph(True), workflow_name="chain")
    restored = workflow_code_to_graph(code)
    assert restored._recording_enabled is True


def test_a_file_without_the_line_leaves_the_attribute_unset():
    """Absent, not defaulted to True — "no preference stored" is a distinct
    state from "stored as on", and it is what lets the GUI apply the configured
    default to workflows that predate this."""
    code = graph_to_workflow_code(_graph(), workflow_name="chain")
    restored = workflow_code_to_graph(code)
    assert not hasattr(restored, "_recording_enabled")


def test_the_round_trip_is_stable():
    """Regenerating from a restored graph produces the same line, not a second
    one and not a dropped one."""
    first = graph_to_workflow_code(_graph(False), workflow_name="chain")
    second = graph_to_workflow_code(
        workflow_code_to_graph(first), workflow_name="chain"
    )
    assert second.count("storage_enabled") == 1
    assert "wf.storage_enabled = False" in second


# --------------------------------------------------------------------------- #
#  The legacy .json format                                                      #
# --------------------------------------------------------------------------- #


def test_json_state_carries_the_flag():
    state = _graph(False).__getstate__()
    assert state["recording_enabled"] is False


def test_json_state_omits_it_when_no_preference_was_expressed():
    assert "recording_enabled" not in _graph().__getstate__()


def test_json_round_trip(tmp_path):
    p = tmp_path / "chain.json"
    _graph(False).save(str(p))

    restored = Graph.load(str(p))

    assert restored._recording_enabled is False


def test_a_legacy_json_file_leaves_the_attribute_unset(tmp_path):
    p = tmp_path / "chain.json"
    _graph().save(str(p))
    # Belt and braces: an actually old file has no such key at all.
    assert "recording_enabled" not in json.loads(p.read_text())

    restored = Graph.load(str(p))

    assert not hasattr(restored, "_recording_enabled")
