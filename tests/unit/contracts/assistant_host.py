"""The contract every ``AssistantHost`` keeps, checked over every host.

For the assistant, a host is the same whichever front end it is:

* ``save(name)`` writes the workflow to ``save_path(name)`` and returns that
  path; ``load(name)`` reads it back to a graph with the same nodes, edges and
  input values.
* ``workflow_dirs[0]`` is where a graph that was not loaded saves.
* ``apply_workflow_code(code)`` rebinds ``graph`` to the graph the code builds.
* ``clear()`` empties the graph.
* A failed ``add_node``, ``apply_workflow_code`` or ``load`` leaves the graph
  unchanged; ``add_node`` makes a taken label unique.
* ``add_node(path, label)`` adds a node of that type under that label.
* ``lock`` can be taken again by the thread that holds it.

A host must be an ``AssistantHost``: every case fails for one that is not.  A
new host adds a fixture ``make_host(directory) -> AssistantHost`` to the
tests that run this suite (``from contracts.assistant_host import *``): a host
whose workflow directory is *directory*.

The graph-tool part of the contract (confirmation, locking, refusing mutations
during a run) is added by the assistant's tests on top of this.
"""

LAYER = "ai"

import pytest

from aiflow.ai.host import AssistantHost
from aiflow.core import Edge

RANGE = "aiflow.core.stdlib.utilities.Range"
APPEND = "aiflow.core.stdlib.utilities.Append"

WORKFLOW_CODE = (
    "from aiflow.core import Workflow\n"
    "from aiflow.core.stdlib.utilities import Range\n"
    'wf = Workflow("w")\n'
    "wf.counted = Range(stop=3)\n"
)


@pytest.fixture
def new_host(make_host):
    """``make_host``, checking that what it makes is an ``AssistantHost``: no
    rule below holds for anything else."""

    def new(directory):
        host = make_host(directory)
        assert isinstance(host, AssistantHost)
        return host

    return new


@pytest.fixture
def host(new_host, tmp_path):
    return new_host(tmp_path)


def build(host: AssistantHost) -> None:
    """Put two connected nodes with a non-default input on the host's graph."""
    host.add_node(RANGE, "r")
    host.add_node(APPEND, "a")
    host.graph.nodes["r"].inputs.stop.value = 7
    host.graph.add_edge(Edge("r", "range", "a", "xs"))


def describe(graph):
    return (
        sorted(graph.nodes),
        sorted(
            (e.source, e.sourceHandle, e.target, e.targetHandle) for e in graph.edges
        ),
        graph.nodes["r"].inputs.stop.value,
    )


def test_add_node_adds_a_node_of_that_type_under_that_label(host):
    host.add_node(RANGE, "r")
    assert list(host.graph.nodes) == ["r"]
    assert type(host.graph.nodes["r"]).__name__ == "Range"


def test_clear_empties_the_graph(host):
    build(host)
    host.clear()
    assert len(host.graph.nodes) == 0
    assert len(host.graph.edges) == 0


def test_apply_workflow_code_rebinds_the_graph(host):
    host.add_node(APPEND, "old")
    before = host.graph
    host.apply_workflow_code(WORKFLOW_CODE)
    assert host.graph is not before
    assert list(host.graph.nodes) == ["counted"]
    assert list(before.nodes) == ["old"]


def test_an_unsaved_graph_saves_into_the_first_workflow_directory(host, tmp_path):
    assert host.workflow_dirs[0] == tmp_path
    host.add_node(RANGE, "r")
    assert host.save_path("flow").parent == tmp_path
    assert host.save("flow").parent == tmp_path
    assert host.save_path("flow.py") == host.save_path("flow")


def test_save_writes_to_save_path_and_load_reads_it_back(host):
    build(host)
    expected = describe(host.graph)

    path = host.save("flow")
    assert path == host.save_path("flow")
    assert path.is_file()
    assert host.graph.label == "flow"

    host.clear()
    host.load("flow")
    assert describe(host.graph) == expected
    # Both spellings of a workflow's name find it.
    host.clear()
    host.load("flow.py")
    assert describe(host.graph) == expected


def test_the_lock_is_reentrant(host):
    # A plain lock would block here: time out instead of hanging the suite.
    assert host.lock.acquire(timeout=5)
    try:
        reacquired = host.lock.acquire(timeout=1)
        if reacquired:
            host.lock.release()
        assert reacquired
    finally:
        host.lock.release()


def test_add_node_makes_a_taken_label_unique(host):
    host.add_node(RANGE, "r")
    host.add_node(RANGE, "r")
    assert len(host.graph.nodes) == 2


@pytest.mark.parametrize(
    "attempt",
    [
        lambda host: host.add_node("no_such_module.Nothing", "x"),
        lambda host: host.apply_workflow_code("this is not python ("),
        lambda host: host.load("no_such_workflow"),
    ],
    ids=["add_node", "apply_workflow_code", "load"],
)
def test_a_failed_edit_leaves_the_graph_unchanged(host, attempt):
    build(host)
    before = host.graph
    expected = describe(before)
    attempt(host)
    assert host.graph is before
    assert describe(host.graph) == expected
