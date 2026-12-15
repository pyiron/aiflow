"""The contract every ``AssistantHost`` keeps, checked over every host.

For the assistant, a host is the same whichever front end it is:

* ``save(name)`` writes the workflow to ``save_path(name)`` and returns that
  path; ``load(name)`` reads it back to a graph with the same nodes, edges and
  input values.
* ``workflow_dirs[0]`` is where a graph that was not loaded saves.
* ``apply_workflow_code(code)`` rebinds ``graph`` to the graph the code builds.
* ``clear()`` empties the graph.
* A failed ``add_node``, ``apply_workflow_code`` or ``load`` leaves the graph
  unchanged, and ``load`` only ever reads a file inside ``workflow_dirs``; ``add_node`` makes a taken label unique.
* ``add_node(path, label)`` adds a node of that type under that label.
* ``lock`` can be taken again by the thread that holds it.
* A graph that replaces the current one (``clear``, ``load``,
  ``apply_workflow_code``, ``roundtrip_workflow``) keeps its ``store``.

And the graph tools (``GraphToolContext``) behave the same on every host:

* a tool call acts on ``graph``, also after ``apply_workflow_code`` or
  ``load`` has rebound it;
* ``save_workflow`` writes where ``save_path`` says, and asks for confirmation
  only when that file exists;
* a destructive tool asks ``request_confirmation`` unless auto-approved, and
  runs only when approved;
* every tool call holds ``lock``;
* while ``is_running``, a tool that changes the graph refuses, and the reading
  tools still answer.

A host must be an ``AssistantHost``: every case fails for one that is not.  A
new host adds two fixtures to the tests that run this suite
(``from contracts.assistant_host import *``):

* ``make_host(directory) -> AssistantHost``: a host whose workflow directory is
  *directory*, with no node library, whose ``request_confirmation`` leaves the
  question open for the test to answer;
* ``start_run(host, label)``: start running the node *label* of ``host.graph``
  in the background, the way the host runs a graph.
"""

LAYER = "ai"

import threading
import time

import pytest

from aiflow.ai.graph_tools import NOT_RUN, GraphToolContext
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
    host.graph.nodes["a"].inputs.x.value = 0  # so that the graph can run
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


def load_a_file_outside(host, how):
    """Load a workflow that exists, but beside the workflow directories, by a
    name that points out of them."""
    outside = host.workflow_dirs[0].parent / "outside_the_workflow_dirs.py"
    outside.write_text(WORKFLOW_CODE, encoding="utf-8")
    if how == "absolute":
        return host.load(str(outside))
    return host.load(f"../{outside.name}")


@pytest.mark.parametrize(
    "attempt",
    [
        lambda host: host.add_node("no_such_module.Nothing", "x"),
        lambda host: host.apply_workflow_code("this is not python ("),
        lambda host: host.load("no_such_workflow"),
        lambda host: load_a_file_outside(host, "absolute"),
        lambda host: load_a_file_outside(host, "relative"),
    ],
    ids=[
        "add_node",
        "apply_workflow_code",
        "load",
        "load_absolute_path_outside",
        "load_relative_path_outside",
    ],
)
def test_a_failed_edit_leaves_the_graph_unchanged(host, attempt):
    build(host)
    before = host.graph
    expected = describe(before)
    attempt(host)
    assert host.graph is before
    assert describe(host.graph) == expected


@pytest.mark.parametrize("name", ["no_such_workflow", "../outside_flow.py"])
def test_load_workflow_does_not_claim_a_load_that_did_not_happen(host, name):
    ctx = tools(host, auto_approve=True)
    build(host)
    before = host.graph

    result = ctx.call("load_workflow", {"name": name})

    assert host.graph is before
    assert result.startswith("Error")


@pytest.mark.parametrize(
    "replace",
    [
        lambda host, tmp: host.clear(),
        lambda host, tmp: host.apply_workflow_code(WORKFLOW_CODE),
        lambda host, tmp: host.load("flow"),
        lambda host, tmp: host.roundtrip_workflow(tmp),
    ],
    ids=["clear", "apply_workflow_code", "load", "roundtrip_workflow"],
)
def test_a_replaced_graph_keeps_the_store(host, tmp_path_factory, replace):
    from aiflow.core import FileStore

    store = FileStore(tmp_path_factory.mktemp("store"))
    build(host)
    host.save("flow")
    host.graph.store = store
    before = host.graph

    replace(host, tmp_path_factory.mktemp("scratch"))

    assert host.graph is not before
    assert host.graph.store is store


# --------------------------------------------------------------------------- #
#  The graph tools on the host                                                 #
# --------------------------------------------------------------------------- #


def tools(host: AssistantHost, **options) -> GraphToolContext:
    """The tool context an assistant run builds for *host*."""
    return GraphToolContext(host, confirm=host.request_confirmation, **options)


def call_and_answer(ctx, name, args, approve):
    """Call *name*, answering any question it asks with *approve*.

    Returns the result and whether it asked.
    """
    result = []
    worker = threading.Thread(target=lambda: result.append(ctx.call(name, args)))
    worker.start()
    asked = False
    deadline = time.monotonic() + 10
    while worker.is_alive() and time.monotonic() < deadline:
        if ctx.pending:
            asked = True
            for pending_id in list(ctx.pending):
                ctx.resolve(pending_id, approve)
        time.sleep(0.01)
    worker.join(timeout=10)
    assert result, f"{name} neither returned nor asked"
    return result[0], asked


def load_saved(host):
    host.add_node(RANGE, "saved")
    host.save("flow")
    host.clear()
    host.load("flow")


@pytest.mark.parametrize(
    "rebind",
    [
        lambda host: host.apply_workflow_code(WORKFLOW_CODE),
        load_saved,
    ],
    ids=["apply_workflow_code", "load"],
)
def test_tool_calls_act_on_the_graph_the_host_has_now(host, rebind):
    ctx = tools(host, auto_approve=True)
    before = host.graph
    rebind(host)
    assert host.graph is not before

    assert "Added" in ctx.call("add_node", {"node_path": APPEND, "label": "late"})
    assert "late" in host.graph.nodes
    assert "late" not in before.nodes
    assert "late" in ctx.call("list_nodes", {})


def test_save_workflow_writes_where_save_path_says_and_asks_only_to_overwrite(host):
    ctx = tools(host)
    host.add_node(RANGE, "r")
    target = host.save_path("flow")
    assert not target.exists()

    first, asked = call_and_answer(ctx, "save_workflow", {"name": "flow"}, True)
    assert not asked, first
    assert target.is_file()
    assert host.graph.label == "flow"

    host.add_node(APPEND, "a")
    again, asked = call_and_answer(ctx, "save_workflow", {"name": "flow"}, False)
    assert asked
    assert again.startswith(NOT_RUN)
    # Declined, so the file still holds the first save.
    host.load("flow")
    assert list(host.graph.nodes) == ["r"]


@pytest.mark.parametrize("approve", [True, False], ids=["approved", "declined"])
def test_a_destructive_tool_runs_only_once_the_host_s_user_approves(host, approve):
    ctx = tools(host)
    build(host)

    result, asked = call_and_answer(ctx, "clear_workflow", {}, approve)

    assert asked
    assert (len(host.graph.nodes) == 0) is approve
    assert result.startswith(NOT_RUN) is not approve


def test_an_auto_approved_destructive_tool_does_not_ask(host):
    ctx = tools(host, auto_approve=True)
    build(host)

    result, asked = call_and_answer(ctx, "clear_workflow", {}, False)

    assert not asked, result
    assert len(host.graph.nodes) == 0


#: A call of every tool that changes or runs the graph, or writes its file, on
#: ``build``'s graph.
CHANGING_CALLS = {
    "add_node": {"node_path": RANGE, "label": "extra"},
    "add_edge": {
        "source": "r",
        "source_port": "range",
        "target": "a",
        "target_port": "x",
    },
    "set_node_input": {"label": "r", "port": "stop", "value": "9"},
    "rename_node": {"old_label": "a", "new_label": "b"},
    "delete_node": {"label": "a"},
    "delete_edge": {
        "source": "r",
        "source_port": "range",
        "target": "a",
        "target_port": "xs",
    },
    "clear_workflow": {},
    "apply_workflow_code": {"code": WORKFLOW_CODE},
    "save_workflow": {"name": "flow"},
    "load_workflow": {"name": "flow"},
    "run_workflow": {},
    "run_node": {"label": "a"},
}


@pytest.mark.parametrize("name", CHANGING_CALLS)
def test_a_tool_call_waits_for_the_host_s_lock(host, name):
    build(host)
    host.save("flow")
    ctx = tools(host, auto_approve=True)
    result = []

    with host.lock:
        worker = threading.Thread(
            target=lambda: result.append(ctx.call(name, CHANGING_CALLS[name]))
        )
        worker.start()
        worker.join(0.2)
        assert not result, f"{name} ran while the host held its lock"
    worker.join(timeout=10)
    assert result and not result[0].startswith("Error"), result


def test_while_the_host_runs_only_the_reading_tools_answer(host, start_run):
    ctx = tools(host, auto_approve=True)
    host.add_node(RANGE, "busy")
    entered, release = threading.Event(), threading.Event()
    node = host.graph.nodes["busy"]
    original = node.func

    def blocking(**kwargs):
        entered.set()
        release.wait(30)
        return original(**kwargs)

    node.func = blocking
    start_run(host, "busy")
    try:
        assert entered.wait(10), "the run never started"
        assert host.is_running

        refused = ctx.call("add_node", {"node_path": RANGE, "label": "r"})
        assert refused.startswith("Error: a node run is in progress"), refused
        assert "r" not in host.graph.nodes
        assert "busy" in ctx.call("list_nodes", {})
        assert not ctx.call("list_edges", {}).startswith("Error")
    finally:
        release.set()
    deadline = time.monotonic() + 10
    while host.is_running and time.monotonic() < deadline:
        time.sleep(0.01)
    assert not host.is_running
    assert "Added" in ctx.call("add_node", {"node_path": RANGE, "label": "r"})
