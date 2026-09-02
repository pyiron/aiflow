"""Stopping a run from the GUI.

Clicking Run puts the graph on a worker thread so the kernel's IOLoop stays free
to receive the ``stop`` command that ends it — ipykernel dispatches comm
messages from that loop, so a run blocking it would also block its own Stop
button.  These tests pin down the three things that arrangement has to get
right: ``stop`` never waits on the run it is stopping, the graph is not edited
underneath a run in flight, and the button always reverts to Run.
"""

import json
import threading

import pytest

from core import NodeStatus, Workflow

from fixtures.nodes import Add, Mul


# --------------------------------------------------------------------------- #
#  Fixtures                                                                    #
# --------------------------------------------------------------------------- #


@pytest.fixture
def widget(tmp_path):
    """A widget over ``a -> b -> c``, a straight three-node chain."""
    from pyironflow.flow_widget import PyironFlowWidget
    from pyironflow.reactflow import ReactFlowWidget

    wf = Workflow("chain")
    wf.a = Add(x=1, y=2)
    wf.b = Mul(x=wf.a, y=10)
    wf.c = Add(x=wf.b, y=1)

    return PyironFlowWidget(
        workflow_path=str(tmp_path),
        nodes_path="pyiron_nodes",
        wf=wf,
        flow_widget=ReactFlowWidget(),
    )


def run_state(widget) -> dict:
    return json.loads(widget.flow_widget.run_state or "{}")


def join_run(widget, timeout: float = 30.0):
    thread = widget._run_thread
    assert thread is not None, "the run command did not start a worker thread"
    thread.join(timeout)
    assert not thread.is_alive(), "the run did not finish"


def block_node(widget, label: str):
    """Make node *label* wait until the returned event is set.

    Gives the test a run that is genuinely in flight, so ``_run_active``,
    ``stop`` and the edit lock can be exercised against a live worker thread
    rather than a simulated one.
    """
    release = threading.Event()
    entered = threading.Event()
    original = widget.graph.nodes[label].func

    def blocking(**kwargs):
        entered.set()
        release.wait(30)
        return original(**kwargs)

    widget.graph.nodes[label].func = blocking
    return entered, release


# --------------------------------------------------------------------------- #
#  run_state                                                                   #
# --------------------------------------------------------------------------- #


def test_the_traitlet_starts_empty(widget):
    assert run_state(widget) == {}
    assert widget._run_active is False


def test_a_run_announces_itself_and_then_clears(widget):
    entered, release = block_node(widget, "b")

    widget._dispatch_node_command("run", "c")
    assert entered.wait(10), "the run never reached the blocked node"

    # Announced against the node whose Run button was pressed — "c" — not the
    # node currently executing.  That is the button that has to become Stop.
    assert run_state(widget) == {"running": True, "node": "c", "executing": "b", "stopping": False}
    assert widget._run_active is True

    release.set()
    join_run(widget)

    assert run_state(widget) == {"running": False, "node": None, "executing": None, "stopping": False}
    assert widget._run_active is False


def test_the_button_reverts_even_when_the_run_fails(widget):
    widget.graph.nodes["b"].func = lambda **kw: 1 / 0

    widget._dispatch_node_command("run", "c")
    join_run(widget)

    assert run_state(widget) == {"running": False, "node": None, "executing": None, "stopping": False}
    assert any(
        "ZeroDivisionError" in e.get("message", "")
        for e in json.loads(widget.flow_widget.log_data or "[]")
    )


def test_a_second_run_is_refused_while_the_first_is_in_flight(widget):
    entered, release = block_node(widget, "b")

    widget._dispatch_node_command("run", "c")
    assert entered.wait(10)
    first = widget._run_thread

    widget._dispatch_node_command("run", "a")

    assert widget._run_thread is first, "the second run started a new thread"
    assert run_state(widget)["node"] == "c"

    release.set()
    join_run(widget)


# --------------------------------------------------------------------------- #
#  Stopping                                                                    #
# --------------------------------------------------------------------------- #


def test_stop_does_not_wait_for_the_command_lock(widget):
    """The regression this whole feature turns on.

    ``stop`` is answered before ``_cmd_lock`` is taken.  If it queued behind the
    lock it would be delivered only once the run it is ending had finished, and
    the button would do nothing at all.
    """
    entered, release = block_node(widget, "b")
    widget._dispatch_node_command("run", "c")
    assert entered.wait(10)

    holder_has_lock = threading.Event()
    let_holder_go = threading.Event()

    def hold():
        with widget._cmd_lock:
            holder_has_lock.set()
            let_holder_go.wait(30)

    holder = threading.Thread(target=hold, daemon=True)
    holder.start()
    assert holder_has_lock.wait(10)

    returned = threading.Event()

    def stop():
        widget.dispatch_command("stop", "")
        returned.set()

    threading.Thread(target=stop, daemon=True).start()

    assert returned.wait(5), "stop blocked on the command lock"
    assert widget._run_cancel.is_set()

    let_holder_go.set()
    holder.join(10)
    release.set()
    join_run(widget)


def test_stopping_leaves_finished_work_and_cancels_the_rest(widget):
    entered, release = block_node(widget, "b")
    widget._dispatch_node_command("run", "c")
    assert entered.wait(10)

    widget.dispatch_command("stop", "")
    release.set()
    join_run(widget)

    # "b" was already executing and ran to completion; "c" never started.
    assert widget.graph.nodes["a"].last_run_status == NodeStatus.SUCCESS
    assert widget.graph.nodes["b"].last_run_status == NodeStatus.SUCCESS
    assert widget.graph.nodes["c"].last_run_status == NodeStatus.CANCELLED

    statuses = json.loads(widget.flow_widget.node_status or "{}")
    assert statuses["c"] == NodeStatus.CANCELLED

    assert run_state(widget) == {"running": False, "node": None, "executing": None, "stopping": False}


def test_a_stopped_run_is_reported_as_stopped_not_as_an_error(widget):
    entered, release = block_node(widget, "b")
    widget._dispatch_node_command("run", "c")
    assert entered.wait(10)

    widget.dispatch_command("stop", "")
    release.set()
    join_run(widget)

    bundle = json.loads(widget.flow_widget.output_mime or "[]")
    assert bundle, "nothing was written to the Output panel"
    # No traceback and no error flag: the user asked for this.
    assert not bundle[0]["metadata"].get("error")
    assert "stopped" in bundle[0]["data"].lower()
    assert "Traceback" not in bundle[0]["data"]

    levels = {e["level"] for e in json.loads(widget.flow_widget.log_data or "[]")}
    assert "error" not in levels


def test_stopping_when_nothing_runs_just_resets_the_button(widget):
    """Self-healing: if the frontend thinks a run is in flight and it is not,
    Stop is what un-sticks its button."""
    widget._push_run_state(
        running=True, node="c", executing="b", stopping=False
    )

    widget.dispatch_command("stop", "")

    assert run_state(widget) == {"running": False, "node": None, "executing": None, "stopping": False}


def test_a_stopped_run_can_be_started_again(widget):
    entered, release = block_node(widget, "b")
    widget._dispatch_node_command("run", "c")
    assert entered.wait(10)
    widget.dispatch_command("stop", "")
    release.set()
    join_run(widget)

    # The blocking wrapper is gone from the second run's point of view: the
    # event stays set, so it returns immediately.
    widget._dispatch_node_command("run", "c")
    join_run(widget)

    assert widget.graph.nodes["c"].last_run_status == NodeStatus.SUCCESS
    assert run_state(widget) == {"running": False, "node": None, "executing": None, "stopping": False}


# --------------------------------------------------------------------------- #
#  The edit lock                                                               #
# --------------------------------------------------------------------------- #


def test_a_graph_edit_is_refused_while_a_run_is_in_flight(widget):
    entered, release = block_node(widget, "b")
    widget._dispatch_node_command("run", "c")
    assert entered.wait(10)

    before = widget.graph.nodes["a"].inputs.x.value
    widget.dispatch_command(
        "change_node_value", json.dumps({"node": "a", "port": "x", "value": "99"})
    )

    assert widget.graph.nodes["a"].inputs.x.value == before
    assert any(
        e["level"] == "warning" and "running" in e["message"]
        for e in json.loads(widget.flow_widget.log_data or "[]")
    )

    release.set()
    join_run(widget)


def test_reading_commands_still_work_while_a_run_is_in_flight(widget):
    """The whole point of moving the run off the IOLoop.

    If a read-only command were blocked too, the GUI would freeze exactly as it
    did before — and the user would have no way to see what the run is doing.
    """
    entered, release = block_node(widget, "b")
    widget._dispatch_node_command("run", "c")
    assert entered.wait(10)

    widget.dispatch_command("clearLog", "")  # must not raise, must not be refused
    assert json.loads(widget.flow_widget.log_data or "[]") == []

    release.set()
    join_run(widget)


def test_the_blocked_set_covers_the_prefix_commands():
    from pyironflow.flow_widget import _is_blocked_during_run

    assert _is_blocked_during_run("add_node")
    assert _is_blocked_during_run("toggle_reserved_port:store")
    assert _is_blocked_during_run("add_portlist_port:values")
    # Read-only commands are deliberately absent.
    assert not _is_blocked_during_run("clearLog")
    assert not _is_blocked_during_run("source")
    assert not _is_blocked_during_run("updateSettings")


# --------------------------------------------------------------------------- #
#  The AI assistant                                                            #
# --------------------------------------------------------------------------- #


def test_an_assistant_tool_call_is_refused_while_a_run_is_in_flight(widget):
    """``GraphToolContext`` takes ``_cmd_lock`` directly, bypassing
    ``dispatch_command`` — so it needs a guard of its own."""
    from pyiron_ai.graph_tools import GraphToolContext

    entered, release = block_node(widget, "b")
    widget._dispatch_node_command("run", "c")
    assert entered.wait(10)

    ctx = GraphToolContext(widget, auto_approve=True)

    answer = ctx.call("delete_node", {"label": "a"})
    assert answer.startswith("Error:")
    assert "Stop" in answer
    assert "a" in widget.graph.nodes

    # Reading is still allowed — the assistant can describe what is running.
    assert not ctx.call("list_nodes").startswith("Error:")

    release.set()
    join_run(widget)


def test_pressing_stop_is_acknowledged_before_anything_stops(widget):
    """The button has to change the moment the request lands.

    A node already executing runs to completion, so for a single long node
    nothing else on the canvas moves for minutes.  Without this flag a Stop that
    arrived and one whose message never got through look identical.
    """
    entered, release = block_node(widget, "b")
    widget._dispatch_node_command("run", "c")
    assert entered.wait(10)

    widget.dispatch_command("stop", "")

    # "b" is still running — nothing has stopped yet — but the request is
    # already visible to the frontend.
    assert widget._run_active is True
    assert run_state(widget) == {"running": True, "node": "c", "executing": "b", "stopping": True}

    release.set()
    join_run(widget)

    assert run_state(widget) == {"running": False, "node": None, "executing": None, "stopping": False}


def test_stop_is_offered_on_the_node_that_is_executing(widget):
    """Run was pressed on "c", but "b" is what is actually working.

    Putting Stop on "c" points at a node that may sit idle for the whole run;
    the frontend reads ``executing`` and moves the button there.
    """
    entered, release = block_node(widget, "b")
    widget._dispatch_node_command("run", "c")
    assert entered.wait(10)

    state = run_state(widget)
    assert state["node"] == "c"
    assert state["executing"] == "b"

    release.set()
    join_run(widget)

    assert run_state(widget)["executing"] is None


# --------------------------------------------------------------------------- #
#  "Run isolated" — the toggle that replaces wiring a ForkExecutor             #
# --------------------------------------------------------------------------- #


def test_the_toggle_flips_the_flag_the_engine_reads(widget):
    """No port, no edge, no extra node — just the attribute ``execute`` looks at.

    Making a node stoppable used to cost three GUI actions; this is the whole
    replacement for them.
    """
    assert widget.graph.nodes["b"].isolate is False

    widget.dispatch_command("toggle_isolate", "b")
    assert widget.graph.nodes["b"].isolate is True

    widget.dispatch_command("toggle_isolate", "b")
    assert widget.graph.nodes["b"].isolate is False


def test_the_toggle_reaches_the_frontend(widget):
    widget.dispatch_command("toggle_isolate", "b")

    nodes = json.loads(widget.flow_widget.mydata)["nodes"]
    by_label = {n["data"]["label"]: n["data"] for n in nodes}
    assert by_label["b"]["isolate"] is True
    assert by_label["a"]["isolate"] is False


def test_the_toggle_is_refused_while_a_run_is_in_flight(widget):
    """Isolation is decided when the node starts, so flipping it mid-run would
    show the user a state the run is not honouring."""
    from pyironflow.flow_widget import _is_blocked_during_run

    assert _is_blocked_during_run("toggle_isolate")

    entered, release = block_node(widget, "b")
    widget._dispatch_node_command("run", "c")
    assert entered.wait(10)

    widget.dispatch_command("toggle_isolate", "c")
    assert widget.graph.nodes["c"].isolate is False

    release.set()
    join_run(widget)


def test_a_group_says_why_it_cannot_be_isolated(tmp_path):
    """Stop already reaches a group between its children, and forking the whole
    subgraph would take the database handle with it."""
    from pyironflow.flow_widget import PyironFlowWidget
    from pyironflow.reactflow import ReactFlowWidget

    from fixtures.nodes import AddGroup

    wf = Workflow("grouped")
    wf.g = AddGroup(x=1, y=2)
    widget = PyironFlowWidget(
        workflow_path=str(tmp_path),
        nodes_path="pyiron_nodes",
        wf=wf,
        flow_widget=ReactFlowWidget(),
    )

    widget.dispatch_command("toggle_isolate", "g")

    log = json.loads(widget.flow_widget.log_data or "[]")
    assert any("group" in entry["message"] for entry in log)
