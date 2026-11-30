"""Running a workflow in one tab while another tab's workflow is still going.

Every tab writes into the *same* ``ReactFlowWidget``: one widget is shared by
all of them, and switching tabs is nothing but re-pushing the new tab's graph
into it.  The run machinery was already per tab — its own worker thread, its
own cancel event — so a second run would start; what it did not survive was
those shared channels.  A background run overwrote the canvas in front of the
user, cleared its node badges, un-stuck its Run/Stop button the moment the
*other* workflow finished, and spliced its log into one belonging to a
workflow that had nothing to do with it.

``_TAB_TRAITS`` is the fix: each widget records its own value and only writes
through while it is the tab being shown.  These tests pin down what that has to
buy — two runs genuinely in flight at once, neither visible in the other's
panels, each one intact on switching back — and what closing a busy tab does.
"""

import json
import pathlib
import threading

import pytest

from aiflow.core import Graph, Workflow, as_function_node
from aiflow.database.settings import DatabaseSettings
from aiflow.gui.gui import PyironFlow
from fixtures.nodes import Add, Mul

# --------------------------------------------------------------------------- #
#  A two-tab GUI without the Jupyter stack                                     #
# --------------------------------------------------------------------------- #


class FakeGUI:
    """Stands in for :class:`~aiflow.gui.gui.PyironFlow`.

    Borrows the real tab-management methods rather than reimplementing them —
    they are what is under test — but builds no ipywidgets ``VBox`` and reads
    no settings file, so the test needs neither a kernel nor the user's
    configuration.
    """

    # The methods under test, straight off the real class.
    _active_widget = PyironFlow._active_widget
    switch_tab = PyironFlow.switch_tab
    delete_tab = PyironFlow.delete_tab
    _delete_tab_at_index = PyironFlow._delete_tab_at_index
    _stop_run_for_close = PyironFlow._stop_run_for_close
    _broadcast_app_state = PyironFlow._broadcast_app_state

    database_config = DatabaseSettings()
    recording_enabled = True
    force_module_reload = False

    def __init__(self, widgets):
        self.wf_widgets = list(widgets)
        self.active_tab_index = 0
        self.graph = self.wf_widgets[0].graph
        for w in self.wf_widgets:
            w.main_widget = self

    def _update_vbox(self):
        """The real one swaps the active tab's ipywidgets.Output into a VBox."""


@pytest.fixture
def gui(tmp_path):
    """Two tabs over ``a -> b -> c``, sharing one ReactFlowWidget as the GUI does."""
    from aiflow.gui.flow_widget import PyironFlowWidget
    from aiflow.gui.reactflow import ReactFlowWidget

    shared = ReactFlowWidget()
    widgets = []
    for label in ("first", "second"):
        wf = Workflow(label)
        wf.a = Add(x=1, y=2)
        wf.b = Mul(x=wf.a, y=10)
        wf.c = Add(x=wf.b, y=1)
        widgets.append(
            PyironFlowWidget(
                workflow_path=str(tmp_path),
                nodes_path="pyiron_nodes",
                wf=wf,
                flow_widget=shared,
            )
        )
    return FakeGUI(widgets)


def block_node(widget, label):
    """Make node *label* wait until the returned event is set.

    Copied in spirit from test_run_stop.py: a run that is genuinely in flight
    beats a simulated one, and here two of them have to overlap.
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


def shared(gui, name):
    """What the frontend currently sees on channel *name*."""
    return getattr(gui.wf_widgets[0].flow_widget, name)


def run_state(widget):
    return json.loads(widget._tab_trait("run_state") or "{}")


def log_messages(raw):
    return [e.get("message", "") for e in json.loads(raw or "[]")]


# --------------------------------------------------------------------------- #
#  Two runs at once                                                            #
# --------------------------------------------------------------------------- #


def test_a_second_tab_runs_while_the_first_is_still_going(gui):
    """The headline: start one, switch away, start another."""
    first, second = gui.wf_widgets
    entered_first, release_first = block_node(first, "b")
    entered_second, release_second = block_node(second, "b")

    first._dispatch_node_command("run", "c")
    assert entered_first.wait(10), "the first run never reached its node"

    gui.switch_tab(1)
    second._dispatch_node_command("run", "c")
    assert entered_second.wait(10), "the second run never started"

    assert first._run_active and second._run_active, "only one run is in flight"

    release_first.set()
    release_second.set()
    first._run_thread.join(30)
    second._run_thread.join(30)
    assert not first._run_active and not second._run_active


def test_a_background_run_leaves_the_front_tabs_channels_alone(gui):
    """The reason the second run used to be unusable."""
    first, second = gui.wf_widgets
    entered, release = block_node(first, "b")

    first._dispatch_node_command("run", "c")
    assert entered.wait(10)

    gui.switch_tab(1)
    front_canvas = shared(gui, "mydata")
    assert json.loads(front_canvas)["nodes"], "the second tab's canvas is empty"

    # The run in tab one carries on reporting — into its own cache only.
    release.set()
    first._run_thread.join(30)

    assert shared(gui, "mydata") == front_canvas, "the finished run redrew the canvas"
    assert json.loads(shared(gui, "run_state") or "{}").get("running") is not True
    assert not log_messages(shared(gui, "log_data")), "its log reached the other tab"
    # ...and all of it is there, in the tab it belongs to.
    assert any("completed in" in m for m in log_messages(first._tab_trait("log_data")))


def test_switching_back_restores_the_run_in_progress(gui):
    """A tab you return to has to still show its own run."""
    first, second = gui.wf_widgets
    entered, release = block_node(first, "b")

    first._dispatch_node_command("run", "c")
    assert entered.wait(10)

    gui.switch_tab(1)
    assert json.loads(shared(gui, "run_state") or "{}").get("running") is not True

    gui.switch_tab(0)
    restored = json.loads(shared(gui, "run_state") or "{}")
    assert restored["running"] is True
    assert restored["node"] == "c"
    assert json.loads(shared(gui, "mydata"))["nodes"], "its canvas came back empty"

    release.set()
    first._run_thread.join(30)


def test_each_tab_keeps_its_own_log(gui):
    first, second = gui.wf_widgets

    first._add_log_entry("info", "something from the first tab")
    second._add_log_entry("info", "something from the second tab")

    assert log_messages(first._tab_trait("log_data")) == [
        "something from the first tab"
    ]
    assert log_messages(second._tab_trait("log_data")) == [
        "something from the second tab"
    ]
    # Only the front tab's reaches the panel.
    assert log_messages(shared(gui, "log_data")) == ["something from the first tab"]


# --------------------------------------------------------------------------- #
#  Saying so in the tab bar                                                    #
# --------------------------------------------------------------------------- #


def test_the_tab_bar_marks_the_tab_that_is_running(gui):
    """Switched away from, a run is otherwise invisible."""
    first, second = gui.wf_widgets
    entered, release = block_node(first, "b")

    first._dispatch_node_command("run", "c")
    assert entered.wait(10)

    gui.switch_tab(1)
    tabs = json.loads(shared(gui, "app_state"))["tabs"]
    assert tabs[0]["running"] is True
    assert tabs[0]["queued"] is False
    assert tabs[1]["running"] is False

    release.set()
    first._run_thread.join(30)

    second._push_app_state()
    assert json.loads(shared(gui, "app_state"))["tabs"][0]["running"] is False


def test_a_background_push_does_not_restate_the_front_tabs_save_target(gui):
    """``app_state`` describes every tab, but ``saveRoot`` describes one."""
    first, second = gui.wf_widgets
    first._save_root = pathlib.Path("/tmp/somewhere-else")

    gui.switch_tab(1)
    first._push_app_state()

    state = json.loads(shared(gui, "app_state"))
    assert state["saveRoot"] != "/tmp/somewhere-else"
    assert len(state["tabs"]) == 2, "the background push lost the other tabs"


# --------------------------------------------------------------------------- #
#  Closing a tab that is busy                                                  #
# --------------------------------------------------------------------------- #


def test_closing_a_tab_stops_its_local_run(gui):
    first, second = gui.wf_widgets
    entered, release = block_node(first, "b")

    first._dispatch_node_command("run", "c")
    assert entered.wait(10)

    gui.delete_tab(0)

    assert first._run_cancel.is_set(), "the run was left going with no tab"
    from aiflow.core.cancellation import is_detached

    assert not is_detached(first._run_cancel), "a local run must not be detached"
    # Reported where it can still be read: the tab that survives.
    assert any(
        "stopping its run" in m.lower()
        for m in log_messages(second._tab_trait("log_data"))
    )

    release.set()
    first._run_thread.join(30)


def test_closing_a_tab_waiting_on_a_queue_lets_the_job_run_on(gui):
    """Tidying up a tab must not cancel somebody's cluster allocation."""
    from concurrent.futures import ThreadPoolExecutor

    from aiflow.core.cancellation import is_detached

    first, second = gui.wf_widgets
    entered, release = block_node(first, "b")
    # Node "b" is handed to an executor, the way the toolbar's reserved-port
    # button wires one up.  A thread pool stands in for a cluster executor:
    # what matters here is that the run is waiting on work it did not start
    # itself, which is the state closing the tab has to leave alone.
    pool = ThreadPoolExecutor(max_workers=1)
    first._cmd_toggle_reserved_port("toggle_reserved_port:executor", "b")
    first.graph.nodes["b"].inputs.ports["executor"].value = pool

    try:
        first._dispatch_node_command("run", "c")
        assert entered.wait(10)
        assert first._run_on_queue() is True, "the run is not seen as queue-backed"
        assert json.loads(shared(gui, "app_state"))["tabs"][0]["queued"] is True

        gui.delete_tab(0)

        assert first._run_cancel.is_set()
        assert is_detached(first._run_cancel), (
            "the queued job was cancelled with the tab"
        )
        assert any(
            "left running" in m for m in log_messages(second._tab_trait("log_data"))
        )
    finally:
        release.set()
        first._run_thread.join(30)
        pool.shutdown(wait=True)


def test_a_worker_outliving_its_tab_writes_nowhere(gui):
    """The thread cannot be killed, so it must simply have no audience."""
    first, second = gui.wf_widgets
    entered, release = block_node(first, "b")

    first._dispatch_node_command("run", "c")
    assert entered.wait(10)

    gui.delete_tab(0)
    front_canvas = shared(gui, "mydata")

    first._add_log_entry("error", "from a tab that no longer exists")
    first.update_gui(export_data=True, sleep_time=0)

    assert first.is_front is False
    assert shared(gui, "mydata") == front_canvas
    assert "no longer exists" not in shared(gui, "log_data")

    release.set()
    first._run_thread.join(30)


# --------------------------------------------------------------------------- #
#  A node that returns a graph                                                 #
# --------------------------------------------------------------------------- #


@as_function_node("graph")
def UpstreamOf(workflow_name: str | None = None) -> Graph:
    """Returns a graph the way ``aiflow.database.nodes.GetUpstreamGraph`` does:
    ``workflow_name`` names the tab it belongs in."""
    graph = Graph("returned")
    graph.add_node(Mul(label="returned_mul"))
    return graph


@pytest.mark.parametrize(
    "workflow_name, tab",
    [("second", "second"), ("third", "new tab 'third'"), (None, "new tab None")],
)
def test_a_returned_graph_goes_to_the_tab_its_node_s_workflow_name_names(
    gui, workflow_name, tab
):
    """Into the open tab of that name; into a new tab of that name if none is
    open; into a new unnamed tab without one."""
    first, second = gui.wf_widgets
    opened = []
    first._open_graph_in_new_tab = lambda graph, label=None: opened.append(
        (label, list(graph.nodes))
    )
    first.graph.add_node(UpstreamOf(workflow_name=workflow_name, label="up"))

    first._dispatch_node_command("run", "up")
    first._run_thread.join(30)

    if tab == "second":
        assert opened == []
        assert "returned_mul" in second.graph.nodes
    else:
        assert opened == [(workflow_name, ["returned_mul"])]
        assert "returned_mul" not in second.graph.nodes


def test_the_database_s_upstream_graph_node_has_the_input_the_gui_reads():
    """The routing above keys on the ``workflow_name`` input of the node that
    returned the graph; ``GetUpstreamGraph`` is the node that has one."""
    pytest.importorskip("sqlalchemy")
    from aiflow.database.nodes import GetUpstreamGraph

    assert "workflow_name" in GetUpstreamGraph().inputs
