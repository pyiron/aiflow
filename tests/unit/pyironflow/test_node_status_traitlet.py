"""The GUI side of node run status.

The canvas learns what each node is doing from two places: the ``node_status``
traitlet, pushed incrementally while a run is in flight, and the ``status`` field
inside a full ``mydata`` payload.  These tests pin down that both agree, that a
run populates them, and that editing a node clears its badge and every badge
downstream of it — but not the ones upstream, which are still valid.
"""

import json

import pytest

from core import NodeStatus, Workflow

from fixtures.nodes import Add, Mul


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


def run_and_wait(widget, label: str, timeout: float = 30.0):
    """Dispatch a run and block until its worker thread has finished.

    The GUI executes a graph off the kernel's IOLoop so that a ``stop`` command
    can still reach Python while it runs; these tests want the settled result,
    so they join the thread.  ``_run_on_main_thread`` has no kernel to hand the
    result rendering to here, and falls back to calling it inline — so once the
    thread is done, everything is done.
    """
    widget._dispatch_node_command("run", label)
    thread = widget._run_thread
    assert thread is not None, "the run command did not start a worker thread"
    thread.join(timeout)
    assert not thread.is_alive(), f"run of '{label}' did not finish in {timeout}s"


def status_map(widget) -> dict:
    return json.loads(widget.flow_widget.node_status or "{}")


# --------------------------------------------------------------------------- #
#  Running                                                                     #
# --------------------------------------------------------------------------- #


def test_the_traitlet_starts_empty(widget):
    assert status_map(widget) == {}


def test_running_a_node_publishes_the_whole_chain_as_successful(widget):
    run_and_wait(widget, "c")

    assert status_map(widget) == {
        "a": NodeStatus.SUCCESS,
        "b": NodeStatus.SUCCESS,
        "c": NodeStatus.SUCCESS,
    }


def test_a_failing_run_publishes_where_it_broke(widget):
    widget.graph.nodes["b"].func = lambda **kw: 1 / 0

    # The command handler logs the traceback rather than re-raising, so the
    # status map is the only place the failure is visible on the canvas.
    run_and_wait(widget, "c")

    published = status_map(widget)
    assert published["a"] == NodeStatus.SUCCESS
    assert published["b"] == NodeStatus.FAILED
    # "c" never got past Queued — it was waiting on "b".
    assert published["c"] == NodeStatus.QUEUED


def test_a_rerun_clears_the_previous_badges_first(widget):
    run_and_wait(widget, "c")
    widget.graph.nodes["b"].func = lambda **kw: 1 / 0
    run_and_wait(widget, "c")

    assert status_map(widget)["b"] == NodeStatus.FAILED


# --------------------------------------------------------------------------- #
#  Invalidation                                                                #
# --------------------------------------------------------------------------- #


def test_editing_a_node_clears_it_and_everything_downstream(widget):
    run_and_wait(widget, "c")

    widget._dispatch_command(
        "change_node_value",
        json.dumps({"label": "b", "handle": "y", "value": "99"}),
    )

    # "a" is upstream of the edit, so its result is still valid.
    assert status_map(widget) == {"a": NodeStatus.SUCCESS}
    assert widget.graph.nodes["a"].last_run_status == NodeStatus.SUCCESS
    assert widget.graph.nodes["b"].last_run_status == NodeStatus.NOT_RUN
    assert widget.graph.nodes["c"].last_run_status == NodeStatus.NOT_RUN


def test_editing_the_first_node_clears_all_of_them(widget):
    run_and_wait(widget, "c")

    widget._dispatch_command(
        "change_node_value",
        json.dumps({"label": "a", "handle": "x", "value": "5"}),
    )

    assert status_map(widget) == {}


def test_deleting_an_edge_clears_its_target_downstream(widget):
    run_and_wait(widget, "c")

    widget._dispatch_command("delete_edge", "a/result > b/x")

    assert status_map(widget) == {"a": NodeStatus.SUCCESS}


# --------------------------------------------------------------------------- #
#  Consistency between the two channels                                        #
# --------------------------------------------------------------------------- #


def test_gui_data_carries_the_status(widget):
    from pyironflow.gui_utilities import gui_data

    run_and_wait(widget, "c")

    assert gui_data(widget.graph.nodes["c"]).status == NodeStatus.SUCCESS


def test_a_full_refresh_rebuilds_the_map_from_the_graph(widget):
    run_and_wait(widget, "c")

    # Simulate the two channels drifting apart, then push a full refresh.
    widget._node_status = {"a": NodeStatus.FAILED, "ghost": NodeStatus.RUNNING}
    widget._sync_node_status()

    assert status_map(widget) == {
        "a": NodeStatus.SUCCESS,
        "b": NodeStatus.SUCCESS,
        "c": NodeStatus.SUCCESS,
    }


# --------------------------------------------------------------------------- #
#  Group nodes                                                                 #
# --------------------------------------------------------------------------- #


def test_the_children_of_an_expanded_group_get_their_own_badges(tmp_path):
    """Expanding a group hoists its children onto the canvas under their own
    labels, so each of them must appear in the status map."""
    from fixtures.nodes import MulAddGroup
    from pyironflow.flow_widget import PyironFlowWidget
    from pyironflow.reactflow import ReactFlowWidget

    wf = Workflow("grouped")
    wf.grp = MulAddGroup(x=2, y=3, z=4)

    w = PyironFlowWidget(
        workflow_path=str(tmp_path),
        nodes_path="pyiron_nodes",
        wf=wf,
        flow_widget=ReactFlowWidget(),
    )
    w.graph.expand("grp")
    run_and_wait(w, "grp")

    published = status_map(w)
    assert published["grp"] == NodeStatus.SUCCESS
    assert published["mul"] == NodeStatus.SUCCESS
    assert published["add"] == NodeStatus.SUCCESS

    # The canvas keys nodes by bare label, so the map lines up with what a full
    # mydata push would say about the very same objects.
    w._sync_node_status()
    assert status_map(w) == published
