"""Reporting a run that ended by putting work in the queue.

A non-modal submission ends the run early on purpose: the node is out on the
cluster and nothing downstream of it has a result yet.  The Output panel must
say so — with the job id and what is still to come — instead of rendering the
empty ports of nodes that never ran, and none of it may look like an error,
because nothing went wrong.
"""

import json

import pytest

from core import NodeStatus, Workflow
from core.remote_cache import NodeSubmitted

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


def join_run(widget, timeout: float = 30.0):
    thread = widget._run_thread
    assert thread is not None, "the run command did not start a worker thread"
    thread.join(timeout)
    assert not thread.is_alive(), "the run did not finish"


def submit_node(widget, label: str, queue_id=22884091):
    """Make node *label* behave like a non-modal submission to the queue.

    Raising from the node function is exactly what ``run_on_executor`` does
    once it has handed the task to executorlib, so the GUI sees the real
    signal without a cluster behind it.
    """
    node = widget.graph.nodes[label]

    def submitted(**kwargs):
        raise NodeSubmitted(
            label=label,
            node_hash="deadbeef",
            cache_directory="/tmp/cache",
            queue_id=queue_id,
        )

    node.func = submitted


def run_state(widget) -> dict:
    return json.loads(widget.flow_widget.run_state or "{}")


def test_a_submitted_run_names_the_job_instead_of_showing_results(widget):
    submit_node(widget, "b")

    widget._dispatch_node_command("run", "c")
    join_run(widget)

    bundle = json.loads(widget.flow_widget.output_mime or "[]")
    assert bundle, "nothing was written to the Output panel"
    data = bundle[0]["data"]
    assert not bundle[0]["metadata"].get("error")
    assert data.startswith("⏳")
    assert "22884091" in data
    assert "'b'" in data
    # The node behind it has no result yet and must be named as such, not
    # rendered as an empty output.
    assert "'c'" in data
    assert "Recover" in data
    assert "Traceback" not in data


def test_a_submitted_run_is_not_logged_as_an_error(widget):
    submit_node(widget, "b")

    widget._dispatch_node_command("run", "c")
    join_run(widget)

    entries = json.loads(widget.flow_widget.log_data or "[]")
    assert "error" not in {e["level"] for e in entries}
    assert any("22884091" in e.get("message", "") for e in entries)


def test_the_button_reverts_and_the_statuses_are_honest(widget):
    submit_node(widget, "b")

    widget._dispatch_node_command("run", "c")
    join_run(widget)

    assert run_state(widget) == {
        "running": False,
        "node": None,
        "executing": None,
        "stopping": False,
    }
    assert widget.graph.nodes["a"].last_run_status == NodeStatus.SUCCESS
    assert widget.graph.nodes["b"].last_run_status == NodeStatus.SUBMITTED
    assert widget.graph.nodes["c"].last_run_status == NodeStatus.NOT_RUN


def test_an_ordinary_run_still_shows_its_result(widget):
    """The submitted branch must not shadow the normal one."""
    widget._dispatch_node_command("run", "c")
    join_run(widget)

    bundle = json.loads(widget.flow_widget.output_mime or "[]")
    assert not any(entry["data"].startswith("⏳") for entry in bundle)
    assert widget.graph.nodes["c"].last_run_status == NodeStatus.SUCCESS
