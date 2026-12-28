"""An interactive node run from the canvas: the question appears in
``run_state``, the run waits, the browser's answer command ends the wait, and
Stop ends it without one."""

from __future__ import annotations

import json
import threading

import pytest

from aiflow.core import NodeStatus, Workflow
from aiflow.core.stdlib import Confirm, IntSlider
from aiflow.gui.flow_widget import PyironFlowWidget
from aiflow.gui.reactflow import ReactFlowWidget


@pytest.fixture
def widget(tmp_path):
    wf = Workflow("w")
    wf.ask = Confirm(prompt="Continue?", value=-3.2)
    return PyironFlowWidget(
        workflow_path=str(tmp_path), wf=wf, flow_widget=ReactFlowWidget()
    )


ASKING_WORKFLOW = """
from aiflow.core import Workflow
from aiflow.core.stdlib import Confirm

wf = Workflow("asks")
wf.ask = Confirm(prompt="Continue?", value=-3.2)
"""


def _output_text(widget) -> str:
    return "".join(
        part.get("data", "") for part in json.loads(widget.flow_widget.output_mime)
    )


def _interaction(widget):
    return json.loads(widget.flow_widget.run_state or "{}").get("interaction")


def _wait_for_question(widget):
    for _ in range(500):
        question = _interaction(widget)
        if question:
            return question
        threading.Event().wait(0.01)
    raise AssertionError("the node never asked")


def test_a_run_waits_for_the_answer_given_on_the_canvas(widget):
    widget._dispatch_node_command("run", "ask")
    question = _wait_for_question(widget)
    assert question["prompt"] == "Continue?"
    assert question["payload"] == -3.2
    assert question["widget"] == {"kind": "checkbox"}
    assert widget.graph.nodes["ask"].last_run_status == NodeStatus.WAITING_FOR_INPUT

    widget.dispatch_command(
        "answer_interaction", json.dumps({"id": question["id"], "value": True})
    )
    widget._run_thread.join(10)
    assert not widget._run_thread.is_alive()
    assert widget.graph.nodes["ask"].outputs.go.value is True
    assert _interaction(widget) is None


def test_stop_ends_the_wait_and_the_question_goes_away(widget):
    widget._dispatch_node_command("run", "ask")
    _wait_for_question(widget)
    widget.dispatch_command("stop", "")
    widget._run_thread.join(10)
    assert not widget._run_thread.is_alive()
    assert _interaction(widget) is None
    assert widget.graph.nodes["ask"].last_run_status != NodeStatus.WAITING_FOR_INPUT


@pytest.mark.parametrize("answer", [True, False])
def test_running_the_workflow_code_asks_on_the_canvas_too(widget, answer):
    """Every way the canvas runs a graph shows the question and waits for the
    answer: this one is the Run button of the Flow panel, which runs the whole
    code, not one node."""
    widget.dispatch_command(
        "runWorkflowCode", json.dumps({"code": ASKING_WORKFLOW, "mode": "graph"})
    )
    question = _wait_for_question(widget)
    assert question["prompt"] == "Continue?"
    assert question["payload"] == -3.2

    widget.dispatch_command(
        "answer_interaction", json.dumps({"id": question["id"], "value": answer})
    )
    widget._run_thread.join(10)
    assert not widget._run_thread.is_alive()
    assert _interaction(widget) is None
    assert f"'go': {answer}" in _output_text(widget)
    assert not json.loads(widget.flow_widget.run_state)["running"]


def test_stop_ends_a_question_asked_by_the_workflow_code(widget):
    widget.dispatch_command(
        "runWorkflowCode", json.dumps({"code": ASKING_WORKFLOW, "mode": "graph"})
    )
    _wait_for_question(widget)
    widget.dispatch_command("stop", "")
    widget._run_thread.join(10)
    assert not widget._run_thread.is_alive()
    assert _interaction(widget) is None
    assert "stopped" in _output_text(widget)


def test_script_mode_says_it_cannot_ask_instead_of_hanging(widget):
    """A script runs on the kernel's own thread, where an answer from the
    browser could never be delivered: the node fails with a message."""
    widget.dispatch_command(
        "runWorkflowCode",
        json.dumps({"code": ASKING_WORKFLOW + "wf.run()\n", "mode": "script"}),
    )
    assert "cannot ask" in _output_text(widget)


def test_an_answer_when_nobody_asks_is_logged_not_raised(widget):
    widget.dispatch_command(
        "answer_interaction", json.dumps({"id": "stale", "value": True})
    )


def test_changing_the_limit_a_slider_names_sends_the_node_again(tmp_path):
    wf = Workflow("w")
    wf.s = IntSlider(value=5)
    widget = PyironFlowWidget(
        workflow_path=str(tmp_path), wf=wf, flow_widget=ReactFlowWidget()
    )

    def slider_max():
        nodes = json.loads(widget.flow_widget.mydata)["nodes"]
        data = next(n["data"] for n in nodes if n["id"] == "s")
        return dict(zip(data["target_labels"], data["target_widgets"]))["value"]["max"]

    widget.update_gui()
    assert slider_max() == 100
    widget.dispatch_command(
        "change_node_value",
        json.dumps({"label": "s", "handle": "maximum", "value": 20}),
    )
    assert slider_max() == 20
