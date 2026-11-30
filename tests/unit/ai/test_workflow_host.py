"""``WorkflowHost``, the assistant's host without Jupyter."""

import threading

import pytest

from aiflow.ai.headless import WorkflowHost
from contracts.assistant_host import *  # noqa: F403  (the suite, run on this host)


@pytest.fixture
def make_host():
    # The question stays open for the suite to answer.
    return lambda directory: WorkflowHost(
        workflow_dir=directory, request_confirmation=lambda request: None
    )


@pytest.fixture
def start_run():
    """Run the graph on a thread, as a script calling ``host.run()`` would."""
    threads = []

    def start(host, label):
        thread = threading.Thread(target=host.run, daemon=True)
        thread.start()
        threads.append(thread)

    yield start
    for thread in threads:
        thread.join(timeout=10)


def test_is_running_only_while_a_run_is_in_progress(tmp_path):
    from aiflow.core import as_function_node

    seen = []
    host = WorkflowHost(workflow_dir=tmp_path)

    @as_function_node("out")
    def Probe(x: int = 1):
        seen.append(host.is_running)
        out = x
        return out

    probe = Probe()
    probe.label = "p"
    host.graph.add_node(probe)
    assert not host.is_running
    host.run()
    assert seen == [True]
    assert not host.is_running


def test_destructive_calls_are_declined_unless_the_host_is_given_a_handler(tmp_path):
    from aiflow.ai.graph_tools import PendingConfirmation

    request = PendingConfirmation(id="1", tool="clear_workflow", args={})
    WorkflowHost(workflow_dir=tmp_path).request_confirmation(request)
    assert request.event.is_set()
    assert not request.approved

    asked = []
    host = WorkflowHost(workflow_dir=tmp_path, request_confirmation=asked.append)
    request = PendingConfirmation(id="2", tool="clear_workflow", args={})
    host.request_confirmation(request)
    assert asked == [request]
    assert not request.event.is_set()


def test_messages_go_to_the_given_handler_else_to_the_log(tmp_path, caplog):
    said = []
    host = WorkflowHost(
        workflow_dir=tmp_path, emit=lambda role, text, **meta: said.append((role, meta))
    )
    host.emit("tool", "hi", tool="add_node")
    assert said == [("tool", {"tool": "add_node"})]

    caplog.set_level("INFO")
    WorkflowHost(workflow_dir=tmp_path).emit("assistant", "hello")
    assert "hello" in caplog.text
