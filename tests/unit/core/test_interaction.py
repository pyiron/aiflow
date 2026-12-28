"""An interactive node asks the user while the workflow runs.

The answer is a value the node returns: it is not restored from a store, and
what is downstream of it is keyed by it (``test_nondeterministic_nodes``).
"""

import concurrent.futures
import sys
import threading

import pytest

from aiflow.core import FileStore, Workflow
from aiflow.core.interaction import (
    InteractionUnavailable,
    Request,
    ask,
    use_host,
)
from aiflow.core.node import NodeStatus, as_function_node
from aiflow.core.widgets import Checkbox

SEEN: dict = {}


@pytest.fixture(autouse=True)
def _reset():
    SEEN.clear()


class ScriptedHost:
    def __init__(self, *answers):
        self.answers = list(answers)
        self.requests: list[Request] = []
        self.status_while_asking = []
        self.wf = None

    def ask(self, request):
        self.requests.append(request)
        if self.wf is not None:
            node = self.wf._graph.nodes[request.node]
            self.status_while_asking.append(node.last_run_status)
        return self.answers.pop(0)


@as_function_node("go", interactive=True)
def Continue(energy: float = 0.0) -> bool:
    SEEN["thread"] = threading.get_ident()
    go = ask("Continue?", Checkbox(), payload=energy)
    return go


@as_function_node("result")
def Tripled(x: float = 0.0) -> float:
    result = x * 3
    return result


def _workflow(tmp_path):
    wf = Workflow("w", store=FileStore(tmp_path))
    wf.energy = Tripled(x=1.0)
    wf.ask = Continue(energy=wf.energy.outputs.result)
    return wf


def test_the_host_answers_a_question_that_shows_the_upstream_value(tmp_path):
    host = ScriptedHost(True)
    with use_host(host):
        out = _workflow(tmp_path).run()
    assert out["ask"]["go"] is True
    (request,) = host.requests
    assert (request.prompt, request.payload, request.node) == ("Continue?", 3.0, "ask")


def test_a_node_waiting_for_an_answer_shows_as_waiting_and_then_as_run(tmp_path):
    host = ScriptedHost(False)
    wf = _workflow(tmp_path)
    host.wf = wf
    with use_host(host):
        wf.run()
    assert host.status_while_asking == [NodeStatus.WAITING_FOR_INPUT]
    assert wf._graph.nodes["ask"].last_run_status == NodeStatus.SUCCESS


def test_an_interactive_node_runs_on_the_thread_of_the_run_even_with_an_executor(
    tmp_path,
):
    with use_host(ScriptedHost(True)):
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
            _workflow(tmp_path).run(executor=pool)
    assert SEEN["thread"] == threading.get_ident()


def test_asking_without_a_host_or_a_console_fails_naming_the_question():
    with pytest.raises(InteractionUnavailable, match="Continue"):
        ask("Continue?")


def test_a_failed_question_leaves_the_workflow_failed_not_hung(tmp_path):
    with pytest.raises(InteractionUnavailable):
        _workflow(tmp_path).run()


def test_asking_without_a_host_asks_on_the_terminal_until_the_answer_is_valid(
    monkeypatch,
):
    class Terminal:
        def isatty(self):
            return True

    typed = iter(["maybe", "yes"])
    monkeypatch.setattr(sys, "stdin", Terminal())
    monkeypatch.setattr("builtins.input", lambda prompt: next(typed))
    assert ask("Go on?", Checkbox()) is True
