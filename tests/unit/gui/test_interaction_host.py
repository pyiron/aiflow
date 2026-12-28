"""The GUI answers a node's question through the canvas: the question is shown,
the run's thread waits, and the browser's answer ends the wait.

The widget's job is only to show and to hand the answer back; what is waited
for, checked and released is the host's.
"""

from __future__ import annotations

import threading

import pytest

from aiflow.core.cancellation import GraphCancelled
from aiflow.core.interaction import Request
from aiflow.core.widgets import Checkbox, Slider
from aiflow.gui.interaction_host import GuiInteractionHost


class Screen:
    """Records what the host shows and lets a test act when a question appears."""

    def __init__(self):
        self.shown = []
        self.appeared = threading.Event()
        self.on_show = lambda state: None

    def __call__(self, state):
        self.shown.append(state)
        if state is not None:
            self.appeared.set()
            self.on_show(state)


def _ask_in_thread(host, request):
    result = {}

    def work():
        try:
            result["answer"] = host.ask(request)
        except BaseException as error:
            result["error"] = error

    thread = threading.Thread(target=work)
    thread.start()
    return thread, result


def test_the_question_is_shown_while_waiting_and_cleared_with_the_answer():
    screen = Screen()
    host = GuiInteractionHost(screen, threading.Event())
    thread, result = _ask_in_thread(
        host, Request("Continue?", Checkbox(), {"energy": -3.2}, "ask")
    )
    assert screen.appeared.wait(5)
    state = screen.shown[0]
    assert state["prompt"] == "Continue?"
    assert state["widget"] == {"kind": "checkbox"}
    assert state["payload"] == {"energy": -3.2}
    assert state["node"] == "ask"
    assert host.answer(state["id"], True)
    thread.join(5)
    assert result == {"answer": True}
    assert screen.shown[-1] is None


def test_a_value_the_widget_refuses_is_asked_again_with_the_reason():
    screen = Screen()
    host = GuiInteractionHost(screen, threading.Event())
    thread, result = _ask_in_thread(host, Request("n?", Slider(0, 10), None, "ask"))
    assert screen.appeared.wait(5)
    host.answer(screen.shown[0]["id"], 11)
    # The same question comes back, now saying what was wrong.
    for _ in range(500):
        if len(screen.shown) >= 2:
            break
        threading.Event().wait(0.01)
    again = screen.shown[1]
    assert again["id"] == screen.shown[0]["id"] and "outside" in again["error"]
    host.answer(again["id"], 4)
    thread.join(5)
    assert result == {"answer": 4}


def test_an_answer_to_another_question_is_ignored():
    screen = Screen()
    host = GuiInteractionHost(screen, threading.Event())
    thread, result = _ask_in_thread(host, Request("q", Checkbox(), None, "ask"))
    assert screen.appeared.wait(5)
    assert not host.answer("not-the-id", True)
    assert host.answer(screen.shown[0]["id"], False)
    thread.join(5)
    assert result == {"answer": False}


def test_stopping_the_run_ends_the_wait():
    cancel = threading.Event()
    screen = Screen()
    host = GuiInteractionHost(screen, cancel)
    thread, result = _ask_in_thread(host, Request("q", Checkbox(), None, "ask"))
    assert screen.appeared.wait(5)
    cancel.set()
    thread.join(5)
    assert isinstance(result["error"], GraphCancelled)
    assert screen.shown[-1] is None


def test_a_payload_the_browser_cannot_show_is_shown_as_its_repr():
    screen = Screen()
    host = GuiInteractionHost(screen, threading.Event())
    thread, _ = _ask_in_thread(host, Request("q", Checkbox(), object, "ask"))
    assert screen.appeared.wait(5)
    assert screen.shown[0]["payload"] == repr(object)
    host.answer(screen.shown[0]["id"], True)
    thread.join(5)


@pytest.mark.parametrize("payload", [None, 3, "text", [1, 2], {"a": 1}])
def test_a_payload_the_browser_can_show_is_sent_as_it_is(payload):
    screen = Screen()
    host = GuiInteractionHost(screen, threading.Event())
    thread, _ = _ask_in_thread(host, Request("q", Checkbox(), payload, "ask"))
    assert screen.appeared.wait(5)
    assert screen.shown[0]["payload"] == payload
    host.answer(screen.shown[0]["id"], True)
    thread.join(5)
