"""``aiflow.core.stdlib.inputs``: values the user sets or is asked for."""

import concurrent.futures

import pytest

from aiflow.core import FileStore, Workflow
from aiflow.core.interaction import use_host
from aiflow.core.node import as_function_node
from aiflow.core.stdlib import (
    AskNumber,
    AskText,
    Checkbox,
    ChooseFrom,
    ComboBox,
    Confirm,
    FloatSlider,
    IntSlider,
    TextInput,
    WhileLoop,
)
from aiflow.core.widgets import Checkbox as CheckboxWidget
from aiflow.core.widgets import Choice, Slider, Text


class Host:
    """Answers each question with the next of *answers*, and keeps the questions."""

    def __init__(self, *answers):
        self.answers = list(answers)
        self.requests = []

    def ask(self, request):
        self.requests.append(request)
        return self.answers.pop(0)


def _run(node, host=None):
    with use_host(host or Host()):
        return node.run()


@pytest.mark.parametrize(
    ("node", "value"),
    [
        (IntSlider(value=7), 7),
        (FloatSlider(value=0.25), 0.25),
        (ComboBox(value="b"), "b"),
        (Checkbox(value=True), True),
        (TextInput(value="hi"), "hi"),
    ],
)
def test_a_canvas_input_returns_the_value_it_was_set_to(node, value):
    assert node.run() == value


@pytest.mark.parametrize(
    "make",
    [
        lambda: IntSlider(value=11, maximum=10),
        lambda: FloatSlider(value=-0.1),
        lambda: ComboBox(value="z"),
    ],
)
def test_a_canvas_input_refuses_a_value_it_does_not_offer(make):
    # At once when the port can tell, else when the node runs.
    with pytest.raises(ValueError):
        make().run()


def test_a_value_left_outside_its_slider_when_a_limit_moves_fails_the_run():
    node = IntSlider(value=50)
    node.inputs.maximum.value = 10
    with pytest.raises(ValueError, match="outside"):
        node.run()


def test_the_limits_of_a_slider_are_the_values_of_its_own_ports():
    node = IntSlider(minimum=-5, maximum=5, step=5)
    assert node.inputs.ports["value"].resolved_widget() == Slider(-5, 5, 5)


@pytest.mark.parametrize(
    ("node", "answer", "widget"),
    [
        (Confirm(prompt="Go on?"), True, CheckboxWidget()),
        (ChooseFrom(options="x, y"), "y", Choice(("x", "y"))),
        (AskNumber(minimum=0, maximum=10), 4, Slider(0, 10)),
        (AskText(), "hello", Text()),
    ],
)
def test_an_ask_node_asks_with_its_widget_and_returns_the_answer(node, answer, widget):
    host = Host(answer)
    assert _run(node, host) == answer
    (request,) = host.requests
    assert request.widget == widget


def test_an_ask_node_shows_the_value_it_is_given():
    host = Host(True)
    _run(Confirm(value={"energy": -3.2}), host)
    assert host.requests[0].payload == {"energy": -3.2}


@as_function_node(["x", "done"], interactive=True)
def AskStep(x: int = 0):
    from aiflow.core.interaction import ask

    more = ask("Another step?", CheckboxWidget(), payload=x)
    x = x + 1
    done = not more
    return x, done


def test_a_loop_runs_until_the_user_says_stop():
    host = Host(True, True, False)
    x, n_steps = _run(WhileLoop(step=AskStep(x=0), max_steps=10), host)
    assert (x, n_steps) == (3, 3)
    assert [r.payload for r in host.requests] == [0, 1, 2]


def test_a_stored_loop_asks_again_on_every_run_instead_of_restoring_its_answers(
    tmp_path,
):
    def run(*answers):
        wf = Workflow("w", store=FileStore(tmp_path))
        wf.loop = WhileLoop(step=AskStep(x=0), max_steps=10, store=True)
        with use_host(Host(*answers)):
            return wf.run()["loop"]["n_steps"]

    assert run(True, False) == 2
    assert run(False) == 1


def test_a_loop_with_an_interactive_step_asks_on_the_thread_of_the_run_with_an_executor(
    tmp_path,
):
    wf = Workflow("w", store=FileStore(tmp_path))
    wf.loop = WhileLoop(step=AskStep(x=0), max_steps=10)
    with use_host(Host(True, False)):
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
            assert wf.run(executor=pool)["loop"]["n_steps"] == 2
