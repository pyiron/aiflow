"""A node declared ``deterministic=False`` is keyed by what it produced.

The same inputs do not identify its output, so it is never restored from or
saved to a store.  What it returned identifies the nodes downstream of it: they
are reused when it returns the same value again, and recomputed when it does
not.
"""

import concurrent.futures

import pytest

from aiflow.core import FileStore, Workflow, get_hash
from aiflow.core.identity import KeyPending, Keys
from aiflow.core.node import as_function_node

CALLS: dict[str, int] = {}
ANSWERS: list = []


@pytest.fixture(autouse=True)
def _reset():
    CALLS.clear()
    ANSWERS.clear()


@pytest.fixture(params=["sequential", "thread pool"])
def run(request):
    """Run a workflow on this thread, or one dependency level at a time on an
    executor: both take a node's key from the same place."""
    if request.param == "sequential":
        yield lambda wf: wf.run()
        return
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        yield lambda wf: wf.run(executor=pool)


def _count(name):
    CALLS[name] = CALLS.get(name, 0) + 1


@as_function_node("answer", deterministic=False)
def Scripted(prompt: str = "continue?", store=False) -> float:
    _count("scripted")
    answer = ANSWERS.pop(0)
    return answer


@as_function_node("result")
def Doubled(x: float = 0.0, store=False) -> float:
    _count("doubled")
    result = x * 2
    return result


@as_function_node("result")
def Plus(x: float = 0.0, y: float = 0.0, store=False) -> float:
    _count("plus")
    result = x + y
    return result


def _build(tmp_path, answers):
    ANSWERS[:] = answers
    wf = Workflow("w", store=FileStore(tmp_path))
    wf.ask = Scripted(store=True)
    wf.out = Doubled(x=wf.ask.outputs.answer, store=True)
    return wf


def test_a_nondeterministic_node_runs_on_every_run_even_when_it_keeps_outputs(
    tmp_path,
    run,
):
    run(_build(tmp_path, [1.0]))
    run(_build(tmp_path, [1.0]))
    assert CALLS["scripted"] == 2


def test_downstream_of_a_nondeterministic_node_is_reused_when_its_output_repeats(
    tmp_path,
    run,
):
    first = run(_build(tmp_path, [1.0]))
    second = run(_build(tmp_path, [1.0]))
    assert first["out"]["result"] == second["out"]["result"] == 2.0
    assert CALLS["doubled"] == 1


def test_downstream_of_a_nondeterministic_node_is_recomputed_when_its_output_changes(
    tmp_path,
    run,
):
    run(_build(tmp_path, [1.0]))
    changed = run(_build(tmp_path, [3.0]))
    assert changed["out"]["result"] == 6.0
    assert CALLS["doubled"] == 2


def test_downstream_is_keyed_by_the_value_not_by_the_node_that_returned_it(
    tmp_path, run
):
    """Two nodes returning the same value give the same downstream key."""

    def build(answers):
        ANSWERS[:] = answers
        wf = Workflow("w", store=FileStore(tmp_path))
        wf.ask = Scripted()
        wf.out = Plus(x=wf.ask.outputs.answer, y=1.0, store=True)
        return wf

    run(build([2.0]))
    run(build([2.0]))
    assert CALLS["plus"] == 1


def test_a_key_that_needs_an_output_that_does_not_exist_yet_is_pending():
    ANSWERS[:] = [1.0]
    wf = Workflow("w")
    wf.ask = Scripted()
    wf.out = Doubled(x=wf.ask.outputs.answer)
    with pytest.raises(KeyPending):
        Keys().of(wf.out)
    # The node's own key never needs an output: its definition and inputs.
    assert get_hash(wf.ask)
