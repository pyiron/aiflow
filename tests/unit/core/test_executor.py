"""A run-level executor: ``Workflow.run(executor=…)``.

There is one engine.  An executor makes the independent nodes of each
dependency level run at the same time, and changes nothing else: the result,
what is stored, the statuses and the errors are those of a run without one.
The engine's other tests take the ``run_executor`` fixture to hold that over
both; these are the cases that only make sense with an executor in the
picture, or that compare the two.
"""

import threading

import pytest

from aiflow.core import FileStore, NodeStatus, NotData, Workflow, as_function_node
from aiflow.core.stdlib.controls import Map
from fixtures.nodes import Add

#: The ``x`` of every ``Counted`` that actually executed.
CALLS = []

#: Two nodes of one level meet here; a run that executed them one after the
#: other would never get both to the barrier.
BARRIER_TIMEOUT_S = 5.0


@as_function_node("value")
def Meet(barrier: object = None, x: float = 0.0) -> float:
    barrier.wait(timeout=BARRIER_TIMEOUT_S)
    return x


@as_function_node("y")
def Counted(x: float = 0.0, store=False) -> float:
    CALLS.append(x)
    y = x + 1
    return y


@as_function_node("value")
def Fail(x: float = 0.0) -> float:
    raise ValueError("Intentional failure for testing")


def _diamond():
    """``a`` and ``b`` independent, ``total`` needs both."""
    wf = Workflow("diamond")
    wf.a = Add(x=1.0, y=2.0)
    wf.b = Add(x=3.0, y=4.0)
    wf.total = Add(x=wf.a, y=wf.b)
    return wf


def test_a_run_gives_the_same_result_with_and_without_an_executor(run_executor):
    assert (
        _diamond().run(executor=run_executor)
        == _diamond().run()
        == {
            "a": {"result": 3.0},
            "b": {"result": 7.0},
            "total": {"result": 10.0},
        }
    )


def test_an_empty_workflow_returns_an_empty_result(run_executor):
    assert Workflow("empty").run(executor=run_executor) == {}


def test_the_nodes_of_one_level_run_at_the_same_time(run_executor):
    if run_executor is None:
        pytest.skip("only an executor runs nodes at the same time")
    barrier = threading.Barrier(2)
    wf = Workflow("level")
    wf.left = Meet(barrier=barrier, x=1.0)
    wf.right = Meet(barrier=barrier, x=2.0)
    wf.total = Add(x=wf.left, y=wf.right)

    assert wf.run(executor=run_executor)["total"] == {"result": 3.0}


@pytest.mark.parametrize("parallel_sibling", [False, True])
def test_a_failing_node_raises_its_own_exception(run_executor, parallel_sibling):
    wf = Workflow("failing")
    wf.failed = Fail()
    if parallel_sibling:
        wf.sibling = Add(x=1.0, y=1.0)

    with pytest.raises(ValueError, match="Intentional failure"):
        wf.run(executor=run_executor)


@pytest.mark.parametrize("store_all", [False, True])
def test_only_the_nodes_that_keep_their_outputs_are_stored_and_restored(
    run_executor, store_all, tmp_path
):
    def build():
        wf = Workflow("stored", store=FileStore(tmp_path))
        wf.a = Counted(x=1.0, store=True)
        wf.b = Counted(x=3.0)
        wf.total = Counted(x=wf.b)  # no store flag of its own
        return wf

    build().run(executor=run_executor, store_all=store_all)
    assert len(list(tmp_path.glob("*.hdf5"))) == (3 if store_all else 1)

    CALLS.clear()
    wf = build()
    result = wf.run(executor=run_executor, store_all=store_all)

    nodes = wf._graph.nodes.values()
    restored = {n.label for n in nodes if n.last_run_status == NodeStatus.CACHED}
    if store_all:
        # The sink is restored, so the node feeding it is not even run.
        assert restored == {"a", "total"}
        assert result["b"] == {"y": NotData}
        assert CALLS == []
    else:
        assert restored == {"a"}
        assert sorted(CALLS) == [3.0, 4.0]


def test_a_map_template_runs_only_through_its_map(run_executor, tmp_path):
    wf = Workflow("swept", store=FileStore(tmp_path))
    wf.template = Counted(store=True)
    wf.sweep = Map(node=wf.template, input_label="x", values=[5.0, 6.0])
    CALLS.clear()

    result = wf.run(executor=run_executor)

    assert sorted(CALLS) == [5.0, 6.0], "the template ran with its default input"
    assert result["template"] == {"y": NotData}
    assert result["sweep"]["results"] == [6.0, 7.0]
    assert wf.template.last_run_status == NodeStatus.NOT_RUN


@pytest.mark.slow
def test_a_process_pool_gives_the_same_result_as_a_sequential_run():
    """Each node runs on a pickled copy, so its outputs, a group's included,
    come back only as the return value of its run."""
    import concurrent.futures

    from fixtures.nodes import AddGroup

    def build():
        wf = Workflow("processes")
        wf.g = AddGroup(x=2.0, y=3.0)
        wf.a = Add(x=wf.g, y=1.0)
        wf.b = Add(x=4.0, y=5.0)
        return wf

    with concurrent.futures.ProcessPoolExecutor(max_workers=2) as executor:
        assert build().run(executor=executor) == build().run()
