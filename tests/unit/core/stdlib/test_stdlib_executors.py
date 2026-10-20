"""``aiflow.core.stdlib.executors``: the local executors, alone and driving a sweep."""

import concurrent.futures
import sys

import pytest

from aiflow import core
from aiflow.core import as_function_node
from aiflow.core.stdlib import executors as ex
from aiflow.core.stdlib.controls import iterate


@as_function_node
def Double(x: int = 0):
    y = 2 * x
    return y


@pytest.mark.parametrize(
    "factory, cls",
    [
        (ex.ThreadPoolExecutor, concurrent.futures.ThreadPoolExecutor),
        (ex.ProcessPoolExecutor, concurrent.futures.ProcessPoolExecutor),
        (ex.ForkExecutor, core.ForkExecutor),
    ],
)
def test_executor_nodes_build_their_executor(factory, cls):
    executor = factory().run()
    try:
        assert isinstance(executor, cls)
    finally:
        shutdown = getattr(executor, "shutdown", None)
        if shutdown is not None:
            shutdown(wait=True)


def test_process_pool_executor_node_builds_a_remote_graph_executor():
    from aiflow.core.remote_graph_executor import RemoteGraphExecutor

    executor = ex.ProcessPoolExecutorNode(max_workers=1).run()
    assert isinstance(executor, RemoteGraphExecutor)
    executor.shutdown(wait=True)


def test_a_thread_pool_runs_a_sweep_in_order():
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
        out = iterate(
            node=Double(), input_label="x", values=[1, 2, 3, 4], executor=pool
        ).run()
    assert out == [2, 4, 6, 8]


@pytest.mark.skipif(sys.platform == "win32", reason="ForkExecutor is POSIX only")
def test_a_fork_executor_runs_the_node_it_is_wired_into():
    wf = core.Workflow("fork")
    wf.a = Double(x=2)
    wf.fork = ex.ForkExecutor(poll_interval=0.05)
    wf.b = Double(x=wf.a, executor=wf.fork)
    wf.run()
    assert wf._graph.nodes["b"].outputs.y.value == 8


def test_cluster_executor_nodes_live_in_the_stdlib():
    for factory in (ex.SlurmExecutor, ex.FluxClusterExecutor, ex.SingleNodeExecutor):
        assert type(factory()).__module__ == "aiflow.core.stdlib.executors"
