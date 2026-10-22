"""``aiflow.core.stdlib.executors``: the local executors, alone and driving a sweep."""

import concurrent.futures
import sys

import pytest

from aiflow import core
from aiflow.core import as_function_node
from aiflow.core.stdlib import executors as ex
from aiflow.core.stdlib.controls import IterToDataFrame, iterate
from fixtures.nodes import Add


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


def test_optional_executor_settings_are_typed_as_optional():
    slurm = ex.SlurmExecutor().inputs
    assert slurm.memory_max.type == int | None
    assert slurm.advanced.type == ex.SlurmAdvancedSettings | None
    subgraph = ex.SubgraphExecutorNode().inputs
    assert subgraph.working_directory.type == str | None
    assert subgraph.data_directory.type == str | None


def test_advanced_slurm_settings_reach_the_cluster_executor(monkeypatch, tmp_path):
    import executorlib

    seen = {}

    class FakeSlurmClusterExecutor:
        def __init__(self, **kwargs):
            seen.update(kwargs)

    monkeypatch.setattr(executorlib, "SlurmClusterExecutor", FakeSlurmClusterExecutor)
    monkeypatch.setattr(ex, "_make_stoppable", lambda *args: None)

    wf = core.Workflow("slurm")
    wf.settings = ex.SlurmAdvancedSettings(gpus_per_core=2, cwd="/scratch")
    wf.slurm = ex.SlurmExecutor(
        advanced=wf.settings, memory_max=4, cache_directory=str(tmp_path)
    )
    wf.run()

    assert seen["resource_dict"]["gpus_per_core"] == 2
    assert seen["resource_dict"]["cwd"] == "/scratch"
    assert seen["resource_dict"]["memory_max"] == 4


@pytest.mark.parametrize("sweep", [iterate, IterToDataFrame])
def test_an_executor_node_wires_into_a_sweep(sweep):
    wf = core.Workflow("sweep")
    wf.template = Add(y=1.0)
    wf.pool = ex.ThreadPoolExecutor(max_workers=2)
    wf.sweep = sweep(
        node=wf.template, input_label="x", values=[1.0, 2.0], executor=wf.pool
    )
    wf.run()
    out = wf._graph.nodes["sweep"].outputs.ports
    result = next(iter(out.values())).value
    values = result if isinstance(result, list) else result["result"].tolist()
    assert values == [2.0, 3.0]


@pytest.mark.parametrize("fmt", ["code", "json"])
def test_a_saved_workflow_with_these_nodes_loads(tmp_path, fmt):
    wf = core.Workflow("executors")
    wf.template = Add(y=1.0)
    wf.pool = ex.ThreadPoolExecutor(max_workers=2)
    wf.sweep = iterate(
        node=wf.template, input_label="x", values=[1.0], executor=wf.pool
    )
    wf.slurm = ex.SlurmExecutor(memory_max=4)
    wf.save(tmp_path, format=fmt)

    loaded = core.Workflow.load(next(tmp_path.iterdir()))
    nodes = loaded._graph.nodes
    assert nodes["slurm"].inputs.memory_max.value == 4
    assert nodes["slurm"].inputs.memory_max.type == int | None
    assert nodes["sweep"].inputs.executor.type is object
    assert {(e.source, e.target) for e in loaded._graph.edges} == {
        ("template", "sweep"),
        ("pool", "sweep"),
    }
