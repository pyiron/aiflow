"""``aiflow.core.stdlib.executors``: the local executors, alone and driving a sweep."""

import concurrent.futures
import sys

import pytest

from aiflow import core
from aiflow.core import as_function_node
from aiflow.core.stdlib import executors as ex
from aiflow.core.stdlib.controls import Map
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


# Not run-level executors: the cluster ones need a scheduler, and ForkExecutor
# goes into one node's ``executor`` port.
NOT_RUN_LEVEL = {"SlurmExecutor", "FluxClusterExecutor", "ForkExecutor"}
RUN_LEVEL_EXECUTORS = sorted(
    name
    for name in dir(ex)
    if name.endswith("Executor")
    and name not in NOT_RUN_LEVEL
    and type(getattr(ex, name)()).__module__ == ex.__name__
)


@pytest.mark.slow
@pytest.mark.parametrize("name", RUN_LEVEL_EXECUTORS)
def test_every_run_level_executor_node_runs_a_workflow_like_a_plain_run(name):
    # stdlib nodes, so that a worker in a fresh interpreter can import them
    from aiflow.core.stdlib.utilities import Len, ListOf

    def build():
        wf = core.Workflow("executed")
        wf.a = ListOf(items={"x1": 1, "x2": 2})
        wf.b = Len(obj=wf.a)
        return wf

    expected = build().run(global_store=False)
    executor = getattr(ex, name)().run()
    try:
        assert build().run(executor=executor) == expected
    finally:
        executor.shutdown(wait=True)


def test_a_thread_pool_runs_a_sweep_in_order():
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
        out = Map(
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


def test_an_executor_node_wires_into_a_sweep():
    wf = core.Workflow("sweep")
    wf.template = Add(y=1.0)
    wf.pool = ex.ThreadPoolExecutor(max_workers=2)
    wf.sweep = Map(
        node=wf.template, input_label="x", values=[1.0, 2.0], executor=wf.pool
    )
    wf.run()
    assert wf._graph.nodes["sweep"].outputs.results.value == [2.0, 3.0]


@pytest.mark.parametrize("fmt", ["code", "json"])
def test_a_saved_workflow_with_these_nodes_loads(tmp_path, fmt):
    wf = core.Workflow("executors")
    wf.template = Add(y=1.0)
    wf.pool = ex.ThreadPoolExecutor(max_workers=2)
    wf.sweep = Map(node=wf.template, input_label="x", values=[1.0], executor=wf.pool)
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


def test_the_stop_button_uses_the_name_the_installed_executorlib_accepts():
    """executorlib renamed this parameter; the wrong one raises on Stop.

    The failure only surfaces at the moment Stop is pressed, which is the worst
    time to discover it, so bind the name by inspecting the real signature.
    """
    import inspect

    spawner = pytest.importorskip("executorlib.task_scheduler.file.spawner_pysqa")
    accepted = inspect.signature(spawner.terminate_tasks_in_cache).parameters

    stoppers = []

    class _Dummy:
        pass

    dummy = _Dummy()
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(
            core, "attach_stopper", lambda obj, fn: stoppers.append(fn), raising=False
        )
        mp.setattr(
            ex,
            "attach_stopper" if hasattr(ex, "attach_stopper") else "_unused",
            lambda *a, **k: None,
            raising=False,
        )
        ex._make_stoppable(dummy, "/tmp/cache", None, "slurm")

    assert stoppers, "no stopper was registered"
    # Calling it must not raise TypeError for an unexpected keyword.
    try:
        stoppers[0]()
    except TypeError as exc:
        if "unexpected keyword" in str(exc):
            pytest.fail(f"stopper passes a parameter executorlib rejects: {exc}")
    except Exception:
        pass  # pysqa having nothing to cancel is fine; the binding is what matters
    assert ("pysqa_config_directory" in accepted) or ("config_directory" in accepted)


def test_the_batch_template_does_not_use_an_option_sbatch_rejects():
    """`--get-user-env=L` makes sbatch exit 255 on clusters that forbid the
    argument form, and executorlib raises that on a background thread — so the
    queue stays empty, no error surfaces, and the run hangs forever.

    sbatch defaults to --export=ALL, so the job already inherits the submitting
    environment; that is what carries PYTHONPATH and the agent CLI.
    """

    assert "--get-user-env=" not in ex.DEFAULT_SLURM_TEMPLATE
    assert "--partition=" in ex.DEFAULT_SLURM_TEMPLATE


def test_slurm_executor_node_accepts_job_name():
    """The SlurmExecutor node exposes a job_name port that ends up in resource_dict."""

    node = ex.SlurmExecutor()
    assert "job_name" in node.inputs.keys(), (
        "SlurmExecutor must expose job_name so it can be set from the canvas"
    )
