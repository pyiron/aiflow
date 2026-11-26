"""A run waiting on a queued job must not outlive the job.

The job a node or a sweep cell waits for can leave the queue without writing a
result — killed at its time limit, out of memory, its node gone.  executorlib
only ever looks for ``<key>_o.h5``, so its future then never completes and the
run waits forever, with an empty queue and nothing in the log.

``watch_queue`` registers an executor for a watchdog that notices the death,
fails the waiting future with the job's post-mortem and says so in the log.
What is left on disk afterwards is the ordinary record of a dead job, so the
next run still refuses to submit over it unless asked to retry.

The scheduler is faked as in ``test_queue_failure``.  The executor is a fake
too, but one that completes its futures the way executorlib's file scheduler
does: by watching for ``<key>_o.h5`` and raising whatever error it holds.
"""

import concurrent.futures
import logging
import os
import threading
import time
import uuid
import warnings

import pytest
from test_non_modal import Add  # noqa: E402 - sibling test module

from aiflow.core import Workflow, watch_queue
from aiflow.core.remote_cache import QueueJobFailed
from fixtures.memory_db import MemoryDB

pytest.importorskip("executorlib.standalone.hdf")
pytest.importorskip("aiflow.database")

TIMEOUT = {
    "job_id": "4242",
    "state": "TIMEOUT",
    "exit_code": "0:0",
    "elapsed": "00:03:16",
    "failed": True,
}
STDERR = "slurmstepd: *** JOB 4242 CANCELLED DUE TO TIME LIMIT ***\n"


class PollingClusterExecutor:
    """executorlib's file-based cluster executor, minus the cluster.

    ``submit`` writes ``<key>_i.h5`` with a queue id, the key being the
    ``cache_key`` asked for or a fresh one, as executorlib derives its own from
    the function.  A thread then completes the future from ``<key>_o.h5`` as
    soon as one appears — exactly the channel executorlib reads, and the only
    one: a job that dies without writing the file leaves the future pending.
    """

    def __init__(self, cache_directory, queue_id=4242):
        self.cache_directory = str(cache_directory)
        self.queue_id = queue_id
        self.submissions = []
        self.future_queue = None

    @property
    def info(self):
        return {"executor_kwargs": {"cache_directory": self.cache_directory}}

    def submit(self, fn, *args, **kwargs):
        from executorlib.standalone.hdf import dump, get_output

        resource_dict = kwargs.pop("resource_dict", None) or {}
        key = resource_dict.get("cache_key") or f"task{uuid.uuid4().hex}"
        self.submissions.append(key)
        base = os.path.join(self.cache_directory, key)
        if not os.path.exists(base + "_i.h5"):
            dump(file_name=base + "_i.h5", data_dict={"queue_id": self.queue_id})
        future = concurrent.futures.Future()

        def complete():
            while not os.path.exists(base + "_o.h5"):
                time.sleep(0.005)
            _, ok, value = get_output(base + "_o.h5")
            if ok:
                future.set_result(value)
            else:
                future.set_exception(value)

        threading.Thread(target=complete, daemon=True).start()
        return future

    def shutdown(self, wait=True, *, cancel_futures=False):
        pass


@pytest.fixture
def queue(monkeypatch):
    """``squeue`` and ``sacct``, plus a watchdog that looks every few ms."""
    from aiflow.core import remote_cache

    state = {"status": "running", "history": {}}
    original = remote_cache.queue_status_for

    def patched(cache_directory, node_hash):
        report = original(cache_directory, node_hash)
        if report["queue_id"] is not None:
            report["queue_status"] = state["status"]
        return report

    monkeypatch.setattr(remote_cache, "queue_status_for", patched)
    monkeypatch.setattr(
        remote_cache, "job_history", lambda *a, **k: dict(state["history"])
    )
    monkeypatch.setattr(remote_cache, "DEAD_JOB_RECHECK_S", 0)
    monkeypatch.setattr(remote_cache, "WATCH_INTERVAL_S", 0.01)
    return state


@pytest.fixture
def cache(tmp_path):
    directory = tmp_path / "cache"
    directory.mkdir()
    return directory


def kill(cache, queue, key):
    """The job under *key* hits its time limit and leaves only its stderr."""
    directory = cache / key
    directory.mkdir(exist_ok=True)
    (directory / "error.out").write_text(STDERR)
    queue["status"] = "gone"
    queue["history"] = dict(TIMEOUT)


def wait_for(predicate, timeout=5.0):
    deadline = time.monotonic() + timeout
    while not predicate():
        if time.monotonic() > deadline:
            return False
        time.sleep(0.005)
    return True


@pytest.mark.slow
def test_a_future_whose_job_dies_fails_with_the_post_mortem(cache, queue, caplog):
    """Covers every submit path, keyed or not: the future is what waits."""
    executor = PollingClusterExecutor(cache)
    watch_queue(executor)

    future = executor.submit(sum, [1, 2])
    (key,) = executor.submissions
    kill(cache, queue, key)

    with caplog.at_level(logging.WARNING):
        error = future.exception(timeout=5)

    assert isinstance(error, QueueJobFailed)
    assert "TIMEOUT" in str(error)
    assert "CANCELLED DUE TO TIME LIMIT" in str(error)
    assert any("TIMEOUT" in r.getMessage() for r in caplog.records), (
        "the death must reach the log, where the GUI shows it"
    )


def test_a_run_waiting_on_a_dead_job_ends_with_its_error(cache, queue):
    executor = PollingClusterExecutor(cache)
    watch_queue(executor)
    wf = Workflow("timeout", store=MemoryDB())
    wf.slow = Add(a=1, b=2, executor=executor)

    outcome = {}

    def run():
        try:
            wf.run()
        except Exception as exc:  # noqa: BLE001 - the outcome is the point
            outcome["error"] = exc

    runner = threading.Thread(target=run, daemon=True)
    runner.start()
    assert wait_for(lambda: executor.submissions), "the node was never submitted"
    kill(cache, queue, executor.submissions[0])
    runner.join(timeout=10)

    assert not runner.is_alive(), "the run still waits on a job that is gone"
    assert isinstance(outcome.get("error"), QueueJobFailed)
    assert "TIMEOUT" in str(outcome["error"])


@pytest.mark.slow
def test_the_next_run_still_refuses_to_submit_over_the_dead_job(cache, queue):
    """The watchdog reports the death; it does not erase the record of it."""
    executor = PollingClusterExecutor(cache)
    watch_queue(executor)
    wf = Workflow("timeout", store=MemoryDB())
    wf.slow = Add(a=1, b=2, executor=executor)

    runner = threading.Thread(target=lambda: _quietly(wf.run), daemon=True)
    runner.start()
    assert wait_for(lambda: executor.submissions)
    key = executor.submissions[0]
    kill(cache, queue, key)
    runner.join(timeout=10)

    assert wait_for(lambda: not (cache / f"{key}_o.h5").exists())
    assert (cache / f"{key}_i.h5").exists()
    with pytest.raises(QueueJobFailed):
        wf.run()
    assert executor.submissions == [key], "the dead job was submitted again"


def test_jobs_that_were_already_dead_are_left_alone(cache, queue):
    """A shared cache directory holds other runs' corpses; they are not ours."""
    from executorlib.standalone.hdf import dump

    dump(file_name=str(cache / "old_i.h5"), data_dict={"queue_id": 17})
    old = time.time() - 3600
    os.utime(cache / "old_i.h5", (old, old))
    kill(cache, queue, "old")

    executor = PollingClusterExecutor(cache)
    watch_queue(executor)
    time.sleep(0.2)

    assert not (cache / "old_o.h5").exists()


def test_a_job_still_in_the_queue_is_waited_for(cache, queue):
    executor = PollingClusterExecutor(cache)
    watch_queue(executor)

    future = executor.submit(sum, [1, 2])
    time.sleep(0.2)

    assert not future.done()


def _quietly(fn):
    try:
        fn()
    except Exception:  # noqa: BLE001 - only the files on disk are asserted
        pass


@pytest.mark.parametrize("factory", ["SlurmExecutor", "FluxClusterExecutor"])
def test_the_cluster_executor_nodes_watch_their_queue(tmp_path, factory):
    """Every path that submits to these executors is covered by building them."""
    pytest.importorskip("executorlib")
    from aiflow.core import remote_cache
    from aiflow.core.stdlib import executors

    kwargs = {"cache_directory": str(tmp_path)}
    if factory == "SlurmExecutor":
        kwargs["partition"] = "any"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # executorlib cannot validate 'partition'
        executor = getattr(executors, factory)(**kwargs).run()
    try:
        assert executor in remote_cache._watchdogs
    finally:
        executor.shutdown(wait=False)
