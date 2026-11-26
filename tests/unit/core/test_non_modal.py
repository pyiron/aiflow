"""Submitting to the queue without waiting for it.

A node wired to a cluster executor normally blocks the notebook for as long as
the SLURM job takes.  With ``SlurmExecutor(non_modal=True)`` — or
``wf.run(wait=False)`` — it is submitted instead, and the run ends: the node is
left ``Submitted``, whatever needed its result is skipped, and everything
independent still runs.  That is what turns a parametric study into a ``for``
loop over ``wf.run()`` rather than a serial queue of one.

These tests pin the promises that make such a loop safe:

* the run *returns* — no exception reaches the loop — and says what it queued;
* the executor is let go of afterwards, without cancelling the job, because
  executorlib's submit thread is not a daemon and would otherwise keep the
  interpreter from ever exiting;
* a re-run collects a finished result and never submits the same work twice;
* an executor whose results only live in memory falls back to waiting, since
  walking away from one loses the work rather than parking it.

The executor is a stand-in that writes the files executorlib's would write.
The queue itself is faked at :func:`aiflow.core.remote_cache.queue_status_for`: these
tests are about aiflow's decisions, not about pysqa's ability to reach a
scheduler that is not there.
"""

import concurrent.futures
import dataclasses

import pytest

from aiflow.core import Workflow, as_function_node, group_node
from aiflow.core.remote_cache import NodeSubmitted, mark_non_modal
from aiflow.database.instance_database.InstanceDatabase import InstanceDatabase


@as_function_node("total")
def Add(a: int = 1, b: int = 2):
    total = a + b
    return total


@as_function_node("doubled")
def Double(value: int = 1):
    doubled = 2 * value
    return doubled


class FakeDB(InstanceDatabase):
    """An InstanceDatabase that remembers what it was told, in order."""

    def __init__(self):
        self.rows = {}
        self.writes = []
        self.storage_path = None  # the configured data directory

    def init(self):
        pass

    def drop(self):
        self.rows.clear()

    def create(self, node_data):
        self.writes.append(("create", node_data.hash, node_data.status))
        self.rows.setdefault(node_data.hash, node_data)
        return node_data.hash

    def read(self, hash):
        return self.rows.get(hash)

    def update(self, hash, **kwargs):
        self.writes.append(("update", hash, kwargs.get("status")))
        self.rows[hash] = dataclasses.replace(self.rows[hash], **kwargs)

    def delete(self, hash):
        self.rows.pop(hash, None)


class FakeClusterExecutor:
    """An executorlib cluster executor, minus the cluster.

    ``submit`` does what a real one eventually does from its background thread:
    write ``<cache_key>_i.h5`` with a queue id, and return a future nobody here
    will ever complete — the compute job writes the result to disk, not into
    this process.  A cache entry that already holds a result is handed straight
    back instead, which is executorlib's own idempotence and the reason a modal
    re-run of a finished job does not go near the queue.
    """

    def __init__(self, cache_directory, queue_id=4242):
        self.cache_directory = str(cache_directory)
        self.queue_id = queue_id
        self.submissions = []
        self.shutdowns = []
        self.future_queue = None

    @property
    def info(self):
        return {"executor_kwargs": {"cache_directory": self.cache_directory}}

    def submit(self, fn, *args, **kwargs):
        import os

        from executorlib.standalone.hdf import dump, get_future_from_cache

        resource_dict = kwargs.pop("resource_dict", None) or {}
        cache_key = resource_dict.get("cache_key")
        self.submissions.append({"fn": fn, "kwargs": kwargs, "cache_key": cache_key})
        if cache_key is None:
            return concurrent.futures.Future()

        if os.path.exists(f"{self.cache_directory}/{cache_key}_o.h5"):
            return get_future_from_cache(
                cache_directory=self.cache_directory, cache_key=cache_key
            )
        if not os.path.exists(f"{self.cache_directory}/{cache_key}_i.h5"):
            dump(
                file_name=f"{self.cache_directory}/{cache_key}_i.h5",
                data_dict={"queue_id": self.queue_id},
            )
        return concurrent.futures.Future()

    def shutdown(self, wait=True, *, cancel_futures=False):
        self.shutdowns.append({"wait": wait, "cancel_futures": cancel_futures})


class InMemoryExecutor(FakeClusterExecutor):
    """Recoverable-looking, but with nowhere to leave a result behind."""

    @property
    def info(self):
        return {"executor_kwargs": {}}

    def submit(self, fn, *args, **kwargs):
        kwargs.pop("resource_dict", None)
        self.submissions.append({"fn": fn, "kwargs": kwargs, "cache_key": None})
        future = concurrent.futures.Future()
        future.set_result(fn(*args, **kwargs))
        return future


@pytest.fixture(autouse=True)
def fake_queue(monkeypatch):
    """Answer for the scheduler, so no test depends on a live SLURM.

    Everything read from the cache files stays real — the queue id and whether
    a result has been written are what the non-modal path actually branches on.
    Only the scheduler's verdict is substituted, defaulting to "the job this
    run submitted is running".
    """
    from aiflow.core import remote_cache

    state = {"status": "running", "history": {}}
    original = remote_cache.queue_status_for

    def patched(cache_directory, node_hash):
        report = original(cache_directory, node_hash)
        if report["queue_id"] is not None:
            report["queue_status"] = state["status"]
        return report

    monkeypatch.setattr(remote_cache, "queue_status_for", patched)
    # sacct too: a machine that has one would answer about whatever real job
    # happens to carry the fake's id, and a machine that has none would answer
    # differently — neither is this suite's subject.  The re-check delay goes
    # with it; the race it guards against cannot happen against a fixture.
    monkeypatch.setattr(
        remote_cache, "job_history", lambda *a, **k: dict(state["history"])
    )
    monkeypatch.setattr(remote_cache, "DEAD_JOB_RECHECK_S", 0)
    return state


@pytest.fixture
def cache(tmp_path):
    directory = tmp_path / "cache"
    directory.mkdir()
    return directory


def _write_result(cache_directory, cache_key, output):
    """Write the output file the compute job would have written."""
    from executorlib.standalone.hdf import dump

    dump(
        file_name=str(cache_directory / f"{cache_key}_o.h5"),
        data_dict={"output": output},
    )


pytest.importorskip("executorlib.standalone.hdf")
pytest.importorskip("aiflow.database")


# --------------------------------------------------------------------------
# What the run does instead of waiting
# --------------------------------------------------------------------------


def test_the_run_ends_with_the_node_in_the_queue(cache):
    """The point of the option: submitted, reported, and back in control."""
    executor = FakeClusterExecutor(cache)
    mark_non_modal(executor)

    wf = Workflow("non_modal", db=FakeDB())
    wf.slow = Add(a=1, b=2, executor=executor)

    wf.run()

    assert str(wf.slow.last_run_status) == "Submitted"
    assert len(executor.submissions) == 1
    assert wf.slow.outputs.total.value is None


def test_the_run_returns_normally_and_names_the_job(cache):
    """A for loop over wf.run() must never have to catch anything."""
    executor = FakeClusterExecutor(cache, queue_id=777)
    mark_non_modal(executor)

    wf = Workflow("reported", db=FakeDB())
    wf.slow = Add(a=1, b=2, executor=executor)

    wf.run()

    (submission,) = wf.last_submissions
    assert submission.label == "slow"
    assert submission.queue_id == 777
    assert submission.resubmitted
    assert submission.node_hash == executor.submissions[0]["cache_key"]
    assert "777" in submission.describe()


def test_only_the_nodes_that_need_the_result_are_skipped(cache):
    """Independent work has no reason to wait for someone else's job."""
    executor = FakeClusterExecutor(cache)
    mark_non_modal(executor)

    wf = Workflow("branches", db=FakeDB())
    wf.slow = Add(a=1, b=2, executor=executor)
    wf.after = Double(value=wf.slow.outputs.total)
    wf.elsewhere = Add(a=10, b=20)

    wf.run()

    assert str(wf.slow.last_run_status) == "Submitted"
    assert str(wf.after.last_run_status) == "NotRun"
    assert wf.after.outputs.doubled.value is None
    assert wf.elsewhere.outputs.total.value == 30
    assert wf.last_submissions[0].blocked == ["after"]


def _top_level(wf, executor):
    wf.slow = Add(a=1, b=2, executor=executor)


@group_node("total")
def QueuedGroup(a: int = 1, queue=None):
    # Not ``executor``: that would send the whole group to the queue.
    inner = Workflow("inner")
    inner.slow = Add(a=a, b=2, executor=queue)
    return inner.slow


def _in_a_group(wf, executor):
    wf.group = QueuedGroup(a=1, queue=executor)


@pytest.mark.parametrize("place", [_top_level, _in_a_group])
def test_a_submitted_node_is_check_pointed_for_the_database_panel(cache, place):
    """Without the row, the one node worth finding again is the one lost:
    also inside a GroupNode, whose subgraph has no database of its own."""
    from aiflow import database

    db = FakeDB()
    executor = FakeClusterExecutor(cache)
    mark_non_modal(executor)

    wf = Workflow("recorded", db=db)
    place(wf, executor)

    wf.run()

    (submission,) = executor.submissions
    node_hash = submission["cache_key"]
    assert db.rows[node_hash].status == database.STATUS_SUBMITTED
    assert db.rows[node_hash].output_path is None


# --------------------------------------------------------------------------
# Letting go of the executor
# --------------------------------------------------------------------------


def test_the_executor_is_released_without_cancelling_the_job(cache, run_executor):
    """Both halves matter.

    Releasing is what lets the interpreter exit at all: executorlib runs the
    sbatch on a non-daemon thread whose loop only ends on a shutdown item, and
    CPython joins such threads before atexit handlers run.  ``cancel_futures``
    must stay off while doing it — that flag, and only that flag, is what makes
    executorlib scancel the very job this run just submitted.
    """
    executor = FakeClusterExecutor(cache)
    mark_non_modal(executor)

    # Two nodes share it, so it is released once, when the run is done with
    # it, also when a run-level executor runs the two side by side.
    wf = Workflow("released", db=FakeDB())
    wf.slow = Add(a=1, b=2, executor=executor)
    wf.slower = Add(a=3, b=4, executor=executor)

    wf.run(executor=run_executor)

    assert len(executor.submissions) == 2
    assert executor.shutdowns == [{"wait": False, "cancel_futures": False}]


def test_a_modal_run_leaves_the_executor_alone(cache):
    """Nothing to let go of: the run waited, and may run more nodes on it."""
    executor = FakeClusterExecutor(cache)

    wf = Workflow("modal", db=FakeDB())
    wf.slow = Add(a=1, b=2, executor=InMemoryExecutor(cache))

    wf.run()

    assert executor.shutdowns == []
    assert wf.slow.outputs.total.value == 3


# --------------------------------------------------------------------------
# Coming back for the result
# --------------------------------------------------------------------------


def test_a_second_run_collects_the_result_and_finishes_the_branch(cache):
    """The re-run is the collection step — no new job, no recomputation."""
    executor = FakeClusterExecutor(cache)
    mark_non_modal(executor)

    wf = Workflow("collect", db=FakeDB())
    wf.slow = Add(a=1, b=2, executor=executor)
    wf.after = Double(value=wf.slow.outputs.total)

    wf.run()
    _write_result(cache, wf.last_submissions[0].node_hash, 3)
    wf.run()

    assert wf.last_submissions == []
    assert wf.slow.outputs.total.value == 3
    assert wf.after.outputs.doubled.value == 6
    assert len(executor.submissions) == 1, "the finished job was submitted again"


def test_a_job_still_in_the_queue_is_not_submitted_twice(cache):
    """Two jobs writing one cache entry is worse than one report too many."""
    executor = FakeClusterExecutor(cache)
    mark_non_modal(executor)

    wf = Workflow("patience", db=FakeDB())
    wf.slow = Add(a=1, b=2, executor=executor)

    wf.run()
    wf.run()

    assert len(executor.submissions) == 1
    assert str(wf.slow.last_run_status) == "Submitted"
    assert wf.last_submissions[0].resubmitted is False


def test_a_job_the_scheduler_has_forgotten_is_reported_not_resubmitted(
    cache, fake_queue
):
    """A job that left no result is a failure to report, not work to redo.

    The scheduler cannot tell "finished long ago" from "killed after three
    hours" from "never existed" — all three are simply absent from the queue.
    Submitting into that silence is how an out-of-memory job burns the same
    hours twice and overwrites the ``error.out`` that explained the first
    death.  The full contract lives in ``test_queue_failure.py``.
    """
    executor = FakeClusterExecutor(cache)
    mark_non_modal(executor)

    wf = Workflow("gone", db=FakeDB())
    wf.slow = Add(a=1, b=2, executor=executor)

    wf.run()
    fake_queue["status"] = "gone"
    wf.run()

    assert len(executor.submissions) == 1
    assert str(wf.slow.last_run_status) == "Failed"
    assert [f.queue_id for f in wf.last_job_failures] == [executor.queue_id]


# --------------------------------------------------------------------------
# When not waiting would lose the work
# --------------------------------------------------------------------------


def test_an_executor_with_no_cache_directory_waits_instead(cache, caplog):
    """An in-memory result cannot be collected later, so there is no "later"."""
    executor = InMemoryExecutor(cache)
    mark_non_modal(executor)

    wf = Workflow("in_memory", db=FakeDB())
    wf.slow = Add(a=1, b=2, executor=executor)

    with caplog.at_level("WARNING"):
        wf.run()

    assert wf.slow.outputs.total.value == 3
    assert wf.last_submissions == []
    assert "waiting for it instead" in caplog.text


# --------------------------------------------------------------------------
# The run-level switch
# --------------------------------------------------------------------------


def test_wait_false_makes_an_ordinary_executor_non_modal(cache):
    """``wf.run(wait=False)`` is the per-run form of the same decision."""
    executor = FakeClusterExecutor(cache)

    wf = Workflow("run_level", db=FakeDB())
    wf.slow = Add(a=1, b=2, executor=executor)

    wf.run(wait=False)

    assert str(wf.slow.last_run_status) == "Submitted"
    assert len(wf.last_submissions) == 1


def test_the_next_run_waits_again(cache):
    """The run-level flag belongs to the run, not to the executor."""
    executor = FakeClusterExecutor(cache)

    wf = Workflow("back_to_modal", db=FakeDB())
    wf.slow = Add(a=1, b=2, executor=executor)

    wf.run(wait=False)
    _write_result(cache, wf.last_submissions[0].node_hash, 3)
    wf.run()

    assert wf.slow.outputs.total.value == 3
    assert wf.last_submissions == []


def test_a_bare_node_run_raises_the_signal(cache):
    """Outside a graph there is nobody to skip dependents for.

    ``NodeSubmitted`` still has to travel — a caller driving nodes by hand must
    be able to tell "in the queue" from "done" — and it must not be dressed up
    as a failure on the way out.
    """
    executor = FakeClusterExecutor(cache)
    mark_non_modal(executor)

    node = Add(a=1, b=2, executor=executor)
    with pytest.raises(NodeSubmitted):
        node.run()

    assert str(node.last_run_status) == "Submitted"
    # Nothing else will submit to it, so it was let go of straight away.
    assert executor.shutdowns == [{"wait": False, "cancel_futures": False}]
