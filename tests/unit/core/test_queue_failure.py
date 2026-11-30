"""A queued job that died, and what the next run does about it.

The bug these tests pin down cost a real user three hours twice over.  A LAMMPS
node was submitted to SLURM, the job was killed for running out of memory, and
nothing said so: pysqa can only see the *live* queue, so the dead job came back
as "gone" — the same answer as for a job that never existed.  Re-running the
workflow therefore submitted it again, unchanged, into the same memory limit
and the same working directory, where the second job's ``error.out`` overwrote
the first one's explanation of what had happened.

So: a submission that left no result stops the node and reports the
post-mortem.  Resubmitting is possible, but only when asked for by name
(``retry=True``), and never at the cost of the evidence.

The executor and the queue are the fakes from ``test_non_modal``; ``sacct`` is
faked here, because these tests are about aiflow's decisions and not about
whether this machine has a scheduler.
"""

import json
import os

import pytest
from test_non_modal import (  # noqa: E402 - sibling test module, not a package
    Add,
    Double,
    FakeClusterExecutor,
    _write_result,
)

from aiflow.core import Workflow
from aiflow.core.remote_cache import QueueJobFailed, mark_non_modal
from fixtures.memory_store import MemoryStore

pytest.importorskip("executorlib.standalone.hdf")


OOM = {
    "job_id": "4242",
    "state": "OUT_OF_MEMORY",
    "exit_code": "0:125",
    "elapsed": "03:10:41",
    "req_mem": "3G",
    "max_rss": "929852K",
    "failed": True,
}


@pytest.fixture
def queue(monkeypatch):
    """The scheduler, as far as these tests are concerned.

    ``queue["status"]`` is what ``squeue`` would say about the job this run
    submitted; ``queue["history"]`` is what ``sacct`` remembers about it once it
    is gone.  The re-check delay is switched off — it guards against a job
    writing its result in the same instant it leaves the queue, which a fixture
    cannot do.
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


def working_directory(cache, node_hash, stderr="slurmstepd: out of memory\n"):
    """The directory executorlib gives the compute job, with its stderr in it."""
    directory = cache / node_hash
    directory.mkdir(exist_ok=True)
    (directory / "error.out").write_text(stderr)
    (directory / "time.out").write_text("starting\n")
    (directory / "run_queue.sh").write_text("#!/bin/bash\n#SBATCH --mem=3G\n")
    return directory


def submit_and_kill(cache, queue, executor, wf):
    """Run once to submit, then make the job disappear as a dead one."""
    wf.run()
    node_hash = wf.last_submissions[0].node_hash
    working_directory(cache, node_hash)
    queue["status"] = "gone"
    queue["history"] = dict(OOM)
    return node_hash


# --------------------------------------------------------------------------
# Refusing to submit again
# --------------------------------------------------------------------------


def test_a_dead_job_is_not_submitted_again(cache, queue):
    """The whole point: one dead job must not become two dead jobs."""
    executor = FakeClusterExecutor(cache)
    mark_non_modal(executor)

    wf = Workflow("oom", store=MemoryStore())
    wf.slow = Add(a=1, b=2, executor=executor)

    submit_and_kill(cache, queue, executor, wf)
    wf.run()

    assert len(executor.submissions) == 1, "the dead job was submitted again"
    assert str(wf.slow.last_run_status) == "Failed"


def test_the_non_modal_run_reports_the_death_instead_of_raising(cache, queue):
    """A for loop over parameters must survive one of them coming back dead."""
    executor = FakeClusterExecutor(cache)
    mark_non_modal(executor)

    wf = Workflow("oom", store=MemoryStore())
    wf.slow = Add(a=1, b=2, executor=executor)
    wf.after = Double(value=wf.slow.outputs.total)
    wf.elsewhere = Add(a=10, b=20)

    submit_and_kill(cache, queue, executor, wf)
    wf.run()  # must not raise

    (failure,) = wf.last_job_failures
    assert failure.queue_id == 4242
    assert failure.state == "OUT_OF_MEMORY"
    assert failure.blocked == ["after"]
    assert str(wf.after.last_run_status) == "NotRun"
    assert wf.elsewhere.outputs.total.value == 30, "an independent branch stopped"


def test_the_modal_run_fails_loudly_with_the_post_mortem(cache, queue):
    """Blocking runs have somewhere to raise, so they raise."""
    executor = FakeClusterExecutor(cache)
    mark_non_modal(executor)

    wf = Workflow("oom", store=MemoryStore())
    wf.slow = Add(a=1, b=2, executor=executor)
    node_hash = submit_and_kill(cache, queue, executor, wf)

    from aiflow.core.remote_cache import _non_modal

    _non_modal.pop(executor, None)  # this executor waits again

    with pytest.raises(QueueJobFailed) as caught:
        wf.run()

    assert "4242" in str(caught.value)
    assert "OUT_OF_MEMORY" in str(caught.value)
    assert len(executor.submissions) == 1

    details = caught.value.details()
    assert str(cache / node_hash) in details
    assert "out of memory" in details
    assert "requested 3G, used 929852K" in details


def test_refusing_still_lets_go_of_the_executor(cache, queue):
    """A refusal must not leave executorlib's submit thread behind.

    That thread is not a daemon and CPython joins it before ``atexit``, so a
    script that reports a dead job and returns would hang at exit instead of
    printing the report — which is exactly what happened on the cluster the
    first time this check was run.  Nothing was submitted, so nothing else will
    use the executor: the run has to release it.
    """
    executor = FakeClusterExecutor(cache)
    mark_non_modal(executor)

    wf = Workflow("oom", store=MemoryStore())
    wf.slow = Add(a=1, b=2, executor=executor)
    submit_and_kill(cache, queue, executor, wf)
    executor.shutdowns.clear()

    wf.run()

    assert wf.last_job_failures, "the dead job was not reported"
    assert executor.shutdowns == [{"wait": False, "cancel_futures": False}]


def test_a_job_still_in_the_queue_is_not_touched(cache, queue):
    """Only the dead are intercepted — a running job is reported as before."""
    executor = FakeClusterExecutor(cache)
    mark_non_modal(executor)

    wf = Workflow("patience", store=MemoryStore())
    wf.slow = Add(a=1, b=2, executor=executor)

    wf.run()
    wf.run()

    assert wf.last_job_failures == []
    assert wf.last_submissions[0].resubmitted is False
    assert str(wf.slow.last_run_status) == "Submitted"


def test_a_result_that_arrives_just_in_time_is_collected(cache, queue, monkeypatch):
    """ "Gone from the queue" and "result on disk" race; the result wins.

    The compute job writes ``_o.h5`` as it ends, so a run that asks the
    scheduler a moment too early sees a job that is gone and a result that is
    not there yet.  Calling that dead would fail a node that had in fact just
    succeeded, so the check is made twice.
    """
    from aiflow.core import remote_cache

    executor = FakeClusterExecutor(cache)
    mark_non_modal(executor)

    wf = Workflow("photo_finish", store=MemoryStore())
    wf.slow = Add(a=1, b=2, executor=executor)

    node_hash = submit_and_kill(cache, queue, executor, wf)

    # The job finishes during the pause between the two looks — which is what
    # the pause is there for.
    import time

    slept = []
    monkeypatch.setattr(remote_cache, "DEAD_JOB_RECHECK_S", 0.01)
    monkeypatch.setattr(
        time,
        "sleep",
        lambda seconds: (slept.append(seconds), _write_result(cache, node_hash, 3)),
    )

    wf.run()

    assert slept, "the second look was never taken"
    assert wf.last_job_failures == []
    assert wf.slow.outputs.total.value == 3


# --------------------------------------------------------------------------
# Retrying, once the cause is understood
# --------------------------------------------------------------------------


def test_retry_submits_once_and_keeps_the_evidence(cache, queue):
    """``retry=True`` is the explicit second attempt, not a silent one."""
    executor = FakeClusterExecutor(cache)
    mark_non_modal(executor)

    wf = Workflow("retry", store=MemoryStore())
    wf.slow = Add(a=1, b=2, executor=executor)
    node_hash = submit_and_kill(cache, queue, executor, wf)

    wf.run(retry=True)

    assert len(executor.submissions) == 2
    assert str(wf.slow.last_run_status) == "Submitted"
    assert wf.last_submissions[0].resubmitted is True

    archived = cache / f"{node_hash}.failed-4242"
    assert archived.is_dir(), "the dead job's working directory was destroyed"
    assert "out of memory" in (archived / "error.out").read_text()

    history = json.loads((cache / f"{node_hash}_history.json").read_text())
    assert [entry["state"] for entry in history] == ["OUT_OF_MEMORY"]


def test_the_refusal_is_recorded_once_however_often_it_is_hit(cache, queue):
    """Pressing Run four times must not write four identical attempts."""
    executor = FakeClusterExecutor(cache)
    mark_non_modal(executor)

    wf = Workflow("insistent", store=MemoryStore())
    wf.slow = Add(a=1, b=2, executor=executor)
    node_hash = submit_and_kill(cache, queue, executor, wf)

    for _ in range(4):
        wf.run()

    history = json.loads((cache / f"{node_hash}_history.json").read_text())
    assert len(history) == 1
    assert history[0]["queue_id"] == 4242


# --------------------------------------------------------------------------
# Looking at the job
# --------------------------------------------------------------------------


def test_the_job_report_says_what_happened_and_where(cache, queue):
    """One dict behind every "what happened to my job?" button."""
    from aiflow.core.remote_cache import format_job_report, job_report

    executor = FakeClusterExecutor(cache)
    mark_non_modal(executor)

    wf = Workflow("report", store=MemoryStore())
    wf.slow = Add(a=1, b=2, executor=executor)
    node_hash = submit_and_kill(cache, queue, executor, wf)

    report = job_report(str(cache), node_hash, label="slow")

    assert report["verdict"] == "failed"
    assert report["queue_id"] == 4242
    assert report["state"] == "OUT_OF_MEMORY"
    assert report["working_directory"] == str(cache / node_hash)
    assert {entry["name"] for entry in report["files"]} == {
        "error.out",
        "time.out",
        "run_queue.sh",
    }
    assert "out of memory" in report["stderr"]["text"]

    text = format_job_report(report)
    assert "ended without writing a result" in text
    assert "run_queue.sh" in text
    assert "requested 3G, used 929852K" in text


def test_a_job_whose_template_writes_only_one_file_is_still_readable(cache, queue):
    """Which file the diagnostics are in belongs to the submission template.

    The default template on this cluster sets ``--output=time.out`` and no
    ``--error``, so SLURM's "CANCELLED ... DUE TO TIME LIMIT" lands there and
    no ``error.out`` is ever written.  A report that only ever tails
    ``error.out`` would show nothing at all for such a job — which is how the
    first real run of the cluster check failed.
    """
    from aiflow.core.remote_cache import format_job_report, job_report

    executor = FakeClusterExecutor(cache)
    mark_non_modal(executor)

    wf = Workflow("one_file", store=MemoryStore())
    wf.slow = Add(a=1, b=2, executor=executor)
    wf.run()
    node_hash = wf.last_submissions[0].node_hash
    directory = cache / node_hash
    directory.mkdir(exist_ok=True)
    (directory / "time.out").write_text(
        "error: *** JOB 4242 ON cmti249 CANCELLED AT 18:16:11 DUE TO TIME LIMIT ***\n"
    )
    queue["status"] = "gone"
    queue["history"] = dict(OOM, state="TIMEOUT")

    report = job_report(str(cache), node_hash, label="slow")

    assert report["stderr"] is None
    assert report["stdout"]["name"] == "time.out"
    text = format_job_report(report)
    assert "time.out" in text
    assert "DUE TO TIME LIMIT" in text


def test_one_file_serving_as_both_streams_is_printed_once(cache, queue):
    """``--output`` without ``--error`` means one file, not two sections."""
    from aiflow.core.remote_cache import format_job_report, job_report

    executor = FakeClusterExecutor(cache)
    mark_non_modal(executor)

    wf = Workflow("both", store=MemoryStore())
    wf.slow = Add(a=1, b=2, executor=executor)
    node_hash = submit_and_kill(cache, queue, executor, wf)
    # Both names present, both resolving to the same path: what a site that
    # points --error at --output's file produces.
    os.remove(cache / node_hash / "time.out")
    os.symlink(cache / node_hash / "error.out", cache / node_hash / "time.out")

    text = format_job_report(job_report(str(cache), node_hash, label="slow"))

    assert text.count("out of memory") == 1


def test_the_verdict_distinguishes_the_four_outcomes(cache, queue):
    """Ready, running, failed and vanished are four different answers."""
    from aiflow.core.remote_cache import job_report

    executor = FakeClusterExecutor(cache)
    mark_non_modal(executor)

    wf = Workflow("verdicts", store=MemoryStore())
    wf.slow = Add(a=1, b=2, executor=executor)

    assert job_report(str(cache), "nothing_here")["verdict"] == "none"

    wf.run()
    node_hash = wf.last_submissions[0].node_hash
    assert job_report(str(cache), node_hash)["verdict"] == "running"

    queue["status"] = "gone"
    assert job_report(str(cache), node_hash)["verdict"] == "vanished"

    queue["history"] = dict(OOM)
    assert job_report(str(cache), node_hash)["verdict"] == "failed"

    _write_result(cache, node_hash, 3)
    assert job_report(str(cache), node_hash)["verdict"] == "ready"


def test_a_file_in_the_working_directory_is_read_by_its_tail(cache, queue):
    """A trajectory file is half a gigabyte; only the end is ever offered."""
    from aiflow.core.remote_cache import read_working_file

    executor = FakeClusterExecutor(cache)
    mark_non_modal(executor)

    wf = Workflow("peek", store=MemoryStore())
    wf.slow = Add(a=1, b=2, executor=executor)
    node_hash = submit_and_kill(cache, queue, executor, wf)

    big = cache / node_hash / "dump.out"
    big.write_text("".join(f"line {i}\n" for i in range(50000)))

    chunk = read_working_file(str(cache), node_hash, "dump.out", tail_lines=5)
    assert chunk["truncated"]
    assert chunk["size"] == os.path.getsize(big)
    assert len(chunk["text"].splitlines()) == 5
    assert chunk["text"].endswith("line 49999")
    assert len(chunk["text"]) < 65536

    escape = read_working_file(str(cache), node_hash, "../../etc/passwd")
    assert escape["error"] and not escape["text"]


def test_the_node_prints_its_own_job_report(cache, queue, capsys):
    """The notebook half of the same button — ``node.job_report()``."""
    executor = FakeClusterExecutor(cache)
    mark_non_modal(executor)

    wf = Workflow("notebook", store=MemoryStore())
    wf.slow = Add(a=1, b=2, executor=executor)
    submit_and_kill(cache, queue, executor, wf)

    report = wf.slow.job_report()
    printed = capsys.readouterr().out

    assert report["verdict"] == "failed"
    assert "OUT_OF_MEMORY" in printed
    assert "error.out" in printed

    assert "out of memory" in wf.slow.job_file("error.out", quiet=True)
