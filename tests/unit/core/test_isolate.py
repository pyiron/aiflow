"""Making a node stoppable without wiring anything.

``ForkExecutor`` works but costs three GUI actions per node — drop the executor
node, add the ``executor`` reserved port, draw an edge.  ``node.isolate`` is the
same capability as a flag, and :func:`aiflow.core.cancellation.submit_and_wait` is the
one place a node waits on *any* executor, so that Stop gets a consistent answer
whether the work is a forked child or a job in a SLURM queue.

Two claims carry the design and are tested hardest:

* isolation costs nothing outside a stoppable run — ``wf.run()`` from a script
  must still call the function in this interpreter, so a node keeps its
  debugger, its prints, and its freedom to return an unpicklable object; and
* an executor that *cannot* be interrupted must not be walked away from.
  Abandoning a future that is still going to write into the node's output port
  would corrupt the graph minutes after the user thought they had stopped it.
"""

import contextlib
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from unittest import mock

import pytest

from aiflow.core import Workflow, as_function_node
from aiflow.core.cancellation import (
    GraphCancelled,
    attach_stopper,
    is_detached,
    publish_cancel,
    request_detach,
    stopper_for,
    submit_and_wait,
)
from aiflow.core.node import NodeStatus

from fixtures.nodes import Add


pytestmark = pytest.mark.skipif(
    os.name == "nt", reason="isolation forks, and there is no fork on Windows"
)


# --------------------------------------------------------------------------- #
#  Helpers                                                                     #
# --------------------------------------------------------------------------- #


@contextlib.contextmanager
def publish(event):
    """Publish *event* the way a run does, so submit_and_wait can see it."""
    with publish_cancel(event):
        yield


@as_function_node("pid")
def WherePid(seed: int = 0):
    """Reports the process it ran in — the only way to see isolation happen."""
    return os.getpid()


@as_function_node("pid", isolate=True)
def WherePidIsolated(seed: int = 0):
    return os.getpid()


def _pid(**kwargs):
    return os.getpid()


def _sleeps(**kwargs):
    """Stands in for RunASEMD: a long call in this interpreter, no subprocess.

    Safe to leave running only because isolation puts it in a child that gets
    killed; never hand this to a thread pool.
    """
    time.sleep(600)


def _slow_but_finite(**kwargs):
    time.sleep(0.5)
    return "done"


class _FakeExecutor:
    """Stands in for a cluster executor: work that only its owner can end.

    The task blocks until :attr:`halt` is set, which is what a registered
    stopper does — the ``scancel`` of this fixture.  Modelling it that way
    rather than with a long ``sleep`` is not just tidiness: a worker thread
    still sleeping at interpreter exit would hang the whole test session,
    because :class:`ThreadPoolExecutor` threads are joined on the way out.
    """

    def __init__(self):
        self._pool = ThreadPoolExecutor(max_workers=1)
        self.halt = threading.Event()
        self.stopped = 0

    def submit(self, fn, *args, **kwargs):
        return self._pool.submit(fn, *args, **kwargs)

    def run_until_stopped(self, **kwargs):
        self.halt.wait(30)
        return "finished on its own"

    def shutdown(self):
        self.halt.set()
        self._pool.shutdown(wait=True)


# --------------------------------------------------------------------------- #
#  The flag: when it takes effect                                              #
# --------------------------------------------------------------------------- #


def test_isolation_does_nothing_outside_a_stoppable_run():
    """The condition the whole design rests on.

    No cancel event means nobody can press Stop, so forking would buy nothing
    and cost a process, the requirement that the result be picklable, and any
    hope of reaching the node with a debugger.
    """
    wf = Workflow("plain")
    wf.p = WherePidIsolated()
    wf.run()

    assert wf.p.outputs.pid.value == os.getpid()


def test_isolation_forks_once_a_run_can_be_stopped():
    wf = Workflow("stoppable")
    wf.p = WherePidIsolated()
    wf._graph.run(cancel=threading.Event())

    assert wf.p.outputs.pid.value != os.getpid()


def test_a_node_without_the_flag_is_never_isolated():
    wf = Workflow("plain")
    wf.p = WherePid()
    wf._graph.run(cancel=threading.Event())

    assert wf.p.outputs.pid.value == os.getpid()


def test_the_decorator_default_can_be_turned_off_per_node():
    """The GUI toggle writes the attribute; nothing else should be needed."""
    wf = Workflow("off")
    wf.p = WherePidIsolated()
    wf.p.isolate = False
    wf._graph.run(cancel=threading.Event())

    assert wf.p.outputs.pid.value == os.getpid()


def test_the_flag_is_declined_when_this_interpreter_cannot_fork(caplog):
    """The failure that made this necessary.

    ``Minimize`` is wired to a GRACE engine, which loads TensorFlow; the forked
    child deadlocks on its first call and the run never returns.  A node that
    finishes but cannot be stopped is much better than one that never finishes,
    so the fork is declined and the reason is logged where the GUI shows it.
    """
    with mock.patch.dict(sys.modules, {"tensorflow": object()}):
        wf = Workflow("tf")
        wf.p = WherePidIsolated()
        with caplog.at_level("WARNING"):
            wf._graph.run(cancel=threading.Event())

    assert wf.p.outputs.pid.value == os.getpid(), "it forked anyway"
    assert "TensorFlow" in caplog.text
    assert "'p'" in caplog.text, "the message must name the node"


def test_declining_is_warned_once_per_run_not_once_per_call(caplog):
    """A higher-order node pulling this one per DataFrame row would otherwise
    repeat the same warning dozens of times."""
    node = WherePidIsolated()
    event = threading.Event()

    with mock.patch.dict(sys.modules, {"tensorflow": object()}):
        with publish(event):
            with caplog.at_level("WARNING"):
                for _ in range(5):
                    assert node._executor_for_this_run(None) is None

    assert caplog.text.count("run isolated") == 1

    # ...but a *new* run says it again, because its log starts empty.
    with mock.patch.dict(sys.modules, {"tensorflow": object()}):
        with publish(threading.Event()):
            with caplog.at_level("WARNING"):
                node._executor_for_this_run(None)

    assert caplog.text.count("run isolated") == 2


def test_an_explicit_executor_wins_over_the_flag():
    """The user asked for that executor by wiring it; forking instead would be
    a silent substitution."""
    wf = Workflow("explicit")
    wf.p = WherePidIsolated(executor=ThreadPoolExecutor(max_workers=1))
    wf._graph.run(cancel=threading.Event())

    # A thread, so the same process — proof the ForkExecutor did not take over.
    assert wf.p.outputs.pid.value == os.getpid()


@pytest.mark.slow
def test_stopping_an_isolated_node_cancels_it():
    """The failure this feature exists for: a node in a long in-process call.

    Before isolation the run went to completion and turned green, which is what
    the user reported.
    """
    wf = Workflow("md")
    wf.a = Add(x=1, y=1)
    wf.b = Add(x=wf.a, y=1)
    wf.b.isolate = True
    wf._graph.nodes["b"].func = _sleeps

    event = threading.Event()
    threading.Timer(0.5, event.set).start()

    started = time.monotonic()
    with pytest.raises(GraphCancelled):
        wf._graph.run(cancel=event)

    assert time.monotonic() - started < 30, "the run waited out the node"
    assert wf._graph.nodes["a"].last_run_status == NodeStatus.SUCCESS
    assert wf._graph.nodes["b"].last_run_status == NodeStatus.CANCELLED


# --------------------------------------------------------------------------- #
#  submit_and_wait                                                             #
# --------------------------------------------------------------------------- #


@pytest.mark.slow
def test_without_a_cancel_event_it_is_a_plain_submit():
    with ThreadPoolExecutor(max_workers=1) as pool:
        assert submit_and_wait(pool, _slow_but_finite, {}, label="n") == "done"


@pytest.mark.slow
def test_queued_work_is_dropped_without_needing_a_stopper():
    """``Future.cancel()`` is the one lever every executor has, and the only
    thing that can stop a SLURM job that has not started yet."""
    event = threading.Event()
    with ThreadPoolExecutor(max_workers=1) as pool:
        blocker = pool.submit(time.sleep, 1.0)
        event.set()
        with publish(event):
            with pytest.raises(GraphCancelled):
                submit_and_wait(pool, _slow_but_finite, {}, label="queued", poll=0.05)
        blocker.result()


@pytest.mark.slow
def test_an_uninterruptible_executor_is_waited_out_not_abandoned(caplog):
    """A ThreadPoolExecutor cannot be interrupted.

    Raising here would leave a thread that still writes into the node's output
    port after the run reported itself stopped — a corrupted graph is worse than
    a slow Stop.  So it waits, and says why.
    """
    event = threading.Event()
    event.set()
    with ThreadPoolExecutor(max_workers=1) as pool:
        with publish(event):
            with caplog.at_level("WARNING"):
                result = submit_and_wait(
                    pool, _slow_but_finite, {}, label="slow", poll=0.05
                )

    assert result == "done"
    assert "cannot interrupt" in caplog.text
    assert "Run isolated" in caplog.text
    assert caplog.text.count("cannot interrupt") == 1, "warned once, not per poll"


def test_an_attached_stopper_is_what_stops_a_cluster_executor():
    """Stands in for SlurmExecutor: not a child process, so the only way to stop
    it is to ask the thing that owns it — ``scancel``, via pysqa."""
    executor = _FakeExecutor()

    def _scancel():
        executor.stopped += 1
        executor.halt.set()

    attach_stopper(executor, _scancel)

    event = threading.Event()
    event.set()
    try:
        with publish(event):
            with pytest.raises(GraphCancelled):
                submit_and_wait(
                    executor,
                    executor.run_until_stopped,
                    {},
                    label="slurm-job",
                    poll=0.05,
                )
        assert executor.stopped == 1
    finally:
        executor.shutdown()


def test_a_stopper_that_fails_still_reports_the_stop():
    executor = _FakeExecutor()

    def _explode():
        raise RuntimeError("squeue is down")

    attach_stopper(executor, _explode)

    event = threading.Event()
    event.set()
    try:
        with publish(event):
            with pytest.raises(GraphCancelled):
                submit_and_wait(
                    executor,
                    executor.run_until_stopped,
                    {},
                    label="slurm-job",
                    poll=0.05,
                )
    finally:
        executor.shutdown()


# --------------------------------------------------------------------------- #
#  Detaching: ending the driver without ending the job                         #
# --------------------------------------------------------------------------- #


def test_a_detached_stop_leaves_the_submitted_job_alone():
    """Closing a workflow tab must not take someone's allocation with it.

    The driver thread lets go; the job stays in the queue, check-pointed and
    recoverable.  So neither lever that ends submitted work may be pulled —
    not the stopper (``scancel``), and not ``Future.cancel()``, which would
    drop a job that has not started yet.
    """
    executor = _FakeExecutor()
    attach_stopper(executor, lambda: executor.__setattr__("stopped", 1))

    event = threading.Event()
    request_detach(event)
    event.set()
    try:
        with publish(event):
            with pytest.raises(GraphCancelled):
                submit_and_wait(
                    executor,
                    executor.run_until_stopped,
                    {},
                    label="slurm-job",
                    poll=0.05,
                )
        assert executor.stopped == 0, "the detach called scancel after all"
    finally:
        executor.shutdown()


@pytest.mark.slow
def test_a_detached_stop_does_not_drop_work_that_is_merely_queued():
    """The ``Future.cancel()`` half, which needs no stopper to bite."""
    event = threading.Event()
    request_detach(event)
    with ThreadPoolExecutor(max_workers=1) as pool:
        blocker = pool.submit(time.sleep, 0.3)
        submitted = []

        class _Watch:
            def submit(self, fn, *args, **kwargs):
                future = pool.submit(fn, *args, **kwargs)
                submitted.append(future)
                return future

        event.set()
        with publish(event):
            with pytest.raises(GraphCancelled):
                submit_and_wait(
                    _Watch(), _slow_but_finite, {}, label="queued", poll=0.05
                )
        blocker.result()
        # Still queued or already running — either way, nobody cancelled it.
        assert not submitted[0].cancelled()


def test_an_undetached_stop_still_cancels_the_job():
    """The Stop button's behaviour, unchanged: a user asking for the work to
    end means the work ends, wherever it is running."""
    executor = _FakeExecutor()

    def _scancel():
        executor.stopped += 1
        executor.halt.set()

    attach_stopper(executor, _scancel)

    event = threading.Event()
    event.set()
    assert not is_detached(event)
    try:
        with publish(event):
            with pytest.raises(GraphCancelled):
                submit_and_wait(
                    executor,
                    executor.run_until_stopped,
                    {},
                    label="slurm-job",
                    poll=0.05,
                )
        assert executor.stopped == 1
    finally:
        executor.shutdown()


def test_an_executors_own_stop_wins_over_an_attached_one():
    class _Knows:
        def stop(self):
            return "mine"

        def submit(self, fn, **kwargs):  # pragma: no cover - never awaited here
            raise AssertionError

    executor = _Knows()
    attach_stopper(executor, lambda: "theirs")

    assert stopper_for(executor)() == "mine"


def test_registering_a_stopper_does_not_keep_the_executor_alive():
    """An executor holds a worker pool or a queue connection; pinning it in a
    module-level table would leak both for the life of the kernel."""
    import gc
    import weakref

    executor = _FakeExecutor()
    ref = weakref.ref(executor)
    attach_stopper(executor, lambda: None)

    del executor
    gc.collect()
    assert ref() is None


def test_an_executor_with_no_stopper_at_all():
    assert stopper_for(_FakeExecutor()) is None


# --------------------------------------------------------------------------- #
#  Round-tripping the flag through generated code                              #
# --------------------------------------------------------------------------- #


def test_a_toggled_flag_survives_save_and_load():
    from aiflow.core.graph_to_workflow import graph_to_workflow_code

    wf = Workflow("saved")
    wf.a = Add(x=1, y=2)
    wf.a.isolate = True

    code = graph_to_workflow_code(wf._graph, workflow_name="saved")
    assert "wf.a.isolate = True" in code


def test_a_library_default_is_not_re_emitted():
    """A node declared ``isolate=True`` by its author does not need a line in
    every saved workflow — only a user's deviation from it does."""
    from aiflow.core.graph_to_workflow import graph_to_workflow_code

    wf = Workflow("saved")
    wf.p = WherePidIsolated()

    code = graph_to_workflow_code(wf._graph, workflow_name="saved")
    assert ".isolate" not in code

    wf.p.isolate = False
    code = graph_to_workflow_code(wf._graph, workflow_name="saved")
    assert "wf.p.isolate = False" in code
