"""Killing an external program when a run is stopped.

The between-nodes check in :meth:`aiflow.core.graph.Graph._execute_nodes` cannot help
the case Stop actually exists for: one node that shells out to LAMMPS or VASP
for an hour.  :func:`aiflow.core.cancellation.run_external` closes that gap by running
the child in its own process group and killing the *group* when the run's cancel
event is set.

The group is the point.  ``mpirun`` forks a rank per core, and a signal sent to
``mpirun`` alone need not reach them — the simulation carries on holding the
machine.  So the tests here spawn a launcher that starts a child of its own and
then assert that the *child's* pid is gone, which is the claim that matters.
(Signalling the direct child only would pass a test that merely watched the
launcher, so that shape is deliberately avoided.)
"""

import importlib.abc
import itertools
import os
import pickle
import signal
import subprocess
import sys
import textwrap
import threading
import time

import pytest

from aiflow.core import Workflow, cancellation
from aiflow.core.cancellation import (
    ForkExecutor,
    GraphCancelled,
    current_cancel,
    fork_unsafe_reason,
    is_cancelled,
    kill_pid_group,
    kill_process_group,
    publish_cancel,
    run_external,
)
from aiflow.core.node import NodeStatus
from fixtures.nodes import Add

pytestmark = pytest.mark.skipif(
    os.name == "nt", reason="process groups are POSIX; the engines run on POSIX"
)


# --------------------------------------------------------------------------- #
#  Helpers                                                                     #
# --------------------------------------------------------------------------- #


def pid_alive(pid: int) -> bool:
    """True if *pid* still exists and has not been reaped."""
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:  # pragma: no cover - not expected for our own children
        return True
    return True


def wait_until(predicate, timeout=20.0, interval=0.05):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(interval)
    return predicate()


@pytest.fixture
def launcher(tmp_path):
    """Factory for a stand-in engine command: a launcher plus a worker child.

    Returns ``(command, pid_file, worker_pid)`` where *command* is a shell
    string like the engines build, and *worker_pid* is a callable that blocks
    until the worker has started and then returns its pid.

    The two-process shape is not incidental.  A plain ``sh -c "sleep 60"`` is
    exec'd by the shell, leaving a single process, and would let a
    kill-the-direct-child implementation pass.  A launcher that forks a worker
    is what ``mpirun`` does, and only a process-group kill reaches the worker.
    """
    counter = itertools.count()

    def make(seconds=60):
        n = next(counter)
        pid_file = tmp_path / f"worker{n}.pid"
        script = tmp_path / f"launcher{n}.py"
        script.write_text(
            textwrap.dedent(
                f"""
                import subprocess, sys, time
                worker = subprocess.Popen(
                    [sys.executable, "-c", "import time; time.sleep({seconds})"]
                )
                open({str(pid_file)!r}, "w").write(str(worker.pid))
                time.sleep({seconds})
                """
            )
        )

        def worker_pid(timeout=20.0):
            assert wait_until(
                lambda: pid_file.exists() and pid_file.stat().st_size > 0, timeout
            ), "the external command never started"
            return int(pid_file.read_text().strip())

        return f"{sys.executable} {script}", pid_file, worker_pid

    yield make


# --------------------------------------------------------------------------- #
#  Publishing the active cancel event                                          #
# --------------------------------------------------------------------------- #


def test_nothing_is_published_outside_a_run():
    assert current_cancel() is None
    assert is_cancelled() is False


def test_a_run_publishes_its_event_to_the_node_functions():
    """A node function must be able to find the event without being handed it.

    Threading a ``cancel`` parameter through every node signature is not an
    option — the whole node library would have to change.
    """
    seen = {}

    def look_around(**kwargs):
        seen["event"] = current_cancel()
        seen["cancelled"] = is_cancelled()
        return 0.0

    wf = Workflow("published")
    wf.a = Add(x=1, y=2)
    wf._graph.nodes["a"].func = look_around

    event = threading.Event()
    wf._graph.run(cancel=event)

    assert seen["event"] is event
    assert seen["cancelled"] is False


def test_the_event_is_unpublished_when_the_run_ends():
    wf = Workflow("published")
    wf.a = Add(x=1, y=2)
    wf._graph.run(cancel=threading.Event())

    assert current_cancel() is None


def test_the_event_is_unpublished_even_when_the_run_raises():
    wf = Workflow("published")
    wf.a = Add(x=1, y=2)
    wf._graph.nodes["a"].func = lambda **kw: 1 / 0

    with pytest.raises(ZeroDivisionError):
        wf._graph.run(cancel=threading.Event())

    assert current_cancel() is None


def test_a_nested_run_restores_the_outer_event():
    """A higher-order node calls ``pull()`` on a template with no event of its
    own; that must not disarm the Stop button the outer run installed."""
    outer, inner = threading.Event(), threading.Event()

    with publish_cancel(outer):
        with publish_cancel(inner):
            assert current_cancel() is inner
        assert current_cancel() is outer
        with publish_cancel(None):
            assert current_cancel() is outer
    assert current_cancel() is None


def test_the_event_does_not_leak_to_another_thread():
    """Two workflows can run at once; each Stop must reach only its own."""
    event = threading.Event()
    other = {}

    with publish_cancel(event):
        t = threading.Thread(target=lambda: other.setdefault("e", current_cancel()))
        t.start()
        t.join(5)

    assert other["e"] is None


# --------------------------------------------------------------------------- #
#  run_external — the ordinary path                                            #
# --------------------------------------------------------------------------- #


def test_it_returns_what_subprocess_run_would():
    result = run_external("echo hello")

    assert isinstance(result, subprocess.CompletedProcess)
    assert result.returncode == 0
    assert result.stdout.strip() == "hello"


def test_it_captures_stderr_separately():
    result = run_external("echo oops >&2")

    assert result.stdout.strip() == ""
    assert result.stderr.strip() == "oops"


def test_a_failure_is_reported_not_raised():
    """``subprocess.run`` semantics: the caller checks ``returncode``.

    The engine nodes rely on this — they build their own error message out of
    the captured output before raising.
    """
    result = run_external("exit 3")

    assert result.returncode == 3


def test_it_honours_cwd(tmp_path):
    (tmp_path / "marker.txt").write_text("x")
    result = run_external("ls", cwd=str(tmp_path))

    assert "marker.txt" in result.stdout


def test_it_does_not_deadlock_on_large_output():
    """Output goes to temp files, not pipes.

    Nothing drains a pipe while we poll, so an engine writing more than the OS
    pipe buffer — LAMMPS easily does — would block forever on its own output, a
    deadlock ``subprocess.run`` avoids only by dedicating itself to draining.
    """
    n = 200_000
    result = run_external(f"{sys.executable} -c \"print('x' * {n})\"")

    assert len(result.stdout.strip()) == n


def test_an_unset_event_changes_nothing():
    result = run_external("echo fine", cancel=threading.Event())

    assert result.returncode == 0
    assert result.stdout.strip() == "fine"


# --------------------------------------------------------------------------- #
#  run_external — being cancelled                                              #
# --------------------------------------------------------------------------- #


def test_setting_the_event_kills_the_command(launcher):
    """Stop lands while the command runs, rather than waiting it out."""
    command, _, worker_pid = launcher(60)
    event = threading.Event()
    threading.Thread(target=lambda: (worker_pid(), event.set()), daemon=True).start()

    started = time.monotonic()
    with pytest.raises(GraphCancelled):
        run_external(command, cancel=event)

    assert time.monotonic() - started < 30


def test_the_worker_is_killed_not_just_the_launcher(launcher):
    """The reason a process *group* kill is required, checked on the worker pid.

    Signalling only the direct child would orphan the worker, which would then
    run to completion on every core it was given — precisely what pressing Stop
    is supposed to prevent.
    """
    command, _, worker_pid = launcher(60)
    event = threading.Event()
    found = {}

    def stop_once_it_is_up():
        found["pid"] = worker_pid()
        event.set()

    watcher = threading.Thread(target=stop_once_it_is_up, daemon=True)
    watcher.start()

    with pytest.raises(GraphCancelled):
        run_external(command, cancel=event)

    watcher.join(30)
    assert wait_until(lambda: not pid_alive(found["pid"])), (
        "the worker outlived the launcher — only the direct child was killed"
    )


def test_the_exception_names_the_command(launcher):
    command, _, _ = launcher(60)
    event = threading.Event()
    event.set()

    with pytest.raises(GraphCancelled) as excinfo:
        run_external(command, cancel=event, label="LAMMPS (lmp_mpi -in in.lmp)")

    assert "LAMMPS" in str(excinfo.value)


def test_an_already_set_event_stops_almost_at_once(launcher):
    command, _, _ = launcher(60)
    event = threading.Event()
    event.set()

    started = time.monotonic()
    with pytest.raises(GraphCancelled):
        run_external(command, cancel=event)

    assert time.monotonic() - started < 30


def test_it_finds_the_event_without_being_handed_one(launcher):
    """A node calls ``run_external(cmd)`` with no ``cancel=``; the run's event is
    picked up from the thread."""
    command, _, worker_pid = launcher(60)
    event = threading.Event()
    threading.Thread(target=lambda: (worker_pid(), event.set()), daemon=True).start()

    with publish_cancel(event):
        with pytest.raises(GraphCancelled):
            run_external(command)


# --------------------------------------------------------------------------- #
#  kill_process_group                                                          #
# --------------------------------------------------------------------------- #


def test_killing_an_already_dead_process_is_not_an_error():
    proc = subprocess.Popen("true", shell=True, start_new_session=True)
    proc.wait(30)

    kill_process_group(proc)  # must not raise


def test_sigterm_is_tried_before_sigkill():
    """An MPI launcher gets the chance to shut its ranks down in order."""
    script = (
        "import signal,sys,time\n"
        "signal.signal(signal.SIGTERM, lambda *a: sys.exit(7))\n"
        "sys.stdout.write('ready');sys.stdout.flush()\n"
        "time.sleep(60)\n"
    )
    proc = subprocess.Popen(
        [sys.executable, "-c", script],
        stdout=subprocess.PIPE,
        text=True,
        start_new_session=True,
    )
    assert proc.stdout.read(5) == "ready"

    kill_process_group(proc, grace=10.0)

    assert proc.returncode == 7, "the process was SIGKILLed instead of SIGTERMed"


@pytest.mark.slow
def test_a_process_ignoring_sigterm_is_killed_anyway():
    """A wedged job must not hold the Stop button hostage."""
    script = (
        "import signal,sys,time\n"
        "signal.signal(signal.SIGTERM, signal.SIG_IGN)\n"
        "sys.stdout.write('ready');sys.stdout.flush()\n"
        "time.sleep(60)\n"
    )
    proc = subprocess.Popen(
        [sys.executable, "-c", script],
        stdout=subprocess.PIPE,
        text=True,
        start_new_session=True,
    )
    assert proc.stdout.read(5) == "ready"

    kill_process_group(proc, grace=0.5)

    assert proc.poll() is not None
    assert proc.returncode == -signal.SIGKILL


# --------------------------------------------------------------------------- #
#  End to end, through a graph                                                 #
# --------------------------------------------------------------------------- #


def test_a_node_that_shells_out_is_stopped_mid_command(launcher):
    """The whole point, assembled: Stop reaches inside a node that is running.

    With only the between-nodes check, ``b`` would have run its full 60 seconds
    and the run would have noticed the stop just once it was over — the bug this
    module exists to fix.
    """
    command, _, worker_pid = launcher(60)

    wf = Workflow("engine")
    wf.a = Add(x=1, y=2)
    wf.b = Add(x=wf.a, y=1)
    wf.c = Add(x=wf.b, y=1)

    # The node passes no ``cancel=``, exactly as the engine nodes do; it has to
    # find the run's event by itself.
    wf._graph.nodes["b"].func = lambda **kw: run_external(command)

    event = threading.Event()
    threading.Thread(target=lambda: (worker_pid(), event.set()), daemon=True).start()

    started = time.monotonic()
    with pytest.raises(GraphCancelled):
        wf._graph.run(cancel=event)

    assert time.monotonic() - started < 30, "the run waited out the external command"
    assert wf._graph.nodes["a"].last_run_status == NodeStatus.SUCCESS
    # Cancelled, not Failed: nothing went wrong, the user asked for it.
    assert wf._graph.nodes["b"].last_run_status == NodeStatus.CANCELLED
    # ...and so is everything still queued behind it.
    assert wf._graph.nodes["c"].last_run_status == NodeStatus.CANCELLED
    assert NodeStatus.RUNNING not in {
        n.last_run_status for n in wf._graph.nodes.values()
    }


# --------------------------------------------------------------------------- #
#  ForkExecutor — killing work that never leaves the interpreter               #
# --------------------------------------------------------------------------- #
#
#  run_external only helps a node that shells out.  The node this was actually
#  needed for, RunASEMD, spends its time in ``dyn.run(n_steps)`` — a Python loop
#  inside ASE, with no child process to kill.  Running the whole node function
#  in a forked child gives Stop something it can kill.


def _identity(value):
    return value


def _describe(obj):
    """Consume an unpicklable input, hand back a picklable answer."""
    with obj:
        return "lock"


def _returns_a_lock():
    return threading.Lock()


def _pid():
    return os.getpid()


def _boom():
    raise ValueError("node blew up")


def _sleep_forever():
    time.sleep(600)


def _sleeps_ignoring_inputs(**kwargs):
    """Stands in for RunASEMD: a long call in this interpreter, no subprocess."""
    time.sleep(600)


def _big(n_bytes):
    return b"x" * n_bytes


def _unpicklable_failure():
    class Local(Exception):
        """Defined in a function, so pickle cannot find it by qualified name."""

    raise Local("cannot be pickled back to the parent")


def test_the_result_comes_back_from_the_child():
    assert ForkExecutor().submit(_identity, value=[1, 2, 3]).result() == [1, 2, 3]


def test_the_work_really_happens_in_another_process():
    assert ForkExecutor().submit(_pid).result() != os.getpid()


def test_inputs_do_not_have_to_be_picklable():
    """The reason this forks instead of using a ProcessPoolExecutor.

    ``GRACE()`` builds a loaded TensorFlow calculator that its own node
    documents as "neither cheap nor picklable"; a spawned worker could never be
    handed one.  A forked child already has it in memory.
    """
    unpicklable = threading.Lock()
    with pytest.raises((TypeError, AttributeError)):
        pickle.dumps(unpicklable)

    # Takes the unpicklable object, returns something that survives the trip.
    result = ForkExecutor().submit(_describe, obj=unpicklable).result()

    assert result == "lock"


def test_an_unreturnable_result_says_what_to_do_about_it():
    """The one constraint isolation imposes, and the error a user will hit.

    Unhandled this reads "cannot pickle '_thread.lock' object", which says
    nothing about the executor that caused it.
    """
    with pytest.raises(RuntimeError) as excinfo:
        ForkExecutor().submit(_returns_a_lock).result()

    message = str(excinfo.value)
    assert "cannot be returned from the forked worker" in message
    # Both ways in — the node's toggle and an explicitly wired executor.
    assert "Run isolated" in message
    assert "ForkExecutor" in message


def test_a_large_result_does_not_deadlock():
    """An MD trajectory is megabytes of arrays.

    Handed back through a pipe, the child would block writing past the pipe
    buffer while the parent blocked waiting for the child to exit.  The result
    goes through a file for exactly this reason.
    """
    payload = ForkExecutor().submit(_big, n_bytes=8_000_000).result()

    assert len(payload) == 8_000_000


def test_an_exception_in_the_node_propagates_with_its_type():
    with pytest.raises(ValueError, match="node blew up"):
        ForkExecutor().submit(_boom).result()


def test_an_unpicklable_exception_still_reports_its_traceback():
    """Losing the exception type is acceptable; losing the traceback is not."""
    with pytest.raises(RuntimeError) as excinfo:
        ForkExecutor().submit(_unpicklable_failure).result()

    assert "cannot be pickled back to the parent" in str(excinfo.value)


@pytest.mark.slow
def test_stopping_the_run_kills_the_child():
    event = threading.Event()
    future = ForkExecutor(poll_interval=0.05, cancel=event).submit(_sleep_forever)
    child = future._pid
    assert pid_alive(child)

    threading.Timer(0.3, event.set).start()
    started = time.monotonic()
    with pytest.raises(GraphCancelled):
        future.result()

    assert time.monotonic() - started < 30
    assert wait_until(lambda: not pid_alive(child)), "the forked child survived Stop"


def test_a_killed_child_leaves_no_zombie():
    """A GUI session may stop many runs; unreaped children accumulate."""
    event = threading.Event()
    event.set()
    future = ForkExecutor(poll_interval=0.05, cancel=event).submit(_sleep_forever)
    child = future._pid

    with pytest.raises(GraphCancelled):
        future.result()

    # waitpid on an already-reaped child raises; a zombie would return its pid.
    with pytest.raises(ChildProcessError):
        os.waitpid(child, os.WNOHANG)


def test_the_temporary_result_file_is_cleaned_up():
    future = ForkExecutor().submit(_identity, value=1)
    outfile = future._outfile
    future.result()

    assert not os.path.exists(outfile)


def test_a_child_that_dies_without_a_result_is_reported_not_silently_none():
    """A segfault in a calculator must not look like a node returning ``None``."""
    future = ForkExecutor(poll_interval=0.05).submit(_sleep_forever)
    kill_pid_group(future._pid)

    with pytest.raises(RuntimeError, match="without returning a result"):
        future.result()


@pytest.mark.slow
def test_it_picks_up_the_run_event_without_being_configured():
    """Wired into a node's ``executor`` port, it is constructed long before the
    run starts and cannot be handed the event; it reads it from the thread."""
    event = threading.Event()
    threading.Timer(0.3, event.set).start()

    with publish_cancel(event):
        future = ForkExecutor(poll_interval=0.05).submit(_sleep_forever)
        with pytest.raises(GraphCancelled):
            future.result()


@pytest.mark.slow
def test_a_node_using_it_is_stopped_mid_call(monkeypatch):
    """End to end: the RunASEMD case, with the uninterruptible call stubbed.

    ``b`` sleeps in-process with no subprocess anywhere, which is precisely what
    cooperative cancellation cannot stop.  Through the executor it dies, and the
    graph reports it the same way as any other stopped node.
    """
    wf = Workflow("md")
    wf.a = Add(x=1, y=2)
    # executor= on the constructor is what wiring the ForkExecutor node into the
    # port does in the GUI; it is also what creates the port at all.
    wf.b = Add(x=wf.a, y=1, executor=ForkExecutor(poll_interval=0.05))
    wf.c = Add(x=wf.b, y=1)

    event = threading.Event()
    wf._graph.nodes["b"].func = _sleeps_ignoring_inputs

    threading.Timer(1.0, event.set).start()
    started = time.monotonic()
    with pytest.raises(GraphCancelled):
        wf._graph.run(cancel=event)

    assert time.monotonic() - started < 30, "the run waited out the node"
    assert wf._graph.nodes["a"].last_run_status == NodeStatus.SUCCESS
    assert wf._graph.nodes["b"].last_run_status == NodeStatus.CANCELLED
    assert wf._graph.nodes["c"].last_run_status == NodeStatus.CANCELLED


def test_the_child_is_in_its_own_group_before_submit_returns():
    """The guard against Stop killing the Jupyter kernel.

    ``os.setpgid`` in the child alone leaves a window in which the child is
    still in the parent's process group.  A Stop landing in that window resolves
    the group to *ours* and killpg takes down the whole session — under pytest
    that showed up as the run dying at exit code 144, and in the GUI it would be
    the kernel.  So the group must be settled by the time submit() returns.
    """
    future = ForkExecutor(poll_interval=0.05).submit(_sleep_forever)
    try:
        assert os.getpgid(future._pid) != os.getpgrp()
        assert os.getpgid(future._pid) == future._pid
    finally:
        kill_pid_group(future._pid)
        with pytest.raises(RuntimeError):
            future.result()


def test_stopping_immediately_does_not_signal_this_process():
    """The same race, exercised the way the tests originally tripped it: the
    event is already set, so the very first poll kills."""
    event = threading.Event()
    event.set()
    future = ForkExecutor(poll_interval=0.01, cancel=event).submit(_sleep_forever)
    child = future._pid

    with pytest.raises(GraphCancelled):
        future.result()

    # Reaching here at all is the assertion: a killpg of our own group would
    # have terminated the test process instead.
    assert not pid_alive(child)


# --------------------------------------------------------------------------- #
#  Interpreters that cannot fork at all                                        #
# --------------------------------------------------------------------------- #
#
#  os.fork() copies only the calling thread, so a mutex a worker thread held at
#  fork time stays locked in the child forever.  For TensorFlow that is not a
#  theoretical risk: a GRACE relaxation in a forked child deadlocks inside
#  xla::LocalExecutable and never returns, turning a three-second workflow into
#  an unbounded hang.  Refusing to fork is the only honest answer.


@pytest.fixture
def pretend_tensorflow(monkeypatch):
    """Put a stand-in ``tensorflow`` in sys.modules, without importing one."""
    monkeypatch.delenv("AIFLOW_ALLOW_UNSAFE_FORK", raising=False)
    monkeypatch.setitem(sys.modules, "tensorflow", object())


def test_a_clean_interpreter_can_fork():
    """The guard must not misfire: the calphy and LAMMPS nodes that isolation
    was built for have no fork-hostile library loaded, and losing isolation for
    them would be a silent regression."""
    assert fork_unsafe_reason() is None


def test_a_loaded_tensorflow_is_reported_by_name(pretend_tensorflow):
    reason = fork_unsafe_reason()
    assert reason is not None and "TensorFlow" in reason


def test_forking_never_imports_what_it_asks_about(monkeypatch):
    """Asking whether TensorFlow is loaded, or whether torch's threads need
    capping before a fork, must not be what loads it: a library the user's code
    never loaded has no state a fork could break, and importing torch alone
    costs seconds per fork.

    Guarded with a finder for just the modules in question, so it also catches
    ``importlib.import_module`` and ``find_spec`` — and, unlike patching
    ``builtins.__import__``, does not trip over unrelated imports another thread
    or a finalizer happens to make meanwhile.
    """
    monkeypatch.delenv("AIFLOW_ALLOW_UNSAFE_FORK", raising=False)
    watched = {*cancellation._FORK_UNSAFE_MODULES, "torch"}
    for name in watched:
        monkeypatch.delitem(sys.modules, name, raising=False)

    attempts = []  # in the parent; the child's attempts fail its result

    class Refuse(importlib.abc.MetaPathFinder):
        def find_spec(self, name, path=None, target=None):
            if name.partition(".")[0] in watched:
                attempts.append(name)
                raise AssertionError(f"forking imported {name!r}")
            return None

    monkeypatch.setattr(sys, "meta_path", [Refuse(), *sys.meta_path])
    assert fork_unsafe_reason() is None
    assert ForkExecutor().submit(_identity, value=1).result() == 1
    assert attempts == [], f"forking tried to import {attempts}"


class _PretendTorch:
    """Stands in for a loaded torch: keeps an intra-op thread count."""

    def __init__(self, n):
        self.n = n
        self.set_calls = []  # a forked child's calls stay in the child

    def get_num_threads(self):
        return self.n

    def set_num_threads(self, n):
        self.set_calls.append(n)
        self.n = n


def _torch_threads():
    return sys.modules["torch"].get_num_threads()


def test_a_loaded_torch_forks_with_one_thread_and_keeps_its_own(monkeypatch):
    """A worker thread holding a lock at fork time leaves that lock held
    forever in the child, so a loaded torch's pool is capped to one thread for
    the fork, and the parent gets its own count back.  The cap must be the
    parent's: capping only in the child is too late, the pool's threads are
    already gone with their locks."""
    torch = _PretendTorch(8)
    monkeypatch.setitem(sys.modules, "torch", torch)
    assert ForkExecutor().submit(_torch_threads).result() == 1
    assert torch.set_calls == [1, 8]
    assert torch.get_num_threads() == 8


def test_an_explicitly_wired_fork_executor_refuses_rather_than_hangs(
    pretend_tensorflow,
):
    """Wiring the ForkExecutor node is a direct request.  Quietly running
    in-process would substitute something the user did not ask for, and forking
    would wedge the kernel — so it says no, and says why."""
    with pytest.raises(RuntimeError) as excinfo:
        ForkExecutor().submit(_identity, value=1)

    message = str(excinfo.value)
    assert "TensorFlow" in message
    assert "AIFLOW_ALLOW_UNSAFE_FORK" in message


def test_the_escape_hatch_re_enables_forking(pretend_tensorflow, monkeypatch):
    """The check is deliberately conservative; a setup where forking does work
    must not be blocked by it."""
    monkeypatch.setenv("AIFLOW_ALLOW_UNSAFE_FORK", "1")

    assert fork_unsafe_reason() is None
    assert ForkExecutor().submit(_pid).result() != os.getpid()
