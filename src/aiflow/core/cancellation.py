"""Stopping work that is already *inside* a node.

:meth:`aiflow.core.graph.Graph.run` checks for cancellation between nodes, which is
enough when a workflow is many short steps.  It is not enough for the case Stop
actually exists for: one node that shells out to LAMMPS, VASP or Quantum
ESPRESSO and does not come back for an hour.  Python cannot interrupt that call
— but it can kill the child process.

Three pieces make that possible:

* the cancel event a run was started with is *published* on a thread-local for
  the duration of the run, so code deep inside a node function can find it
  without every node signature growing a ``cancel`` parameter;
* :func:`run_external` spawns the child in its own process group, watches the
  event while it waits, and kills the whole group if the event is set; and
* :class:`ForkExecutor` does the same for work that never leaves the
  interpreter — an ASE molecular-dynamics loop, a ``calphy`` routine driving
  LAMMPS as a C extension — by running the node function in a forked child that
  can simply be killed.

The process *group* matters.  Engine commands are launched with ``shell=True``,
so the direct child is ``/bin/sh`` and the MPI ranks are its children.
Terminating the shell alone would orphan ``lmp_mpi`` and leave it running to
completion on every core it was given — which is precisely what pressing Stop is
supposed to prevent.

Why *fork* rather than a ``ProcessPoolExecutor``: the arguments are the problem.
A spawned worker needs every input pickled to it, and the calculators these
nodes take are explicitly "neither cheap nor picklable".  A forked child already
has them in memory, so nothing crosses the boundary on the way in and only the
result comes back.  The bill for that shortcut is that the child inherits the
parent's *broken* state too — a calculator with live worker threads, such as
anything built on TensorFlow, deadlocks in the child on its first call, so
:func:`fork_unsafe_reason` says when forking is off the table.

A fourth piece covers the executors we do *not* own.  A node running on a
``SlurmExecutor`` is not a child process at all — it is a job in a queue, and
stopping it means ``scancel``, not a signal.  :func:`submit_and_wait` is the one
place a node waits on any executor, and it asks :func:`stopper_for` how to stop
that particular one; :func:`attach_stopper` is how a library that builds an
executor teaches it.  That keeps every scheduler-specific import out of ``core``.
"""

from __future__ import annotations

import concurrent.futures
import contextlib
import logging
import os
import pickle
import signal
import subprocess
import sys
import tempfile
import threading
import time
import traceback
import weakref

__all__ = [
    "GraphCancelled",
    "current_cancel",
    "is_cancelled",
    "is_detached",
    "publish_cancel",
    "request_detach",
    "kill_process_group",
    "kill_pid_group",
    "run_external",
    "ForkExecutor",
    "fork_unsafe_reason",
    "attach_stopper",
    "stopper_for",
    "submit_and_wait",
]

logger = logging.getLogger(__name__)


class GraphCancelled(RuntimeError):
    """Raised when a run is stopped through the ``cancel`` event.

    Not an error condition: the nodes that already ran keep their results and
    their ``Success``/``LoadedFromCache`` status, and everything still queued is
    left at :attr:`~aiflow.core.node.NodeStatus.CANCELLED`.  Callers are expected to
    catch this and report "stopped" rather than a failure.

    Lives here rather than in ``graph.py`` so that :func:`run_external` can
    raise it without importing the graph machinery.  ``aiflow.core.graph`` re-exports
    it, so ``from aiflow.core import GraphCancelled`` keeps working.
    """

    def __init__(self, node_label: str):
        #: Label of the node the run stopped *before* — or, when raised from
        #: inside a node, a description of the command that was killed.
        self.node_label = node_label
        super().__init__(f"Run stopped before node '{node_label}'")


# --------------------------------------------------------------------------- #
#  Publishing the active cancel event                                          #
# --------------------------------------------------------------------------- #

#: Thread-local, not global: the GUI runs a graph on a dedicated worker thread
#: while the kernel keeps serving the IOLoop on another, and a notebook may run
#: a second workflow at the same time.  Each run's event belongs to its own
#: thread and must not leak into anyone else's.
_active = threading.local()


def current_cancel():
    """The cancel event of the run executing on this thread, or ``None``.

    Node functions can call this to become interruptible.  It returns ``None``
    outside a run — for a workflow executed straight from a script there is
    nobody to press Stop — so callers must handle that rather than assume an
    event exists.
    """
    return getattr(_active, "event", None)


def is_cancelled() -> bool:
    """True if a stop has been requested for the run on this thread.

    The convenience form of :func:`current_cancel`, for the common case of a
    node that loops and wants to bail out between iterations.
    """
    event = current_cancel()
    return event is not None and event.is_set()


#: Marker attribute set on a cancel event by :func:`request_detach`.  An
#: attribute rather than a second event so that every existing holder of the
#: event — node functions calling :func:`is_cancelled`, ``Graph.pull_node``,
#: ``ForkExecutor`` — keeps working untouched: they all want to stop either
#: way, and only the *remote* half of a stop has two possible answers.
_DETACH_ATTR = "_aiflow_detach"


def request_detach(event) -> None:
    """Mark *event* as "end the local run, leave remote work where it is".

    Closing a workflow tab has to let go of the driver thread, but a job that
    is already in a cluster queue must not go with it: it has been
    check-pointed in the database, it may be hours into its allocation, and it
    stays recoverable from the database panel long after the tab is gone.
    Pressing Stop is the opposite case — a user saying they want the work to
    end — and deliberately does not set this.

    Does not set the event itself; the caller still has to.
    """
    if event is not None:
        setattr(event, _DETACH_ATTR, True)


def is_detached(event) -> bool:
    """True if *event* was marked by :func:`request_detach`."""
    return bool(getattr(event, _DETACH_ATTR, False))


@contextlib.contextmanager
def publish_cancel(event):
    """Publish *event* as this thread's cancel event for the duration.

    The previous value is restored on exit, so a nested run cannot strand its
    event on the thread once it finishes.  ``None`` leaves whatever is already
    published alone rather than clearing it: a nested ``pull()`` inside a
    higher-order node passes no event of its own, and must not disarm the Stop
    button the outer run installed.
    """
    if event is None:
        yield
        return
    previous = getattr(_active, "event", None)
    _active.event = event
    try:
        yield
    finally:
        _active.event = previous


# --------------------------------------------------------------------------- #
#  Killing a child process                                                     #
# --------------------------------------------------------------------------- #

#: Seconds a killed process group is given to exit on SIGTERM before SIGKILL.
#: Long enough for an MPI job to tear its ranks down in an orderly way, short
#: enough that a wedged process does not hold the GUI's Stop button hostage.
KILL_GRACE_S = 5.0


def _escalate(pid: int, reaped, grace: float) -> None:
    """SIGTERM the process group led by *pid*, then SIGKILL what ignored it.

    *reaped* is a ``timeout -> bool`` callable that waits that long for the
    process to be gone and says whether it is; the caller supplies it because
    reaping a :class:`subprocess.Popen` and reaping a bare forked pid are not
    the same operation.

    Never raises.  A process that exited on its own between the check and the
    signal is a normal race, not a failure.
    """
    try:
        pgid = os.getpgid(pid)
    except OSError:
        return

    if pgid == os.getpgrp():
        # The child is still in our own group, so killpg would signal this
        # process too — in the GUI, that is the Jupyter kernel committing
        # suicide when the user presses Stop.  Callers put the child in its own
        # group before getting here, so this is a last-resort guard against a
        # race; fall back to signalling the one process we know about.
        for sig in (signal.SIGTERM, signal.SIGKILL):
            try:
                os.kill(pid, sig)
            except OSError:
                return
            if reaped(grace):
                return
        return

    for sig in (signal.SIGTERM, signal.SIGKILL):
        try:
            os.killpg(pgid, sig)
        except OSError:
            return
        if reaped(grace):
            return


def kill_process_group(proc: subprocess.Popen, grace: float = KILL_GRACE_S) -> None:
    """Terminate *proc* and every process it spawned.

    ``proc`` must have been started with ``start_new_session=True`` so that it
    leads its own process group; see the module docstring for why killing the
    group rather than the process is the whole point.

    SIGTERM first so an MPI launcher can shut its ranks down cleanly, SIGKILL
    after *grace* seconds for anything that ignored it.
    """
    if proc.poll() is not None:
        return

    if os.name == "nt":  # pragma: no cover - POSIX is what the engines run on
        # Windows has no process groups in the POSIX sense; this kills the
        # direct child only, which is the best available there.
        try:
            proc.kill()
        except OSError:
            pass
        return

    def reaped(timeout):
        try:
            proc.wait(timeout=timeout)
            return True
        except subprocess.TimeoutExpired:
            return False

    _escalate(proc.pid, reaped, grace)


def kill_pid_group(pid: int, grace: float = KILL_GRACE_S) -> None:
    """Terminate the process group led by *pid*, a child of this process.

    The :func:`os.fork` counterpart of :func:`kill_process_group`: there is no
    ``Popen`` to wait on, so the child is reaped with :func:`os.waitpid`.  Doing
    that matters — an unreaped child stays a zombie for as long as the kernel
    lives, and a GUI session may stop many runs.
    """

    def reaped(timeout):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            try:
                if os.waitpid(pid, os.WNOHANG)[0] != 0:
                    return True
            except ChildProcessError:
                return True  # already reaped elsewhere
            time.sleep(0.02)
        return False

    _escalate(pid, reaped, grace)


def run_external(
    command,
    *,
    cwd=None,
    env=None,
    shell: bool = True,
    text: bool = True,
    poll_interval: float = 0.2,
    cancel=None,
    label: str | None = None,
    **popen_kwargs,
) -> subprocess.CompletedProcess:
    """Run an external command, killable through the run's cancel event.

    A drop-in replacement for ``subprocess.run(..., capture_output=True)`` in a
    node that shells out to a simulation engine.  Two differences:

    * the child leads its own process group, and the whole group is killed if
      the run is stopped; and
    * :class:`GraphCancelled` is raised when that happens, so the node is
      reported as *Cancelled* rather than *Failed* — nothing went wrong, the
      user asked for it.

    Output goes to temporary files rather than pipes.  With pipes, nothing drains
    them while we poll, so an engine that writes more than the OS pipe buffer
    (LAMMPS easily does) would block forever on its own output — a deadlock that
    ``subprocess.run`` avoids only because it dedicates itself to draining.

    Parameters
    ----------
    command :
        Passed straight to ``Popen``; a string when ``shell`` is true.
    cancel :
        The event to watch.  Defaults to :func:`current_cancel`, so a node
        running inside a graph needs to pass nothing.  When there is no event at
        all this simply waits, behaving exactly like ``subprocess.run``.
    label :
        What to call this command in the ``GraphCancelled`` message.  Defaults
        to the command itself, truncated.

    Returns
    -------
    subprocess.CompletedProcess
        With ``stdout`` and ``stderr`` captured, exactly as ``subprocess.run``
        would return them.  The return code is *not* checked.

    Raises
    ------
    GraphCancelled
        If the event was set while the command was running.
    """
    if cancel is None:
        cancel = current_cancel()

    mode = "w+" if text else "w+b"
    with (
        tempfile.TemporaryFile(mode=mode) as out,
        tempfile.TemporaryFile(mode=mode) as err,
    ):
        proc = subprocess.Popen(
            command,
            cwd=cwd,
            env=env,
            shell=shell,
            stdout=out,
            stderr=err,
            universal_newlines=text,
            # The reason any of this works — see the module docstring.
            start_new_session=(os.name != "nt"),
            **popen_kwargs,
        )

        cancelled = False
        while True:
            try:
                proc.wait(timeout=poll_interval)
                break
            except subprocess.TimeoutExpired:
                if cancel is not None and cancel.is_set():
                    kill_process_group(proc)
                    cancelled = True
                    break

        out.seek(0)
        err.seek(0)
        stdout, stderr = out.read(), err.read()

    if cancelled:
        raise GraphCancelled(label or f"external command {str(command)[:60]!r}")

    return subprocess.CompletedProcess(
        args=command, returncode=proc.returncode, stdout=stdout, stderr=stderr
    )


# --------------------------------------------------------------------------- #
#  Running a node function where it can be killed                              #
# --------------------------------------------------------------------------- #

#: Modules that make :func:`os.fork` unusable once they are loaded, mapped to
#: the sentence the user is shown.  ``os.fork`` copies only the calling thread,
#: so any mutex a worker thread held at fork time stays locked forever in the
#: child.  For a pure-Python library that is a theoretical risk; for these it is
#: what actually happens — a GRACE relaxation in a forked child deadlocks in
#: ``xla::LocalExecutable::AsyncCallAndBlockHostUntilDone`` and never returns.
#:
#: Membership is checked by *name in* :data:`sys.modules`, never by importing:
#: asking whether TensorFlow is loaded must not be what loads it.
_FORK_UNSAFE_MODULES = {
    "tensorflow": "TensorFlow is loaded in this kernel (a GRACE engine loads it)",
    "jaxlib": "JAX is loaded in this kernel",
}

#: Set this to run isolated nodes in a forked child anyway.  The check below is
#: deliberately conservative, and a setup where forking does work — a different
#: platform, a TensorFlow build that never starts its XLA host stream — should
#: not be blocked by it.
_ALLOW_UNSAFE_FORK_ENV = "AIFLOW_ALLOW_UNSAFE_FORK"


def fork_unsafe_reason() -> str | None:
    """Why this interpreter cannot fork, or ``None`` if it can.

    Isolation is worth having only while it is *safe*: a node that hangs forever
    in a deadlocked child is strictly worse than one that runs to completion and
    cannot be stopped.  Callers use this to decline the fork and say why —
    see :meth:`aiflow.core.node.FunctionNode._executor_for_this_run`.

    Cheap enough to call per node: a couple of dict lookups against
    :data:`sys.modules`, and nothing is imported.
    """
    if os.environ.get(_ALLOW_UNSAFE_FORK_ENV):
        return None

    for module, reason in _FORK_UNSAFE_MODULES.items():
        if module in sys.modules:
            return reason

    # A GPU or Metal context belongs to the process that created it and cannot
    # be used from a forked child.  Only worth checking once torch is loaded,
    # and only through the module already in sys.modules.
    torch = sys.modules.get("torch")
    if torch is not None:
        try:
            if torch.cuda.is_initialized():
                return "a CUDA context is active in this kernel"
        except Exception:  # pragma: no cover - torch without a cuda submodule
            pass

    return None


class _ForkFuture:
    """The handle :class:`ForkExecutor` hands back; only ``result()`` is used.

    Deliberately not a :class:`concurrent.futures.Future`.  A real Future
    promises ``cancel()``, ``done()`` and callbacks, none of which this can
    honour, and :meth:`aiflow.core.node.FunctionNode.execute` calls nothing but
    ``result()``.
    """

    def __init__(self, pid: int, outfile: str, cancel, poll_interval: float, label):
        self._pid = pid
        self._outfile = outfile
        self._cancel = cancel
        self._poll = poll_interval
        self._label = label

    def _wait(self):
        """Reap the child, killing it if the run is stopped first."""
        while True:
            try:
                reaped, status = os.waitpid(self._pid, os.WNOHANG)
            except ChildProcessError:  # pragma: no cover - reaped by someone else
                return None
            if reaped != 0:
                return status
            if self._cancel is not None and self._cancel.is_set():
                kill_pid_group(self._pid)
                return "cancelled"
            time.sleep(self._poll)

    def result(self, timeout=None):
        try:
            status = self._wait()
            if status == "cancelled":
                raise GraphCancelled(self._label)

            try:
                with open(self._outfile, "rb") as fh:
                    payload = fh.read()
            except OSError:  # pragma: no cover - tempdir vanished
                payload = b""

            if not payload:
                # The child died without writing: a segfault in the calculator,
                # an OOM kill, or a fork that could not survive its inherited
                # locks.  Say which, because "returned None" would be a much
                # worse lie than an error.
                raise RuntimeError(
                    f"The forked worker for {self._label} exited without "
                    f"returning a result (wait status {status}). It was killed "
                    f"or crashed; run the node without an executor to see the "
                    f"failure directly."
                )

            kind, value = pickle.loads(payload)
            if kind == "ok":
                return value
            raise value
        finally:
            try:
                os.unlink(self._outfile)
            except OSError:
                pass


class ForkExecutor:
    """Run each call in a forked child, so that Stop can kill it outright.

    Wire this into a node's ``executor`` port to make an otherwise
    uninterruptible node stoppable.  Cooperative cancellation cannot help a node
    that spends an hour inside ``dyn.run(n_steps)`` or a ``calphy`` routine:
    Python has no way to interrupt a call in progress, and the work is not a
    subprocess that :func:`run_external` could kill.  Running it in a child
    process makes it killable, at the cost of a fork per call.

    The child is forked rather than spawned so that unpicklable inputs — a
    loaded LAMMPS potential, a ``calphy`` job — need not cross the process
    boundary; see the module docstring.  Only the *return value* comes back, so
    it does have to be picklable.  For the nodes this exists for that means
    arrays and dataclasses, which are; a node returning a live widget or an open
    file handle is not a candidate.

    Not every input survives being forked *away from*, either.  A calculator
    backed by TensorFlow or an initialised GPU context has worker threads whose
    mutexes stay locked in the child, and the first call into it never returns —
    :func:`fork_unsafe_reason` detects that case and :meth:`submit` refuses
    rather than hanging.

    POSIX only.  There is no ``fork`` on Windows, and pretending to isolate
    while actually running inline would quietly promise a Stop that could never
    work.
    """

    def __init__(self, poll_interval: float = 0.1, cancel=None):
        #: How often the parent checks whether the run was stopped.
        self.poll_interval = poll_interval
        #: Explicit event, for use outside a graph run.  Normally ``None``, and
        #: the run's own event is picked up from the thread at submit time.
        self.cancel = cancel

    def submit(self, fn, /, *args, **kwargs) -> _ForkFuture:
        if not hasattr(os, "fork"):  # pragma: no cover - POSIX in CI and in use
            raise RuntimeError(
                "ForkExecutor needs os.fork(), which Windows does not have. "
                "Remove the executor to run this node in-process (it will then "
                "run to completion even if the run is stopped)."
            )

        reason = fork_unsafe_reason()
        if reason is not None:
            # Loud, because getting here means the executor was *wired* — the
            # isolate flag declines and falls back long before this.  Silently
            # running in-process would substitute something the user did not
            # ask for; forking would hang the kernel until they press Stop.
            raise RuntimeError(
                f"ForkExecutor cannot be used here: {reason}, and a forked "
                f"child deadlocks the first time it touches that library. "
                f"Remove the ForkExecutor from this node (it will then run in "
                f"this process, and Stop will not interrupt it), or set "
                f"{_ALLOW_UNSAFE_FORK_ENV}=1 to fork anyway."
            )

        cancel = self.cancel if self.cancel is not None else current_cancel()
        label = getattr(fn, "__name__", None) or "the node"

        # A file, not a pipe: an MD trajectory is megabytes of arrays, and a
        # child writing more than the pipe buffer would block forever waiting
        # for a parent that is itself blocked waiting for the child.  Same
        # deadlock run_external avoids the same way.
        fd, outfile = tempfile.mkstemp(prefix="aiflow-fork-")
        os.close(fd)

        # Limit thread pools to 1 before forking to prevent mutex deadlocks in
        # the child.  os.fork() copies only the main thread; any worker thread
        # that held a lock at fork time is dead in the child, leaving its mutex
        # permanently locked.  Reducing pools to 1 removes those worker threads.
        # Limits are applied immediately (not via a context manager), then
        # restored in the parent only — the child inherits the limited state.
        _blas_ctx = None
        try:
            from threadpoolctl import threadpool_limits as _tpl

            _blas_ctx = _tpl(limits=1)  # applies in __init__, not __enter__
        except ImportError:
            pass

        # Only a torch the parent has already loaded can hold a thread pool;
        # importing it here would create the state this guards against.  A
        # torch another thread is still importing may lack these functions
        # (AttributeError); it has no pool yet either.
        _torch_n = None
        _torch_mod = sys.modules.get("torch")
        if _torch_mod is not None:
            try:
                n = _torch_mod.get_num_threads()
                _torch_mod.set_num_threads(1)
                _torch_n = n  # restore only what was capped
            except (AttributeError, RuntimeError):
                pass

        pid = os.fork()

        if pid != 0:  # parent only — restore thread pools
            if _blas_ctx is not None:
                try:
                    _blas_ctx.unregister()  # restores original per-library counts
                except AttributeError:
                    pass
            if _torch_n is not None:
                try:
                    _torch_mod.set_num_threads(_torch_n)
                except RuntimeError:
                    pass

        if pid == 0:
            self._child(fn, args, kwargs, outfile, label)  # never returns

        # Both sides move the child into its own process group, and whichever
        # runs first wins.  Doing it only in the child leaves a window in which
        # the child is still in *our* group, and a Stop landing in that window
        # would killpg the group we are in — the Jupyter kernel.  This is the
        # standard idiom for exactly that race; EACCES means the child got
        # there first, EPERM/ESRCH that it has already exited.
        try:
            os.setpgid(pid, pid)
        except OSError:
            pass

        return _ForkFuture(pid, outfile, cancel, self.poll_interval, label)

    @staticmethod
    def _dump_error(exc) -> bytes:
        """Pickle *exc* for the parent, degrading to its traceback if it cannot.

        Not every exception survives pickling — some carry open handles or C
        objects, and one defined inside a function cannot be found by name.
        Losing the exception's type is much better than losing the traceback,
        which is the part the user needs.
        """
        try:
            return pickle.dumps(("err", exc))
        except Exception:
            return pickle.dumps(("err", RuntimeError(traceback.format_exc())))

    @classmethod
    def _child(cls, fn, args, kwargs, outfile, label):  # pragma: no cover
        """Compute in the child and exit; never returns to the caller.

        Coverage cannot see this: it runs in a process that leaves through
        ``os._exit``.  The tests assert on what comes back instead.
        """
        try:
            # Its own process group, so the parent can kill this child and
            # anything it goes on to spawn — an MPI job, a shelled-out engine —
            # with a single killpg rather than orphaning the grandchildren.
            # setpgid rather than setsid, and the parent does it too: see the
            # note in submit() about the race this closes.
            try:
                os.setpgid(0, 0)
            except OSError:
                pass

            try:
                value = fn(*args, **kwargs)
            except BaseException as exc:
                payload = cls._dump_error(exc)
            else:
                try:
                    payload = pickle.dumps(("ok", value))
                except Exception as exc:
                    # The one constraint isolation imposes, and worth an
                    # explanation: unhandled, this surfaces as a bare "cannot
                    # pickle '_thread.lock'" from a node that looked fine.
                    payload = cls._dump_error(
                        RuntimeError(
                            f"{label} ran to completion, but its result cannot "
                            f"be returned from the forked worker: {exc}. Turn "
                            f"off 'Run isolated' for this node (or remove its "
                            f"ForkExecutor) — a node that returns a live object "
                            f"(a widget, an open file, a loaded calculator) "
                            f"cannot be isolated in a process."
                        )
                    )

            with open(outfile, "wb") as fh:
                fh.write(payload)
                fh.flush()
                os.fsync(fh.fileno())
        finally:
            # _exit, not sys.exit: this process inherited the parent's open ZMQ
            # sockets and IOPub buffers, and running atexit handlers or flushing
            # those would send duplicate traffic to the notebook front end.
            os._exit(0)


# --------------------------------------------------------------------------- #
#  Stopping work on an executor we did not write                               #
# --------------------------------------------------------------------------- #

#: Executor object -> zero-argument callable that stops its running work.
#: Weak, so registering a stopper never keeps an executor (and the queue
#: connection or worker pool behind it) alive past its last real reference.
_stoppers: "weakref.WeakKeyDictionary" = weakref.WeakKeyDictionary()


def attach_stopper(executor, stopper) -> None:
    """Teach aiflow how to stop work running on *executor*.

    For executors we do not own and cannot subclass.  The node library builds
    them and knows what stopping means — for executorlib's cluster executors it
    is ``terminate_tasks_in_cache``, which ``scancel``s through pysqa — so the
    knowledge is registered from there and ``core`` stays free of any scheduler
    import.

    *stopper* takes no arguments and is called at most once per stopped run,
    from the thread that is waiting on the node.  Executors that can stop
    themselves should expose a ``stop()`` method instead; that is checked first.
    """
    try:
        _stoppers[executor] = stopper
    except TypeError:
        # Not weak-referenceable.  Rare, and only costs the honest "cannot
        # interrupt" message rather than a crash halfway through a Stop.
        logger.debug("Cannot attach a stopper to %r", type(executor).__name__)


def stopper_for(executor):
    """The callable that stops work on *executor*, or ``None`` if there is none.

    ``executor.stop`` wins over a registered stopper: an executor that knows how
    to stop itself — :class:`ForkExecutor` — knows better than anything we could
    attach from outside.
    """
    own = getattr(executor, "stop", None)
    if callable(own):
        return own
    try:
        return _stoppers.get(executor)
    except TypeError:  # pragma: no cover - unhashable executor
        return None


def _submit(executor, fn, kwargs, submit_kwargs=None):
    """``executor.submit(fn, **kwargs)``, with our own plumbing merged in.

    *submit_kwargs* are aiflow's, not the caller's — this is how
    :func:`aiflow.core.remote_cache.executorlib_submit_kwargs` gets its
    ``resource_dict`` to an executorlib executor.  A key that collides with one
    of the function's own parameters is dropped rather than shadowing it; the
    node is the caller's, the plumbing is ours.
    """
    if submit_kwargs:
        submit_kwargs = {k: v for k, v in submit_kwargs.items() if k not in kwargs}
    return executor.submit(fn, **kwargs, **(submit_kwargs or {}))


def submit_detached(executor, fn, kwargs, *, label: str, submit_kwargs=None):
    """Hand ``fn(**kwargs)`` to *executor* and return without waiting for it.

    The non-modal counterpart of :func:`submit_and_wait`, for work that outlives
    this run: a cluster job writes its own result into the executor's cache
    directory, so the future is of no use to anybody here and is deliberately
    dropped.  Only meaningful for such an executor —
    :func:`aiflow.core.remote_cache.run_on_executor` is what decides that, and waits
    instead when the result would only live in memory.
    """
    logger.debug(
        "Submitting '%s' to %s without waiting", label, type(executor).__name__
    )
    return _submit(executor, fn, kwargs, submit_kwargs)


def submit_and_wait(
    executor, fn, kwargs, *, label: str, poll: float = 0.1, submit_kwargs=None
):
    """Run ``fn(**kwargs)`` on *executor* and return its result, honouring Stop.

    The single place a node waits on an executor, so that every executor gets
    the same three-step answer to a Stop:

    1. ``future.cancel()`` — enough when the work is still *queued*, and the
       only thing that works for a SLURM job that has not started yet.
    2. a stopper from :func:`stopper_for` — ``scancel`` for a cluster executor,
       a killed process group for :class:`ForkExecutor`.
    3. neither, in which case say so and **keep waiting**.

    An event marked by :func:`request_detach` skips straight past 1 and 2: the
    driver lets go of the future and the work carries on wherever it is.  That
    is what closing a tab does to a job in a cluster queue.

    Step 3 is deliberate.  A ``ThreadPoolExecutor`` cannot be interrupted, and
    walking away from a future that is still going to write into the node's
    output port would corrupt the graph long after the user thought they had
    stopped it.  Waiting is slower but honest, and the warning tells the user
    what to change — turn on *Run isolated* — so the next Stop does work.

    With no cancel event published there is nobody to press Stop, so this is
    exactly ``executor.submit(fn, **kwargs).result()`` and behaves as before.

    *submit_kwargs* are passed to ``executor.submit`` alongside the function's
    own arguments — see :func:`_submit`.
    """
    cancel = current_cancel()
    future = _submit(executor, fn, kwargs, submit_kwargs)
    if cancel is None:
        return future.result()

    warned = False
    while True:
        try:
            # ForkExecutor's future ignores the timeout and watches the cancel
            # event itself, which is fine: it raises GraphCancelled from here.
            return future.result(timeout=poll)
        except concurrent.futures.TimeoutError:
            pass

        if not cancel.is_set():
            continue

        if is_detached(cancel):
            # Neither cancelling the future nor the stopper: both of those end
            # the submitted job, and the whole point of a detach is that the
            # job outlives the thread that was waiting on it.
            logger.info(
                "Letting go of '%s' on %s — the submitted work is left running.",
                label,
                type(executor).__name__,
            )
            raise GraphCancelled(label)

        cancel_future = getattr(future, "cancel", None)
        if callable(cancel_future) and cancel_future():
            raise GraphCancelled(label)  # never started; nothing to kill

        stopper = stopper_for(executor)
        if stopper is not None:
            try:
                stopper()
            except Exception:
                # A stopper that fails must not turn a Stop into a traceback;
                # the run is ending either way, and the log says what happened.
                logger.warning(
                    "Stopping '%s' on %s failed",
                    label,
                    type(executor).__name__,
                    exc_info=True,
                )
            raise GraphCancelled(label)

        if not warned:
            warned = True
            logger.warning(
                "'%s' is running on a %s, which cannot interrupt work already "
                "in progress; waiting for it to finish. Turn on 'Run isolated' "
                "for this node to make it stoppable.",
                label,
                type(executor).__name__,
            )
