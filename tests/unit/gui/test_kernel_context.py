"""Worker threads have to carry the kernel's contextvars.

ipykernel 7 keeps the parent message header of the executing cell in
ContextVars (``shell_parent``).  A plain ``threading.Thread`` starts with an
empty context, so every widget traitlet assignment from a worker — the log
panel, the node-status badges, the output panel — used to die with
``LookupError: <ContextVar name='shell_parent' ...>``.  These tests pin the
snapshot/restore helpers that keep the parent header reachable off-thread.
"""

import contextvars
import threading

import pytest

from aiflow.gui.gui_utilities import capture_kernel_context, kernel_thread


#: Stands in for ipykernel's ``shell_parent``: no default, so ``get()`` raises.
shell_parent = contextvars.ContextVar("shell_parent")


def _read_in(thread_factory) -> tuple:
    """Return ``(value, error)`` as seen by a worker built by *thread_factory*."""
    seen = {}

    def work():
        try:
            seen["value"] = shell_parent.get()
        except LookupError as exc:
            seen["error"] = exc

    thread = thread_factory(work)
    thread.start()
    thread.join(timeout=5)
    assert not thread.is_alive()
    return seen.get("value"), seen.get("error")


def test_bare_thread_loses_the_parent_header():
    """The failure mode being fixed — kept so the test above means something."""
    shell_parent.set({"msg_id": "cell-1"})

    value, error = _read_in(lambda fn: threading.Thread(target=fn))

    assert value is None
    assert isinstance(error, LookupError)


def test_kernel_thread_keeps_the_parent_header():
    shell_parent.set({"msg_id": "cell-1"})

    value, error = _read_in(lambda fn: kernel_thread(fn, name="test-worker"))

    assert error is None
    assert value == {"msg_id": "cell-1"}


def test_kernel_thread_passes_args_and_kwargs():
    got = {}

    thread = kernel_thread(
        lambda *a, **kw: got.update(args=a, kwargs=kw),
        args=(1, 2),
        kwargs={"sleep_time": 0.0},
    )
    thread.start()
    thread.join(timeout=5)

    assert got == {"args": (1, 2), "kwargs": {"sleep_time": 0.0}}


def test_restore_is_reusable_across_concurrent_threads():
    """``Context.run`` cannot be entered twice; the snapshot form can.

    The AI tool bridge is a ``ThreadingMixIn`` server, so several handler
    threads may restore the same snapshot at the same time.
    """
    shell_parent.set({"msg_id": "cell-1"})
    restore = capture_kernel_context()

    barrier = threading.Barrier(3, timeout=5)
    seen = []

    def work():
        restore()
        barrier.wait()  # hold all workers inside the restored context at once
        seen.append(shell_parent.get())

    threads = [threading.Thread(target=work) for _ in range(3)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=5)
        assert not t.is_alive()

    assert seen == [{"msg_id": "cell-1"}] * 3


def test_restore_does_not_leak_into_the_capturing_thread():
    """A snapshot taken before a change must not undo it for the main thread."""
    shell_parent.set({"msg_id": "cell-1"})
    restore = capture_kernel_context()
    shell_parent.set({"msg_id": "cell-2"})

    _read_in(lambda fn: threading.Thread(target=lambda: (restore(), fn())))

    assert shell_parent.get() == {"msg_id": "cell-2"}


@pytest.mark.parametrize("daemon", [True, False])
def test_daemon_flag_is_honoured(daemon):
    thread = kernel_thread(lambda: None, daemon=daemon)
    assert thread.daemon is daemon


# --------------------------------------------------------------------------- #
#  The site the bug was reported from                                          #
# --------------------------------------------------------------------------- #


def test_the_run_worker_can_reach_the_parent_header(tmp_path):
    """Clicking Run must not strand the worker in an empty context.

    Everything the run reports — ``_add_log_entry``, ``_push_node_status``,
    ``_set_mime_output`` — is a widget traitlet assignment made from this
    thread, and on ipykernel 7 each one publishes a comm message that looks up
    ``shell_parent``.
    """
    from aiflow.core import Workflow
    from aiflow.gui.flow_widget import PyironFlowWidget
    from aiflow.gui.reactflow import ReactFlowWidget

    from fixtures.nodes import Add

    wf = Workflow("chain")
    wf.a = Add(x=1, y=2)

    widget = PyironFlowWidget(
        workflow_path=str(tmp_path),
        nodes_path="pyiron_nodes",
        wf=wf,
        flow_widget=ReactFlowWidget(),
    )

    shell_parent.set({"msg_id": "cell-1"})

    # ``_add_log_entry`` is called on the main thread too — while the canvas is
    # being prepared — so record who called and assert on the worker's entry.
    seen = {}
    original = widget._add_log_entry

    def spy(level, message):
        seen.setdefault(threading.current_thread().name, shell_parent.get(None))
        return original(level, message)

    widget._add_log_entry = spy
    widget._dispatch_node_command("run", "a")

    thread = widget._run_thread
    assert thread is not None
    thread.join(30)
    assert not thread.is_alive()

    assert "aiflow-run" in seen, "the worker never logged — spy missed the thread"
    assert seen["aiflow-run"] == {"msg_id": "cell-1"}
