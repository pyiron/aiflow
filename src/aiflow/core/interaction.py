"""Asking the user from inside a running node.

A node declared ``interactive=True`` calls :func:`ask`.  Who answers is the
*host* of the run: the GUI widget, a test's scripted host, or, with none and a
terminal or notebook at hand, the console.  A host is set for a thread with
:func:`use_host`; an interactive node runs on the thread of the run, never on an
executor, so it sees it.

An answer is a value the node returns, so what is downstream of it is keyed by
that value (:class:`aiflow.core.identity.Keys`).
"""

from __future__ import annotations

import contextlib
import contextvars
import sys
from dataclasses import dataclass
from typing import Any, Protocol

from aiflow.core.node import NodeStatus
from aiflow.core.remote_cache import current_run_node
from aiflow.core.widgets import Widget


class InteractionUnavailable(RuntimeError):
    """An interactive node ran with nobody to ask."""


@dataclass(frozen=True)
class Request:
    """A question: its *prompt*, the *widget* the answer is read with, the
    *payload* to show next to it (a value from upstream) and the label of the
    *node* that asks."""

    prompt: str
    widget: Widget | None = None
    payload: Any = None
    node: str | None = None


class InteractionHost(Protocol):
    def ask(self, request: Request) -> Any:
        """The user's answer, already valid for ``request.widget``."""


_host: contextvars.ContextVar[InteractionHost | None] = contextvars.ContextVar(
    "aiflow_interaction_host", default=None
)


@contextlib.contextmanager
def use_host(host: InteractionHost):
    """Let *host* answer the questions asked on this thread."""
    token = _host.set(host)
    try:
        yield host
    finally:
        _host.reset(token)


class ConsoleHost:
    """Asks on the terminal, or in a notebook, with ``input()``; asks again
    until the widget accepts the answer."""

    def ask(self, request: Request) -> Any:
        if request.payload is not None:
            print(request.payload)
        while True:
            text = input(f"{request.prompt} ")
            if request.widget is None:
                return text
            try:
                return request.widget.parse(text)
            except ValueError as error:
                print(error)


def _console_available() -> bool:
    """Whether ``input()`` has someone to ask: a terminal, or an IPython shell
    (a notebook kernel).  Merely having imported IPython is not one."""
    ipython = sys.modules.get("IPython")
    if ipython is not None and ipython.get_ipython() is not None:
        return True
    return bool(sys.stdin and sys.stdin.isatty())


def ask(prompt: str, widget: Widget | None = None, payload: Any = None) -> Any:
    """Ask the user *prompt* and return the answer, read with *widget* (text
    without one).  While it waits, the asking node shows as waiting for input.

    Raises:
        InteractionUnavailable: no host is set and there is no console.
    """
    host = _host.get()
    if host is None:
        if not _console_available():
            raise InteractionUnavailable(
                f"cannot ask {prompt!r}: no interaction host is set and there is "
                f"no terminal or notebook to ask on"
            )
        host = ConsoleHost()
    run = current_run_node()
    request = Request(prompt, widget, payload, run.node.label if run else None)
    if run is None:
        return host.ask(request)
    run.graph._set_status(run.node, NodeStatus.WAITING_FOR_INPUT)
    try:
        return host.ask(request)
    finally:
        run.graph._set_status(run.node, NodeStatus.RUNNING)
