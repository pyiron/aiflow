"""What the workflow assistant needs from whatever it edits.

The assistant works on a graph that something else owns: the Jupyter widget, or
a plain :class:`~aiflow.ai.headless.WorkflowHost`.  :class:`AssistantHost` lists
exactly what it asks of that owner, so the assistant is written against this
protocol and not against a particular front end.  This module imports nothing
from ``aiflow.gui``.
"""

from __future__ import annotations

import threading
from collections.abc import Sequence
from pathlib import Path
from typing import Protocol, runtime_checkable

from aiflow.core.graph import Graph


def find_workflow_file(name: str, directories: Sequence[Path]) -> Path | None:
    """The workflow file *name* (with or without ``.py``/``.json``) names in
    *directories*, or ``None``.

    *name* comes from the model, so a file counts only if it resolves to
    somewhere inside one of the directories: ``../x.py`` and an absolute path
    elsewhere are not found.
    """
    roots = [d.resolve() for d in directories]
    for directory in directories:
        for filename in (name, f"{name}.py", f"{name}.json"):
            path = directory / filename
            if path.is_file() and any(path.resolve().is_relative_to(r) for r in roots):
                return path
    return None


@runtime_checkable
class AssistantHost(Protocol):
    """The graph the assistant edits, and where it saves, loads and reports.

    The behaviour every host shares is stated once, in
    ``tests/unit/contracts/assistant_host.py``; a new host adds a factory there.
    """

    @property
    def graph(self) -> Graph:
        """The graph being edited.  Read it each time: applying code or loading
        a file may rebind it to a new object."""
        ...

    @property
    def lock(self) -> threading.RLock:
        """Held around every graph mutation, so the assistant's thread and the
        host's own interleave safely."""
        ...

    @property
    def is_running(self) -> bool:
        """Whether a graph run is in progress on this host."""
        ...

    @property
    def workflow_dirs(self) -> Sequence[Path]:
        """Where :meth:`load` looks; the first is the directory a graph that
        was not loaded from a file is saved into."""
        ...

    def save_path(self, name: str) -> Path:
        """The file :meth:`save` would write for *name*."""
        ...

    def log(self, level: str, message: str) -> None:
        """Record *message* where the user can see it."""
        ...

    def refresh(self) -> None:
        """Show the current graph; a host without a display does nothing."""
        ...

    def add_node(self, node_path: str, label: str) -> None:
        """Add the node at the dotted *node_path* under *label* (made unique
        when taken).  A node that cannot be loaded leaves the graph unchanged."""
        ...

    def clear(self) -> None:
        """Empty the graph, keeping its label."""
        ...

    def apply_workflow_code(self, code: str) -> None:
        """Replace :attr:`graph` with the graph *code* builds.  Code that does
        not build one leaves the graph unchanged."""
        ...

    def save(self, name: str) -> Path:
        """Label the graph with the stem of *name*, write it to
        :meth:`save_path` and return that path."""
        ...

    def load(self, name: str) -> None:
        """Replace :attr:`graph` with the workflow *name* in :attr:`workflow_dirs`
        (with or without its ``.py``/``.json`` suffix), see
        :func:`find_workflow_file`.  A workflow that cannot be loaded leaves the
        graph unchanged."""
        ...

    def roundtrip_workflow(self, path: Path) -> str:
        """Store the graph as code under the directory *path*, load it back and
        keep the loaded graph.  Returns ``""`` when it came back, otherwise the
        reason it did not."""
        ...

    def emit(self, role: str, text: str, **meta) -> None:
        """Post one message of the assistant's conversation (*role* such as
        ``"assistant"``, ``"tool"`` or ``"confirm"``)."""
        ...

    def request_confirmation(self, request) -> None:
        """Ask the user to approve the destructive call *request* (a
        ``PendingConfirmation``).  Set ``request.approved`` and then
        ``request.event`` when they answer, now or later."""
        ...
