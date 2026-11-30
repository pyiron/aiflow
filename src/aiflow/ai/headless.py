"""An :class:`~aiflow.ai.host.AssistantHost` on a plain graph, without Jupyter."""

from __future__ import annotations

import logging
import os
import threading
from collections.abc import Callable, Sequence
from pathlib import Path

from aiflow.core.graph import Graph
from aiflow.core.node import get_node_from_path

logger = logging.getLogger(__name__)

_LEVELS = {
    "debug": logging.DEBUG,
    "info": logging.INFO,
    "warning": logging.WARNING,
    "error": logging.ERROR,
}


class WorkflowHost:
    """The assistant's host for a graph that lives in a script or a service.

    Workflows are saved and loaded as code, in *workflow_dir*.  Messages go to
    the ``aiflow.ai.headless`` logger and destructive calls are declined, unless
    *emit* and *request_confirmation* say otherwise.

    Parameters
    ----------
    graph:
        The graph to edit; a new empty one when omitted.
    workflow_dir:
        Where workflows are saved and loaded.
    nodes_path:
        The node library's location.
    emit:
        ``emit(role, text, **meta)``, called for each message of the
        conversation.
    request_confirmation:
        ``request_confirmation(request)``, called for a destructive call; it
        sets ``request.approved`` and then ``request.event``.
    """

    def __init__(
        self,
        graph: Graph | None = None,
        *,
        workflow_dir: str | os.PathLike = ".",
        nodes_path: str | None = None,
        emit: Callable[..., None] | None = None,
        request_confirmation: Callable[..., None] | None = None,
    ):
        self._graph = graph if graph is not None else Graph()
        self.nodes_path = nodes_path
        self._workflow_dirs = [Path(workflow_dir)]
        self._emit = emit
        self._request_confirmation = request_confirmation
        self._lock = threading.RLock()
        self._running = False
        #: The file the graph was loaded from: saving puts it back beside it.
        self._loaded_from: Path | None = None

    # -- state ------------------------------------------------------------- #

    @property
    def graph(self) -> Graph:
        return self._graph

    @property
    def lock(self) -> threading.RLock:
        return self._lock

    @property
    def is_running(self) -> bool:
        return self._running

    @property
    def workflow_dirs(self) -> Sequence[Path]:
        return self._workflow_dirs

    def run(self):
        """Run the graph; :attr:`is_running` is true meanwhile."""
        self._running = True
        try:
            return self.graph.run()
        finally:
            self._running = False

    # -- editing ----------------------------------------------------------- #

    def log(self, level: str, message: str) -> None:
        logger.log(_LEVELS.get(level, logging.INFO), message)

    def refresh(self) -> None:
        """Nothing is displayed."""

    def add_node(self, node_path: str, label: str) -> None:
        try:
            node = get_node_from_path(node_path, graph=self.graph)
            if node is None:
                raise ImportError(f"could not load {node_path!r}")
            node.label = label
            self.graph.add_node(node)
        except Exception as exc:
            self.log("error", f"add_node {node_path!r} failed: {exc}")

    def clear(self) -> None:
        self._graph = Graph(label=self._graph.label)
        self._loaded_from = None

    def apply_workflow_code(self, code: str) -> None:
        from aiflow.core.workflow_to_graph import workflow_code_to_graph

        try:
            new_graph = workflow_code_to_graph(code)
        except Exception as exc:
            self.log("error", f"applyWorkflowCode failed: {exc}")
            return
        new_graph.label = self._graph.label
        self._graph = new_graph

    # -- files ------------------------------------------------------------- #

    def save_path(self, name: str) -> Path:
        directory = (
            self._loaded_from.parent if self._loaded_from else self._workflow_dirs[0]
        )
        return directory / f"{Path(name).stem}.py"

    def save(self, name: str) -> Path:
        path = self.save_path(name)
        previous = self.graph.label
        self.graph.label = path.stem
        try:
            self.graph.save_as_code(path)
        except Exception:
            self.graph.label = previous
            raise
        self.log("info", f"Saved → {path}")
        return path

    def load(self, name: str) -> None:
        for directory in self._workflow_dirs:
            for filename in (name, f"{name}.py", f"{name}.json"):
                path = directory / filename
                if path.is_file():
                    self._load_file(path)
                    return
        searched = ", ".join(str(d) for d in self._workflow_dirs)
        self.log("warning", f"No workflow {name!r} found in: {searched}")

    def _load_file(self, path: Path) -> None:
        try:
            if path.suffix == ".py":
                graph = Graph.load_from_code(path)
            else:
                graph = Graph.load(str(path))
        except Exception as exc:
            self.log("error", f"[load] failed for {path.name}: {exc}")
            return
        self._graph = graph
        self._loaded_from = path
        self.log("info", f"[load] loaded: {path.name}")

    def roundtrip_workflow(self, path: Path) -> str:
        target = Path(path) / f"{self.graph.label or 'workflow'}.py"
        try:
            self.graph.save_as_code(target)
        except Exception as exc:
            return f"The workflow could not be stored as code: {exc}"
        try:
            reloaded = Graph.load_from_code(target)
        except Exception as exc:
            return str(exc) or repr(exc)
        reloaded.label = self.graph.label
        self._graph = reloaded
        return ""

    # -- conversation ------------------------------------------------------ #

    def emit(self, role: str, text: str, **meta) -> None:
        if self._emit is not None:
            self._emit(role, text, **meta)
        else:
            self.log("info", f"[{role}] {text}")

    def request_confirmation(self, request) -> None:
        if self._request_confirmation is not None:
            self._request_confirmation(request)
        else:
            request.approved = False
            request.event.set()
