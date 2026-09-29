"""
sim_atlas_index.py
==================
In-process Simulation Atlas index backing the sidebar's Nodes section.

Each ``.py`` module under ``nodes_path`` is imported and run through the
sim-atlas ``aiflow`` parser; the resulting records live in a local
:class:`sim_atlas.storage.FileSystemStorage`.  The sidebar reads its function
listings from here (instead of scanning source with ``ast``) and keyword search
runs against the same store.

A module that cannot be imported has no entries in the store — the sidebar
shows its import error instead, just as it shows a syntax error.

The folder/file skeleton of the tree still comes from the filesystem: that is
what the create/rename/delete actions operate on.
"""

from __future__ import annotations

import asyncio
import contextlib
import importlib
import io
import logging
import os
import pathlib
import secrets
import sys
import threading
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any


def _import_sim_atlas_settings() -> None:
    """Import ``sim_atlas.settings`` without it writing a server config.

    The module loads its settings on import, and when no config file exists it
    writes ``.sim_atlas_config.toml`` — with a fresh JWT secret — into the
    working directory, i.e. next to the user's notebook.  Only the server needs
    that secret, so a throwaway one is supplied for the (cached) import.
    """
    if "sim_atlas.settings" in sys.modules:
        return
    key = "SIM_ATLAS_JWT_SECRET"
    had_key = key in os.environ
    if not had_key:
        os.environ[key] = secrets.token_urlsafe(32)
    try:
        importlib.import_module("sim_atlas.settings")
    finally:
        if not had_key:
            os.environ.pop(key, None)


_import_sim_atlas_settings()

from sim_atlas.models import ArtifactType, Filter, NodeMetadata  # noqa: E402
from sim_atlas.storage import FileSystemStorage  # noqa: E402
from sim_atlas.storage.storage_interface import (  # noqa: E402
    NodeAlreadyExistsError,
    NodeDuplicateError,
)
from sim_atlas_toolkit import ToolkitSettings  # noqa: E402
from sim_atlas_toolkit.collector import collect_objects  # noqa: E402
from sim_atlas_toolkit.context import ParseContext  # noqa: E402
from sim_atlas_toolkit.node_store import (  # noqa: E402
    ExecutionResultRequest,
    ExecutionResultResponse,
    NodeRequest,
    NodeResponse,
    NodeResult,
    NodeStatus,
    NodeStore,
)
from sim_atlas_toolkit.parsers import aiflow as aiflow_parser  # noqa: E402
from sim_atlas_toolkit.uploader import upload  # noqa: E402

__all__ = ["LocalSimAtlas", "NodeIndex", "get_index", "module_name_for", "node_kind"]

logger = logging.getLogger(__name__)

#: sim-atlas keyword → (tree ``nodeType``, decorator shown in the sidebar)
_KIND_BY_KEYWORD = {
    "function_node": ("function", "as_function_node"),
    "group_node": ("function", "group_node"),
    "inp_dataclass_node": ("class", "as_inp_dataclass_node"),
    "out_dataclass_node": ("class", "as_out_dataclass_node"),
}


def node_kind(keywords: list[str]) -> tuple[str, str]:
    """``(nodeType, decorator)`` for the sidebar, from a node's sim-atlas keywords."""
    kind = next((k for k in keywords if k in _KIND_BY_KEYWORD), "function_node")
    return _KIND_BY_KEYWORD[kind]


class LocalSimAtlas(NodeStore):
    """A sim-atlas ``NodeStore`` backed by an in-process ``FileSystemStorage``."""

    def __init__(self, path: pathlib.Path | None = None):
        # FileSystemStorage announces itself with print(), which would land in
        # the notebook above the widget.
        with contextlib.redirect_stdout(io.StringIO()):
            self.storage = FileSystemStorage(path)

    async def create_node(self, node: NodeRequest) -> NodeResult:
        data = node.model_dump()
        data["id"] = data.get("id") or data.get("hash")
        data.setdefault("creator_name", "local")
        data.setdefault("creator_email", "local")
        data.setdefault(
            "creation_timestamp", datetime.now(timezone.utc).isoformat()
        )
        try:
            stored = self.storage.create_node(NodeMetadata.model_validate(data))
        except (NodeAlreadyExistsError, NodeDuplicateError) as exc:
            return NodeResult(status=NodeStatus.EXISTS, node=exc.args[0])
        return NodeResult(status=NodeStatus.CREATED, node=stored)

    async def read_node(self, node_id: str) -> NodeResponse | None:
        try:
            return self.storage.read_node(node_id)
        except KeyError:
            return None

    async def create_execution_result(
        self, execution_result: ExecutionResultRequest
    ) -> ExecutionResultResponse:
        # The sidebar index only ever stores node definitions.
        raise NotImplementedError("LocalSimAtlas does not store execution results")

    async def trigger_embed(self) -> None:
        # The local index is keyword-searched only; there is nothing to embed.
        return None


def module_name_for(file_path: str | pathlib.Path, nodes_path: str | pathlib.Path) -> str:
    """Dotted module name of *file_path*, rooted at the ``nodes_path`` package."""
    nodes_root = pathlib.Path(nodes_path).resolve()
    rel = pathlib.Path(file_path).resolve().relative_to(nodes_root.parent)
    return ".".join(rel.with_suffix("").parts)


@dataclass
class _ModuleEntry:
    mtime: float
    #: Tree-data function dicts, in definition order.
    functions: list[dict] = field(default_factory=list)
    #: Import error, when the module could not be imported at all.
    error: str = ""


def _is_node_object(obj: Any) -> bool:
    from core.groups import WorkflowGroupFactory
    from core.node import Node

    return isinstance(obj, WorkflowGroupFactory) or (
        isinstance(obj, type) and issubclass(obj, Node)
    )


def _object_name(obj: Any) -> str:
    return getattr(obj, "group_name", None) or getattr(obj, "__name__", repr(obj))


class NodeIndex:
    """Index of the node modules below *nodes_path* in a local sim-atlas store.

    Every method is thread-safe: a full build runs on a background thread
    while the widget answers single-module requests from the kernel thread.
    """

    def __init__(self, nodes_path: str | pathlib.Path):
        self.nodes_path = pathlib.Path(nodes_path).resolve()
        self.store = LocalSimAtlas()
        self._settings = ToolkitSettings(llm_docstrings="no", embed=False)
        self._modules: dict[str, _ModuleEntry] = {}
        #: node id → modules whose listing refers to it.  An id is dropped
        #: from the store once no module refers to it any more.
        self._refs: dict[str, set[str]] = {}
        self._lock = threading.RLock()
        self._build_thread: threading.Thread | None = None
        self._build_callbacks: list = []
        #: Set once the first full build has finished.
        self.built_once = False

    # -- building ---------------------------------------------------------

    def module_files(self) -> list[pathlib.Path]:
        """The ``.py`` files the sidebar shows under ``nodes_path``."""
        files = []
        for path in sorted(self.nodes_path.rglob("*.py")):
            rel = path.relative_to(self.nodes_path)
            if any(
                p.startswith(".") or p in ("__pycache__", "node_modules")
                for p in rel.parts[:-1]
            ):
                continue
            if path.name.startswith(".") or path.stem.startswith("_"):
                continue
            files.append(path)
        return files

    def build(self) -> None:
        """(Re)index every module, re-importing those changed on disk."""
        try:
            names = []
            for path in self.module_files():
                name = module_name_for(path, self.nodes_path)
                names.append(name)
                try:
                    self.index_file(path)
                except Exception:
                    logger.exception("Indexing %s failed", path)
            with self._lock:
                for gone in set(self._modules) - set(names):
                    self._drop_module(gone)
        finally:
            self.built_once = True

    def build_in_background(self, on_done=None) -> threading.Thread:
        """Run :meth:`build` on a daemon thread, then call *on_done()*.

        While a build is already running no second one starts; *on_done* is
        called when the running one finishes.
        """
        with self._lock:
            if on_done is not None:
                self._build_callbacks.append(on_done)
            if self.is_building:
                return self._build_thread

            def _run():
                self.build()
                with self._lock:
                    callbacks, self._build_callbacks = self._build_callbacks, []
                for callback in callbacks:
                    try:
                        callback()
                    except Exception:
                        logger.exception("NodeIndex on_done callback failed")

            self._build_thread = threading.Thread(
                target=_run, name="sim-atlas-index", daemon=True
            )
            self._build_thread.start()
            return self._build_thread

    @property
    def is_building(self) -> bool:
        return self._build_thread is not None and self._build_thread.is_alive()

    def index_file(self, file_path: str | pathlib.Path, force: bool = False) -> None:
        """Index one module, unless it is unchanged since it was last indexed.

        A module indexed before, or any module when *force* is set, is
        imported afresh rather than taken from ``sys.modules``.
        """
        file_path = pathlib.Path(file_path).resolve()
        name = module_name_for(file_path, self.nodes_path)
        mtime = file_path.stat().st_mtime
        with self._lock:
            entry = self._modules.get(name)
            if entry is not None and entry.mtime == mtime and not force:
                return
            reload = entry is not None or force
            new_entry = _ModuleEntry(mtime=mtime)
            try:
                module = self._import(name, reload=reload)
            except (Exception, SystemExit) as exc:
                new_entry.error = f"Import failed: {type(exc).__name__}: {exc}"
            else:
                new_entry.functions = _run_coroutine(self._parse_module(module))
            self._drop_module(name)
            self._modules[name] = new_entry
            for func in new_entry.functions:
                if func.get("atlasId"):
                    self._refs.setdefault(func["atlasId"], set()).add(name)

    @staticmethod
    def _import(name: str, reload: bool):
        importlib.invalidate_caches()
        if reload:
            # Not importlib.reload: that re-runs the module in its old
            # namespace, so a node deleted from the file would still be listed.
            sys.modules.pop(name, None)
        return importlib.import_module(name)

    async def _parse_module(self, module) -> list[dict]:
        ctx = ParseContext(settings=self._settings, store=self.store)
        functions: list[dict] = []
        for obj in collect_objects(module, recursive="no"):
            # Imports from sibling modules are listed where they are defined.
            if not _is_node_object(obj) or getattr(obj, "__module__", None) != module.__name__:
                continue
            obj_name = _object_name(obj)
            item = {
                "name": obj_name,
                "type": "function",
                "importPath": f"{module.__name__}.{obj_name}",
            }
            try:
                results = await upload(ctx, obj, parsers=[aiflow_parser.parse])
            except Exception as exc:
                item.update(nodeType="error", error=f"{type(exc).__name__}: {exc}")
                functions.append(item)
                continue
            if not results:
                continue
            node = results[0].node
            prefix = module.__name__ + "."
            if (node.python_import or "").startswith(prefix):
                item["name"] = node.python_import[len(prefix):]
                item["importPath"] = node.python_import
            item["nodeType"], item["decorator"] = node_kind(node.keywords)
            item["atlasId"] = node.id
            functions.append(item)
        return functions

    def _drop_module(self, name: str) -> None:
        entry = self._modules.pop(name, None)
        if entry is None:
            return
        for func in entry.functions:
            node_id = func.get("atlasId")
            refs = self._refs.get(node_id)
            if refs is None:
                continue
            refs.discard(name)
            if not refs:
                del self._refs[node_id]
                try:
                    self.store.storage.delete_node(node_id)
                except KeyError:
                    pass

    # -- queries ----------------------------------------------------------

    def functions_for_file(
        self, file_path: str | pathlib.Path, force: bool = False
    ) -> list[dict]:
        """Tree-data function entries for *file_path*, indexing it on demand.

        Returns the same dict shape ``backend_api.list_module_functions`` did —
        ``name``, ``type``, ``decorator``, ``import_path``, ``error`` — so
        callers keep building the sidebar nodes exactly as before.
        """
        file_path = pathlib.Path(file_path)
        self.index_file(file_path, force=force)
        with self._lock:
            entry = self._modules[module_name_for(file_path, self.nodes_path)]
            if entry.error:
                return [
                    {
                        "name": file_path.stem,
                        "type": "error",
                        "decorator": None,
                        "import_path": None,
                        "error": entry.error,
                    }
                ]
            return [
                {
                    "name": f["name"],
                    "type": f.get("nodeType", "function"),
                    "decorator": f.get("decorator", ""),
                    "import_path": f["importPath"],
                    **({"error": f["error"]} if f.get("error") else {}),
                }
                for f in entry.functions
            ]

    def search(self, query: str, limit: int = 25) -> list[NodeResponse]:
        """Keyword (BM25) search over the indexed nodes."""
        with self._lock:
            response = self.store.storage.search(
                query,
                filter=Filter(artifact_type=[ArtifactType.FUNCTION]),
                limit=limit,
            )
        return [item.node for item in response.results.data]


_INDEXES: dict[pathlib.Path, NodeIndex] = {}
_INDEXES_LOCK = threading.Lock()


def get_index(nodes_path: str | pathlib.Path) -> NodeIndex:
    """The shared index for *nodes_path* — every tab lists the same modules."""
    key = pathlib.Path(nodes_path).resolve()
    with _INDEXES_LOCK:
        if key not in _INDEXES:
            _INDEXES[key] = NodeIndex(key)
        return _INDEXES[key]


def _run_coroutine(coro):
    """Run *coro* to completion, also from a thread with a running loop.

    Widget commands arrive on the kernel thread, where ipykernel's event loop
    is already running and ``asyncio.run`` refuses to start another.
    """
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)
    result: dict[str, Any] = {}

    def _target():
        try:
            result["value"] = asyncio.run(coro)
        except BaseException as exc:
            result["error"] = exc

    thread = threading.Thread(target=_target, name="sim-atlas-parse")
    thread.start()
    thread.join()
    if "error" in result:
        raise result["error"]
    return result["value"]
