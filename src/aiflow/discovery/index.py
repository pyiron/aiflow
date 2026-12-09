"""
index.py
========
In-process Simulation Atlas index backing the sidebar's Nodes section.

Each ``.py`` module under ``nodes_path`` is imported and run through the
sim-atlas-toolkit pipeline with aiflow's parser
(:class:`aiflow.discovery.parser.AiflowParser`); the resulting records live in a
local :class:`sim_atlas.storage.FileSystemStorage`.  The sidebar reads its function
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
import datetime as dt
import importlib
import io
import logging
import pathlib
import sys
import threading
from dataclasses import dataclass, field
from typing import Any

from sim_atlas.domain.records import NodeMetadata
from sim_atlas.search.queries import Filter
from sim_atlas.storage import FileSystemStorage
from sim_atlas.storage.storage_interface import (
    NodeAlreadyExistsError,
    NodeDuplicateError,
)
from sim_atlas_models import (
    ArtifactType,
    ExecutionResultRequest,
    ExecutionResultResponse,
    NodeRequest,
    NodeResponse,
)
from sim_atlas_toolkit import ToolkitSettings
from sim_atlas_toolkit.collector import collect_objects
from sim_atlas_toolkit.context import ParseContext
from sim_atlas_toolkit.node_store import NodeResult, NodeStatus, NodeStore
from sim_atlas_toolkit.pipeline import run_pipeline
from sim_atlas_toolkit.plugin import content_hash

from aiflow.discovery.parser import AiflowParser
from aiflow.discovery.sources import (
    CatalogHit,
    NodeSource,
    node_kind,
)

__all__ = [
    "LocalIndexSource",
    "LocalSimAtlas",
    "NodeIndex",
    "get_index",
    "module_name_for",
    "node_kind",
]

logger = logging.getLogger(__name__)
# The pipeline logs every node it fails to parse, with its traceback; the index
# shows that error on the node's row.  Unless logging is configured, Python
# would print each one to stderr, i.e. into the notebook.  Deliberately, this
# keeps every record of the pipeline's logger off stderr then; configured
# handlers still receive them.
logging.getLogger("sim_atlas_toolkit.pipeline").addHandler(logging.NullHandler())

#: Stamped on every record this index stores.  Nothing here is ever pushed to
#: a server, so the name only has to be recognisable in a dump.
_LOCAL_CREATOR = {"creator_name": "aiflow", "creator_email": "local"}


def _compose(request: NodeRequest) -> NodeMetadata:
    """The stored record of *request*, filled in as a sim-atlas server fills it.

    Content-addressable id and hash, creator, timestamp: a node stored here is
    stamped as the same node uploaded to a catalog would be.
    """
    source_hash = content_hash(request.source_code)
    return NodeMetadata.model_validate(
        request.model_dump()
        | _LOCAL_CREATOR
        | {
            "id": request.id or source_hash,
            "hash": request.hash or source_hash,
            "creation_timestamp": dt.datetime.now(dt.UTC).isoformat(),
            "brief_description": request.brief_description or "",
            "description": request.description or "",
        }
    )


def _as_response(stored: NodeMetadata) -> NodeResponse:
    """A stored record as the ``NodeResponse`` a ``NodeStore`` hands out.

    ``embedding`` is dropped: the local index is keyword searched and
    ``NodeResponse`` has no such field.
    """
    return NodeResponse.model_validate(stored.model_dump(exclude={"embedding"}))


class _RecordingParser:
    """*parser* for one parse, remembering what it said about each object.

    The pipeline reports counts, not which object yielded which node or why one
    failed; the sidebar needs both per row.  Each object is identified once, and
    the exception ``identify`` or ``describe`` raised for it is kept.
    """

    def __init__(self, parser: AiflowParser):
        self._parser = parser
        self.name = parser.name
        #: ``id(obj)`` -> its identity (``None``: not this parser's).
        self.identities: dict[int, Any] = {}
        #: ``id(obj)`` -> the exception parsing it raised.
        self.errors: dict[int, Exception] = {}

    def identify(self, obj):
        key = id(obj)
        if key not in self.identities:
            try:
                self.identities[key] = self._parser.identify(obj)
            except Exception as exc:
                self.errors[key] = exc
                raise
        return self.identities[key]

    def describe(self, obj, identity, children):
        try:
            return self._parser.describe(obj, identity, children)
        except Exception as exc:
            self.errors[id(obj)] = exc
            raise


class LocalSimAtlas(NodeStore):
    """A sim-atlas ``NodeStore`` backed by an in-process ``FileSystemStorage``.

    Every storage call runs under *lock*: ``FileSystemStorage`` does no
    locking of its own (see :class:`NodeIndex`).
    """

    def __init__(self, lock: threading.RLock, path: pathlib.Path | None = None):
        self.lock = lock
        # FileSystemStorage announces itself with print(), which would land in
        # the notebook above the widget.
        with contextlib.redirect_stdout(io.StringIO()):
            self.storage = FileSystemStorage(path)

    async def create_node(self, node: NodeRequest) -> NodeResult:
        metadata = _compose(node)
        try:
            with self.lock:
                stored = self.storage.create_node(metadata)
        except (NodeAlreadyExistsError, NodeDuplicateError) as exc:
            # ``.node``, not ``args[0]``: the exception's first argument is its
            # message, so reading args[0] would hand a *string* to callers that
            # go on to read ``.keywords`` off it.
            return NodeResult(status=NodeStatus.EXISTS, node=_as_response(exc.node))
        return NodeResult(status=NodeStatus.CREATED, node=_as_response(stored))

    async def read_node(self, node_id: str) -> NodeResponse | None:
        try:
            with self.lock:
                return _as_response(self.storage.read_node(node_id))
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


def module_name_for(
    file_path: str | pathlib.Path, nodes_path: str | pathlib.Path
) -> str:
    """Dotted module name of *file_path*, rooted at the ``nodes_path`` package."""
    nodes_root = pathlib.Path(nodes_path).resolve()
    rel = pathlib.Path(file_path).resolve().relative_to(nodes_root.parent)
    return ".".join(rel.with_suffix("").parts)


@dataclass
class _ModuleEntry:
    mtime: float
    #: The file this module was read from.  Atlas records know only a dotted
    #: import path, but every tree row needs a path on disk — that is what
    #: clicking, renaming and deleting act on — so the way back is kept here.
    path: pathlib.Path | None = None
    #: Tree-data function dicts, in definition order.
    functions: list[dict] = field(default_factory=list)
    #: Import error, when the module could not be imported at all.
    error: str = ""


def _node_ids(entry: _ModuleEntry) -> set[str]:
    return {f["atlasId"] for f in entry.functions if f.get("atlasId")}


def _leaf_name(node) -> str:
    """The bare node name.

    The aiflow parser stores ``name = python_import`` for function nodes but a
    short label for group nodes, so neither field alone is the leaf.
    """
    name = node.name or ""
    import_path = node.python_import or ""
    if import_path and name == import_path:
        return import_path.rsplit(".", 1)[-1]
    return name or import_path.rsplit(".", 1)[-1]


def _hit_from_node(node) -> CatalogHit:
    """A stored node as a :class:`CatalogHit`, detached from the store."""
    return CatalogHit(
        name=_leaf_name(node),
        python_import=node.python_import or "",
        artifact_id=node.id,
        description=(node.brief_description or node.docstring or "").strip(),
        source=(node.source_code or "").strip(),
        keywords=list(node.keywords or []),
    )


def _is_node_object(obj: Any) -> bool:
    from aiflow.core.groups import WorkflowGroupFactory
    from aiflow.core.node import Node

    return isinstance(obj, WorkflowGroupFactory) or (
        isinstance(obj, type) and issubclass(obj, Node)
    )


def _object_name(obj: Any) -> str:
    return getattr(obj, "group_name", None) or getattr(obj, "__name__", repr(obj))


class NodeIndex:
    """Index of the node modules below *nodes_path* in a local sim-atlas store.

    Every method is thread-safe: a full build runs on a background thread
    while the widget answers single-module requests from the kernel thread.

    Two locks keep the kernel thread from waiting on a build.  ``_lock``
    guards the index's state and the store, and is only ever held briefly.
    ``_index_lock`` lets one module at a time be imported and parsed, which
    can take seconds; only a caller that needs a module (re)indexed takes it.
    Whatever changes ``_modules`` and ``_refs`` holds it too, so no module is
    dropped between a parse storing its nodes and the parse recording them.
    Never index while holding ``_lock``: the parse may store its nodes from
    a helper thread (see :func:`_run_coroutine`), which would then wait on
    the lock forever.
    """

    def __init__(self, nodes_path: str | pathlib.Path):
        self.nodes_path = pathlib.Path(nodes_path).resolve()
        self._lock = threading.RLock()
        self._index_lock = threading.RLock()
        self.store = LocalSimAtlas(lock=self._lock)
        self._settings = ToolkitSettings(llm_docstrings="no", embed=False)
        self._parser = AiflowParser()
        self._modules: dict[str, _ModuleEntry] = {}
        #: node id → modules whose listing refers to it.  An id is dropped
        #: from the store once no module refers to it any more.
        self._refs: dict[str, set[str]] = {}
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
            for path in self.module_files():
                try:
                    self.index_file(path)
                except Exception:
                    logger.exception("Indexing %s failed", path)
            with self._index_lock:
                # Listed afresh: a module another thread indexed after the
                # walk above began is not gone.
                present = {
                    module_name_for(path, self.nodes_path)
                    for path in self.module_files()
                }
                with self._lock:
                    for gone in set(self._modules) - present:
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
        if not force and self._is_current(name, file_path.stat().st_mtime):
            return
        with self._index_lock:
            # Stat again: another thread may have indexed a newer version
            # while this one waited.
            mtime = file_path.stat().st_mtime
            if not force and self._is_current(name, mtime):
                return
            with self._lock:
                reload = name in self._modules or force
            new_entry = _ModuleEntry(mtime=mtime, path=file_path)
            try:
                module = self._import(name, reload=reload)
            except (Exception, SystemExit) as exc:
                new_entry.error = f"Import failed: {type(exc).__name__}: {exc}"
            else:
                new_entry.functions = _run_coroutine(self._parse_module(module))
            with self._lock:
                old = self._modules.get(name)
                self._modules[name] = new_entry
                new_ids = _node_ids(new_entry)
                for node_id in new_ids:
                    self._refs.setdefault(node_id, set()).add(name)
                # Only after the new refs: a node the module still defines is
                # stored under the same id, and must not lose its record.
                if old is not None:
                    self._unref(name, _node_ids(old) - new_ids)

    def _is_current(self, name: str, mtime: float) -> bool:
        with self._lock:
            entry = self._modules.get(name)
            return entry is not None and entry.mtime == mtime

    @staticmethod
    def _import(name: str, reload: bool):
        importlib.invalidate_caches()
        if reload:
            # Not importlib.reload: that re-runs the module in its old
            # namespace, so a node deleted from the file would still be listed.
            sys.modules.pop(name, None)
        return importlib.import_module(name)

    async def _parse_module(self, module) -> list[dict]:
        objects: list[tuple[dict, Any]] = []
        for obj in collect_objects(module, recursive="no"):
            # Imports from sibling modules are listed where they are defined.
            if (
                not _is_node_object(obj)
                or getattr(obj, "__module__", None) != module.__name__
            ):
                continue
            obj_name = _object_name(obj)
            item = {
                "name": obj_name,
                "type": "function",
                "importPath": f"{module.__name__}.{obj_name}",
            }
            objects.append((item, obj))
        parser = _RecordingParser(self._parser)
        if objects:
            ctx = ParseContext(settings=self._settings, store=self.store)
            await run_pipeline(
                {module.__name__: [obj for _, obj in objects]}, [parser], ctx
            )
        functions: list[dict] = []
        prefix = module.__name__ + "."
        for item, obj in objects:
            error = parser.errors.get(id(obj))
            identity = parser.identities.get(id(obj))
            if error is None and (identity is None or identity.node_id is None):
                continue  # not a node of aiflow's parser
            node = None if error else await self.store.read_node(identity.node_id)
            functions.append(item)
            if node is None:
                item.update(
                    nodeType="error",
                    error=(
                        f"{type(error).__name__}: {error}"
                        if error
                        else "sim-atlas could not store this node"
                    ),
                )
                continue
            if (node.python_import or "").startswith(prefix):
                item["name"] = node.python_import[len(prefix) :]
                item["importPath"] = node.python_import
            item["nodeType"], item["decorator"] = node_kind(node.keywords)
            item["atlasId"] = node.id
        return functions

    def drop_module(self, name: str) -> None:
        """Forget the module *name*, gone from disk, and every node only it held.

        Without this, a node moved to another module would keep the import
        path it was first stored under: the store holds a node once per
        source.
        """
        with self._index_lock, self._lock:
            self._drop_module(name)

    def _drop_module(self, name: str) -> None:
        entry = self._modules.pop(name, None)
        if entry is not None:
            self._unref(name, _node_ids(entry))

    def _unref(self, name: str, node_ids: set[str]) -> None:
        """Drop *name*'s refs to *node_ids*; delete nodes no module refers to."""
        for node_id in node_ids:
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

        Each entry has ``name``, ``type``, ``decorator``, ``import_path`` and
        ``error``, which callers turn into sidebar nodes.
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

    # Every storage call below runs under ``self._lock``.  ``FileSystemStorage``
    # keeps its nodes in a plain dict and does no locking of its own, so a
    # query iterating ``_nodes.values()`` while the background build thread
    # creates or deletes a record raises "dictionary changed size during
    # iteration".  Results are converted to ``CatalogHit`` *inside* the lock
    # for the same reason; the storage search methods hand back hydrated
    # copies, but the conversion still must not outlive the lock.

    def search_nodes(self, query: str, limit: int = 25) -> list[CatalogHit]:
        """Nodes ranked against *query* by sim-atlas's keyword search.

        Ranking matches whole tokens, their prefixes and near spellings, so
        a hit need not contain *query* as a substring at all — and a fragment
        starting mid-word ("oundar") reaches nothing.  :meth:`filter_nodes`
        is the substring half of that pair and covers the inverse case.
        """
        with self._lock:
            response = self.store.storage.search(
                query,
                filter=Filter(artifact_type=[ArtifactType.FUNCTION]),
                limit=limit,
            )
            return [_hit_from_node(item.node) for item in response.results.data]

    def filter_nodes(
        self, query: str, limit: int | None = None, *, case_sensitive: bool = False
    ) -> list[CatalogHit]:
        """Nodes whose leaf name or import path contains *query*.

        Alphabetical by import path, and unpaginated unless *limit* is given:
        the caller groups these into a tree, and capping a flat list before
        grouping would show a module only some of whose matches survived.
        """
        if not query.strip():
            # ``search_substring`` reads a blank query as "no constraint" and
            # hands back the whole catalog.  A filter with nothing typed is
            # not a filter, so answer it here rather than narrow to everything.
            return []
        with self._lock:
            # sim-atlas owns what "contains" means — name or import path,
            # case folded unless asked otherwise.  Its ranking is discarded:
            # a filtered tree is browsed, not ranked.
            response = self.store.storage.search_substring(
                query,
                Filter(artifact_type=[ArtifactType.FUNCTION]),
                limit=limit or max(self.store.storage.count(), 1),
                case_sensitive=case_sensitive,
            )
            hits = [_hit_from_node(item.node) for item in response.results.data]
        hits.sort(key=lambda hit: hit.python_import)
        return hits

    def file_for_node_id(self, node_id: str) -> pathlib.Path | None:
        """The file defining the node stored under *node_id*.

        A node id is the hash of its source, so two modules with identical
        bodies share one record; the lowest module name wins so that repeated
        calls agree with each other.
        """
        with self._lock:
            refs = self._refs.get(node_id)
            if not refs:
                return None
            entry = self._modules.get(min(refs))
            return entry.path if entry is not None else None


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


class LocalIndexSource(NodeSource):
    """The node library under ``nodes_path``, as a :class:`NodeSource`.

    Lives here rather than in :mod:`aiflow.discovery.sources` because it is the
    only source that needs sim-atlas installed, and the HTTP source must stay
    importable where it is not.
    """

    kind = "local"

    def __init__(self, index: "NodeIndex", label: str = "Node library"):
        self.index = index
        self.label = label

    @property
    def status(self) -> str | None:
        return "indexing…" if self.index.is_building else None

    @property
    def can_search(self) -> bool:
        # Whatever is already indexed is queryable while the build continues,
        # so a partial answer beats no answer on the first keystroke.
        return True

    def search(self, query: str, limit: int) -> list[CatalogHit]:
        return self.index.search_nodes(query, limit)

    def filter(
        self, query: str, limit: int, *, case_sensitive: bool = False
    ) -> list[CatalogHit]:
        return self.index.filter_nodes(query, limit, case_sensitive=case_sensitive)

    def start(self, on_ready=None) -> None:
        if self.index.built_once and not self.index.is_building:
            if on_ready is not None:
                on_ready(self)
            return
        self.index.build_in_background(
            on_done=(lambda: on_ready(self)) if on_ready is not None else None
        )
