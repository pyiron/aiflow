"""
node_sources.py
===============
The catalogs the sidebar can query, and the tree shapes their hits turn into.

A *source* answers two questions about a query: "which nodes rank best for it?"
(:meth:`NodeSource.search`) and "which nodes contain it?"
(:meth:`NodeSource.filter`).  Those are different tools and the sidebar exposes
both as explicit modes, because sim-atlas's keyword ranking tokenises on
``[a-z0-9]+`` after lowercasing: ``BuildMgGrainBoundary`` is one token, so
``search("grain")`` does not find it while ``filter("grain")`` does.

Two kinds of source exist:

``LocalIndexSource``
    The in-process index of ``nodes_path``.  It lives in
    :mod:`pyironflow.sim_atlas_index` because it is the only part that needs
    sim-atlas installed.
``HttpAtlasSource``
    A Simulation Atlas server reached over HTTP (:mod:`node_catalog_client`).
    Stdlib only.

**This module must not import sim-atlas.**  ``HttpAtlasSource`` has to stay
importable where sim-atlas is absent, which is why the local source lives on
the other side of the line and why :func:`node_kind` is here rather than there.

:func:`search_all` queries several sources at once.  Each source's list is
already ranked, but their scores are not comparable across sources, so the
merge ranks by position (reciprocal rank fusion) and drops repeated import
paths, keeping the copy from the source listed first.

:func:`hits_to_tree` turns hits into the tree-data dicts the React sidebar
renders — directories and modules taken from the import path, so a catalog
node sits where it would in a local node library.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, wait
from dataclasses import dataclass, field
from typing import Callable, Iterable, Optional, Sequence

from pyironflow import node_catalog_client

__all__ = [
    "CatalogHit",
    "NodeSource",
    "HttpAtlasSource",
    "SearchOutcome",
    "node_kind",
    "search_all",
    "merge_hits",
    "hits_to_tree",
]


# ---------------------------------------------------------------------------
# Data model
# ---------------------------------------------------------------------------


@dataclass
class CatalogHit:
    """One node found in a catalog."""

    name: str
    python_import: str
    artifact_id: str = ""
    description: str = ""
    source: str = ""
    #: sim-atlas ``keywords``; carries the node's kind (see :func:`node_kind`).
    keywords: list[str] = field(default_factory=list)
    #: Labels of the sources that returned this node, first one first.
    origins: list[str] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Node kind
# ---------------------------------------------------------------------------

#: sim-atlas keyword -> (sidebar ``nodeType``, decorator name for the icon).
#: The aiflow parser records the kind nowhere else, so these keywords are the
#: only way back to the decorator that produced a node.
_KIND_BY_KEYWORD = {
    "function_node": ("function", "as_function_node"),
    "group_node": ("function", "group_node"),
    "inp_dataclass_node": ("class", "as_inp_dataclass_node"),
    "out_dataclass_node": ("class", "as_out_dataclass_node"),
}


def node_kind(keywords: Sequence[str]) -> tuple[str, str]:
    """``(nodeType, decorator)`` for a node carrying *keywords*."""
    for keyword in keywords or ():
        kind = _KIND_BY_KEYWORD.get(keyword)
        if kind is not None:
            return kind
    return _KIND_BY_KEYWORD["function_node"]


_NODE_DECORATORS = (
    "as_function_node",
    "as_macro_node",
    "as_inp_dataclass_node",
    "as_out_dataclass_node",
    "group_node",
)


def _decorator_from_source(source: str) -> str:
    """Name of the first node decorator in *source*, for the sidebar icon.

    Only a fallback: a hit that carries ``keywords`` is read with
    :func:`node_kind`, which is both cheaper and right for a node whose source
    the catalog did not store.
    """
    for line in source.splitlines():
        stripped = line.strip()
        if not stripped.startswith("@"):
            continue
        name = stripped[1:].split("(", 1)[0].rsplit(".", 1)[-1].strip()
        if name in _NODE_DECORATORS:
            return name
    return "as_function_node"


def hit_kind(hit: CatalogHit) -> tuple[str, str]:
    """``(nodeType, decorator)`` for *hit*, from its keywords or its source."""
    if hit.keywords:
        return node_kind(hit.keywords)
    return "function", _decorator_from_source(hit.source)


# ---------------------------------------------------------------------------
# Sources
# ---------------------------------------------------------------------------


class NodeSource:
    """Base class of the catalogs queried from the sidebar."""

    label: str = "Catalog"

    def search(self, query: str, limit: int) -> list[CatalogHit]:
        """Nodes ranked against *query*, best first.  Raises on failure."""
        raise NotImplementedError

    def filter(
        self, query: str, limit: int, *, case_sensitive: bool = False
    ) -> list[CatalogHit]:
        """Nodes whose name or import path contains *query*.

        ``[]`` when the source cannot answer substring queries.
        """
        return []

    @property
    def status(self) -> Optional[str]:
        """A note for the user (e.g. "indexing…"), else ``None``."""
        return None

    @property
    def can_search(self) -> bool:
        """Whether :meth:`search` is worth calling now."""
        return self.status is None

    def start(self, on_ready: Optional[Callable[["NodeSource"], None]] = None) -> None:
        """Begin any slow preparation in the background.

        *on_ready* is called — from a worker thread — once the source can
        answer queries.  Sources with nothing to prepare never call it.
        """


class HttpAtlasSource(NodeSource):
    """A Simulation Atlas server reached over HTTP.

    *base_url* includes the version prefix (``…/api/v1``).  Without it the
    ``SIM_ATLAS_API_URL`` environment variable is read at query time.
    """

    def __init__(
        self,
        base_url: Optional[str] = None,
        *,
        label: Optional[str] = None,
        timeout: float = 5.0,
    ):
        self._base_url = base_url
        self._label = label
        self.timeout = timeout

    @property
    def base_url(self) -> Optional[str]:
        return self._base_url or node_catalog_client.get_base_url()

    @property
    def label(self) -> str:
        return self._label or self.base_url or "Remote atlas"

    @property
    def status(self) -> Optional[str]:
        return None if self.base_url else "no URL configured (SIM_ATLAS_API_URL)"

    def search(self, query: str, limit: int) -> list[CatalogHit]:
        if not self.base_url:
            return []
        artifacts = node_catalog_client.search(
            query, base_url=self.base_url, timeout=self.timeout, limit=limit
        )
        return [_hit_from_artifact(a) for a in artifacts]

    # filter(): the server exposes ranking and type-ahead, but no substring
    # endpoint, and a remote hit has no file on disk to graft into the tree.
    # Inherited no-op.


def _hit_from_artifact(art: node_catalog_client.RemoteFunctionArtifact) -> CatalogHit:
    return CatalogHit(
        name=art.name or art.python_import.rsplit(".", 1)[-1],
        python_import=art.python_import,
        artifact_id=art.artifact_id,
        description=art.description,
        source=art.source,
        # The catalog returns sim-atlas ``keywords`` as ``tags``; carrying them
        # through is what lets a remote hit show the right decorator icon
        # instead of being assumed to be an ``as_function_node``.
        keywords=list(art.tags),
    )


# ---------------------------------------------------------------------------
# Searching several sources
# ---------------------------------------------------------------------------


@dataclass
class SearchOutcome:
    hits: list[CatalogHit]
    #: ``(source label, message)`` for every source that failed or timed out.
    errors: list[tuple[str, str]]
    #: ``(source label, status)`` for sources that reported a status note.
    pending: list[tuple[str, str]]


_RRF_K = 60


def merge_hits(ranked_lists: Iterable[tuple[str, list[CatalogHit]]]) -> list[CatalogHit]:
    """Merge per-source rankings by reciprocal rank fusion.

    Hits sharing an import path are one node: the first source's copy is
    kept (so list local sources first) and every source is recorded in
    ``origins``.
    """
    merged: dict[str, CatalogHit] = {}
    score: dict[str, float] = {}
    first_seen: dict[str, int] = {}
    for label, hits in ranked_lists:
        for rank, hit in enumerate(hits):
            key = hit.python_import
            if key not in merged:
                merged[key] = CatalogHit(**{**hit.__dict__, "origins": []})
                first_seen[key] = len(first_seen)
                score[key] = 0.0
            if label not in merged[key].origins:
                merged[key].origins.append(label)
            score[key] += 1.0 / (_RRF_K + rank + 1)
    order = sorted(merged, key=lambda k: (-score[k], first_seen[k]))
    return [merged[k] for k in order]


def search_all(
    sources: Sequence[NodeSource],
    query: str,
    *,
    limit: int = 25,
    timeout: float = 10.0,
) -> SearchOutcome:
    """Query every ready source in parallel and merge what comes back."""
    errors: list[tuple[str, str]] = []
    pending: list[tuple[str, str]] = []
    ready: list[NodeSource] = []
    for src in sources:
        if src.status:
            pending.append((src.label, src.status))
        if src.can_search:
            ready.append(src)
    if not ready:
        return SearchOutcome([], errors, pending)

    pool = ThreadPoolExecutor(max_workers=len(ready), thread_name_prefix="catalog")
    futures = {pool.submit(src.search, query, limit): src for src in ready}
    done, not_done = wait(futures, timeout=timeout)
    # Never block on a hung request: its thread finishes on its own.
    pool.shutdown(wait=False)

    per_source: list[tuple[str, list[CatalogHit]]] = []
    for fut, src in futures.items():
        if fut in not_done:
            errors.append((src.label, f"timed out after {timeout:g} s"))
            continue
        exc = fut.exception()
        if exc is not None:
            errors.append((src.label, str(exc) or type(exc).__name__))
            continue
        per_source.append((src.label, fut.result()))
    hits = merge_hits(per_source)[:limit]
    return SearchOutcome(hits, errors, pending)


# ---------------------------------------------------------------------------
# Tree data for the React sidebar
# ---------------------------------------------------------------------------


def hits_to_tree(hits: Sequence[CatalogHit], root: str, *, ranked: bool) -> list[dict]:
    """Group *hits* into directories/modules along their import paths.

    ``pkg.sub.mod.Func`` becomes 📁 pkg / 📁 sub / 🐍 mod.py / Func — the same
    shape the local node library has.  With *ranked*, every level lists its
    children in order of their best hit (the sidebar keeps that order);
    otherwise the sidebar sorts alphabetically as usual.

    Every entry is marked ``catalog`` (read-only: no edit/rename/delete); with
    *ranked* also ``nodeType: "remote"``, which the sidebar renders verbatim
    because a ranked match need not contain the query at all.
    """
    top: list[dict] = []
    index: dict[str, dict] = {}

    def entry(kind: str, name: str, path: str, siblings: list[dict]) -> dict:
        if path in index:
            return index[path]
        node: dict = {"name": name, "path": path, "type": kind, "catalog": True}
        if ranked:
            node["nodeType"] = "remote"
        if kind == "directory":
            node["children"] = []
        else:
            node["extension"] = ".py"
            node["functions"] = []
        index[path] = node
        siblings.append(node)
        return node

    for hit in hits:
        parts = hit.python_import.split(".")
        func_name = parts[-1]
        siblings = top
        path = root
        for part in parts[:-2]:
            path = f"{path}/{part}"
            siblings = entry("directory", part, path, siblings)["children"]

        node_type, decorator = hit_kind(hit)
        function = {
            "name": func_name,
            "type": "function",
            "nodeType": "remote" if ranked else node_type,
            "importPath": hit.python_import,
            "decorator": decorator,
            "catalog": True,
        }
        if hit.source:
            function["source"] = hit.source
        if hit.description:
            function["description"] = hit.description
        if hit.origins:
            function["origins"] = hit.origins

        if len(parts) >= 2:
            path = f"{path}/{parts[-2]}.py"
            module = entry("file", f"{parts[-2]}.py", path, siblings)
            function["path"] = path
            module["functions"].append(function)
        else:
            function["path"] = f"{path}/{func_name}"
            siblings.append(function)
    return top
