"""
sources.py
==========
The catalogs the sidebar can query, and the tree shapes their hits turn into.

A *source* answers two questions about a query: "which nodes rank best for it?"
(:meth:`NodeSource.search`) and "which nodes contain it?"
(:meth:`NodeSource.filter`).  Those are different tools and the sidebar exposes
both as explicit modes, because sim-atlas's keyword ranking tokenises on
``[a-z0-9]+`` after lowercasing: ``BuildMgGrainBoundary`` is one token, so
``search("grain")`` does not find it while ``filter("grain")`` does.

Two kinds of source exist:

``LocalIndexSource``
    The in-process index of one library's folder.  It lives in
    :mod:`aiflow.discovery.index` because it is the only part that needs
    sim-atlas installed.
``HttpAtlasSource``
    A Simulation Atlas server reached over HTTP (:mod:`catalog_client`).
    Stdlib only.

**This module must not import sim-atlas.**  ``HttpAtlasSource`` has to stay
importable where sim-atlas is absent, which is why the local source lives on
the other side of the line and why :func:`node_kind` is here rather than there.

:func:`search_all` and :func:`filter_all` query several sources at once.  Each
source's list is already ranked, but their scores are not comparable across
sources, so the merge ranks by position (reciprocal rank fusion) and drops
repeated import paths, keeping the copy from the source listed first.

A merged hit remembers every catalog that returned it, and each catalog's own
id for it, in :attr:`CatalogHit.refs` — which is what :func:`availability`
reads to tell the sidebar whether a node is local, remote, in both, or in both
with the copies deviating.  That evidence is *positive only*: the remote leg is
capped at one page of results, so a node showing as local-only may simply not
have ranked into the page we saw.

:func:`hits_to_tree` turns hits into the tree-data dicts the React sidebar
renders — directories and modules taken from the import path, so a catalog
node sits where it would in a local node library.
"""

from __future__ import annotations

import hashlib
import textwrap
from concurrent.futures import ThreadPoolExecutor, wait
from dataclasses import dataclass, field, replace
from typing import Callable, Iterable, Sequence

from aiflow.discovery import catalog_client

__all__ = [
    "CatalogHit",
    "SourceRef",
    "NodeSource",
    "HttpAtlasSource",
    "SearchOutcome",
    "node_kind",
    "search_all",
    "filter_all",
    "merge_hits",
    "availability",
    "availability_fields",
    "hits_to_tree",
]


# ---------------------------------------------------------------------------
# Data model
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SourceRef:
    """What one catalog knows about one node.

    ``artifact_id`` is that catalog's id for the node.  Both sim-atlas sides
    derive it as ``sha256`` of the node's source, so two catalogs holding the
    same code normally agree on it — see :func:`availability` for when they
    do not.
    """

    label: str
    #: ``"local"`` or ``"remote"``; ``""`` when the source did not say.
    kind: str = ""
    artifact_id: str = ""
    #: ``sha256`` of the *normalised* source; ``""`` when no source was stored.
    fingerprint: str = ""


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
    #: The command that installs the node, from a server's record; ``""``
    #: when the record names no package.
    install_hint: str = ""
    #: One entry per catalog that returned this node, first one first.
    refs: list[SourceRef] = field(default_factory=list)

    @property
    def origins(self) -> list[str]:
        """Labels of the catalogs that returned this node, first one first.

        Deduplicated: one catalog can hold several copies of a node, and so
        contribute several ``refs``, but it is still one catalog.
        """
        return list(dict.fromkeys(ref.label for ref in self.refs))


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
# Availability
# ---------------------------------------------------------------------------


def _normalise(source: str) -> str:
    """*source* reduced to what two catalogs ought to agree on.

    Deliberately *not* the normalisation sim-atlas's aiflow parser applies
    before hashing: that one does ``replace("\\r\\n", "")``, which deletes the
    newline and joins the two lines rather than normalising the line ending.
    """
    return textwrap.dedent(source.replace("\r\n", "\n")).strip()


def _fingerprint(source: str) -> str:
    """``sha256`` of the normalised *source*; ``""`` when there is none.

    This is **not** a node's sim-atlas id and must never be compared against
    one.  An id hashes the *unstripped* source, while every ``CatalogHit``
    stores a stripped copy and ``inspect.getsource`` always leaves a trailing
    newline — so a recomputed hash would essentially never match an id.  The
    fingerprint is only ever compared with another fingerprint.
    """
    text = _normalise(source)
    return hashlib.sha256(text.encode("utf-8")).hexdigest() if text else ""


def availability(hit: CatalogHit) -> tuple[str, str]:
    """``(state, detail)`` for *hit*: which catalogs hold it, and whether they agree.

    ``state`` is one of ``"local"``, ``"remote"``, ``"synced"`` or
    ``"differs"``, or ``""`` when no catalog identified its kind — ``detail``
    is a sentence for the badge's tooltip.

    Agreement is decided on ``artifact_id`` first.  Where the ids differ the
    normalised sources are compared as a *fallback that may only downgrade a
    would-be* ``"differs"`` *to* ``"synced"``, never the other way about: an id
    mismatch is known to be producible by infrastructure alone, because
    sim-atlas's toolkit parsers do not all normalise source the same way before
    hashing it.  When the ids differ and the sources cannot be compared the
    answer is the quieter ``"synced"`` — telling a user their copy deviates
    when nothing at all is known would be a guess they cannot act on, and the
    uncertainty belongs in the tooltip instead.

    Note that a missing remote ref is weak evidence: the remote leg is capped
    at one page of results, so ``"local"`` means "not among the remote matches
    we saw", not "not in the catalog".
    """
    local = [ref for ref in hit.refs if ref.kind == "local"]
    remote = [ref for ref in hit.refs if ref.kind == "remote"]
    if not local and not remote:
        return "", ""
    if not remote:
        return "local", "Only in your node library."

    names = ", ".join(dict.fromkeys(ref.label for ref in remote))
    if not local:
        return "remote", f"Only in {names} — not installed locally."

    ids_local = {ref.artifact_id for ref in local if ref.artifact_id}
    ids_remote = {ref.artifact_id for ref in remote if ref.artifact_id}
    if ids_local & ids_remote:
        return "synced", f"In your node library and in {names} — identical."

    prints_local = {ref.fingerprint for ref in local if ref.fingerprint}
    prints_remote = {ref.fingerprint for ref in remote if ref.fingerprint}
    if not prints_local or not prints_remote:
        return (
            "synced",
            f"In your node library and in {names}; the catalog ids differ but "
            f"the sources could not be compared.",
        )
    if prints_local & prints_remote:
        return (
            "synced",
            f"In your node library and in {names} — same code, different catalog id.",
        )
    return (
        "differs",
        f"In your node library and in {names}, but the two copies differ.",
    )


def availability_fields(hit: CatalogHit) -> dict:
    """The badge keys for *hit*'s tree-data dict, or ``{}`` when unknown."""
    state, detail = availability(hit)
    if not state:
        return {}
    return {"availability": state, "availabilityDetail": detail}


# ---------------------------------------------------------------------------
# Sources
# ---------------------------------------------------------------------------


class NodeSource:
    """Base class of the catalogs queried from the sidebar."""

    label: str = "Catalog"
    #: ``"local"`` or ``"remote"``.  The sidebar badges a node by this rather
    #: than by :attr:`label`, so nothing in the frontend has to recognise a
    #: human name like "Node library" or a catalog URL.
    kind: str = ""

    @property
    def ref(self) -> SourceRef:
        """How this source identifies itself in a merged hit."""
        return SourceRef(label=self.label, kind=self.kind)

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
    def status(self) -> str | None:
        """A note for the user (e.g. "indexing…"), else ``None``."""
        return None

    @property
    def can_search(self) -> bool:
        """Whether :meth:`search` is worth calling now."""
        return self.status is None

    def start(self, on_ready: Callable[["NodeSource"], None] | None = None) -> None:
        """Begin any slow preparation in the background.

        *on_ready* is called — from a worker thread — once the source can
        answer queries.  Sources with nothing to prepare never call it.
        """


class HttpAtlasSource(NodeSource):
    """A Simulation Atlas server reached over HTTP.

    *base_url* includes the version prefix (``…/api/v1``); without it the
    source answers nothing.
    """

    kind = "remote"

    def __init__(
        self,
        base_url: str | None = None,
        *,
        label: str | None = None,
        timeout: float = 5.0,
    ):
        self._base_url = base_url
        self._label = label
        self.timeout = timeout

    @property
    def base_url(self) -> str | None:
        return self._base_url

    @property
    def label(self) -> str:
        return self._label or self.base_url or "Remote atlas"

    @property
    def status(self) -> str | None:
        return (
            None if self.base_url else "no URL configured (Settings → Node libraries)"
        )

    def search(self, query: str, limit: int) -> list[CatalogHit]:
        if not self.base_url:
            return []
        artifacts = catalog_client.search(
            query,
            base_url=self.base_url,
            timeout=self.timeout,
            limit=limit,
            # Sent explicitly.  Omitting it leaves the ranking to whatever the
            # server defaults to, which is a thing that can change under us.
            mode="hybrid",
        )
        return [_hit_from_artifact(a) for a in artifacts]

    def filter(
        self, query: str, limit: int, *, case_sensitive: bool = False
    ) -> list[CatalogHit]:
        """Remote nodes whose name or import path contains *query*.

        ``mode="substring"`` runs the server's ``search_substring``, the same
        storage call the local index makes, so both halves of a filter answer
        the same question.
        """
        if not self.base_url:
            return []
        artifacts = catalog_client.search(
            query,
            base_url=self.base_url,
            timeout=self.timeout,
            limit=limit,
            mode="substring",
        )
        hits = [_hit_from_artifact(a) for a in artifacts]
        if case_sensitive:
            # The server's request model has no case_sensitive field, so it
            # always folds.  Narrowing here can only drop rows the user did not
            # ask for; it can never invent a match the catalog did not return.
            hits = [
                hit for hit in hits if query in hit.python_import or query in hit.name
            ]
        return hits


def _hit_from_artifact(art: catalog_client.RemoteFunctionArtifact) -> CatalogHit:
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
        install_hint=art.install_hint,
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


def merge_hits(
    ranked_lists: Iterable[tuple[str | SourceRef, list[CatalogHit]]],
) -> list[CatalogHit]:
    """Merge per-source rankings by reciprocal rank fusion.

    Hits sharing an import path are one node: the first source's copy is
    kept (so list local sources first) and every source is recorded in
    ``refs`` — each with *that* source's own ``artifact_id``, which is what
    lets :func:`availability` tell a shared node from two that merely share a
    name.  A bare string is accepted in place of a :class:`SourceRef` and read
    as a label alone.

    Two hits are the same node when they share a sim-atlas ``artifact_id``
    **or** an import path, and sameness chains through both.  Either alone is
    too narrow.  An id is the sha256 of a node's source, so matching ids mean
    the same code however it is imported — and a catalog records the import
    path of whoever uploaded the node, which need not be the path the same
    node has in a local library.  Keying on the path alone therefore split
    every such node into a "local" row beside a "remote" one, each claiming the
    other did not exist.  Matching paths likewise mean one node even when the
    ids differ, because that is exactly a local copy that has been edited.

    The inputs are left untouched.
    """
    #: ``(SourceRef, rank, hit)`` in source order, then rank within a source.
    entries: list[tuple[SourceRef, int, CatalogHit]] = []
    for origin, hits in ranked_lists:
        src = origin if isinstance(origin, SourceRef) else SourceRef(label=origin)
        for rank, hit in enumerate(hits):
            entries.append((src, rank, hit))

    parent = list(range(len(entries)))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(a: int, b: int) -> None:
        # Toward the lower index, so a group's root is its earliest entry and
        # the first source's copy stays the one that survives.
        root_a, root_b = find(a), find(b)
        if root_a != root_b:
            parent[max(root_a, root_b)] = min(root_a, root_b)

    first_by_id: dict[str, int] = {}
    first_by_import: dict[str, int] = {}
    for i, (_, _, hit) in enumerate(entries):
        if hit.artifact_id:
            union(i, first_by_id.setdefault(hit.artifact_id, i))
        if hit.python_import:
            union(i, first_by_import.setdefault(hit.python_import, i))

    groups: dict[int, list[int]] = {}
    for i in range(len(entries)):
        groups.setdefault(find(i), []).append(i)

    merged: list[tuple[float, int, CatalogHit]] = []
    for root in sorted(groups):
        members = groups[root]
        # A shallow copy with a fresh ``refs``: the caller's hit keeps whatever
        # refs it arrived with.
        head = CatalogHit(**{**entries[members[0]][2].__dict__, "refs": []})
        score = 0.0
        for i in members:
            src, rank, hit = entries[i]
            ref = replace(
                src,
                artifact_id=hit.artifact_id,
                fingerprint=_fingerprint(hit.source),
            )
            # One ref per distinct copy, not per catalog: a catalog can hold
            # the same node under several import paths, and keeping only the
            # first would have :func:`availability` compare against whichever
            # copy happened to rank highest rather than against all of them.
            if ref not in head.refs:
                head.refs.append(ref)
            head.install_hint = head.install_hint or hit.install_hint
            score += 1.0 / (_RRF_K + rank + 1)
        merged.append((score, members[0], head))

    merged.sort(key=lambda row: (-row[0], row[1]))
    return [hit for _, _, hit in merged]


def _query_all(
    sources: Sequence[NodeSource],
    call: Callable[[NodeSource], list[CatalogHit]],
    timeout: float,
) -> SearchOutcome:
    """Run *call* against every ready source in parallel and merge the results.

    One slow catalog must not hold up the rest, nor the user: a source that has
    not answered within *timeout* is recorded as an error and left to finish on
    its own thread, so the answer degrades to the sources that did reply.
    """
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
    futures = {pool.submit(call, src): src for src in ready}
    done, not_done = wait(futures, timeout=timeout)
    # Never block on a hung request: its thread finishes on its own.
    pool.shutdown(wait=False)

    per_source: list[tuple[SourceRef, list[CatalogHit]]] = []
    for fut, src in futures.items():
        if fut in not_done:
            errors.append((src.label, f"timed out after {timeout:g} s"))
            continue
        exc = fut.exception()
        if exc is not None:
            errors.append((src.label, str(exc) or type(exc).__name__))
            continue
        per_source.append((src.ref, fut.result()))
    return SearchOutcome(merge_hits(per_source), errors, pending)


def search_all(
    sources: Sequence[NodeSource],
    query: str,
    *,
    limit: int = 25,
    timeout: float = 10.0,
) -> SearchOutcome:
    """Query every ready source in parallel and merge what comes back."""
    outcome = _query_all(sources, lambda src: src.search(query, limit), timeout)
    outcome.hits = outcome.hits[:limit]
    return outcome


def filter_all(
    sources: Sequence[NodeSource],
    query: str,
    *,
    limit: int = 25,
    case_sensitive: bool = False,
    timeout: float = 2.0,
) -> SearchOutcome:
    """Substring-match every ready source in parallel and merge what comes back.

    Unlike :func:`search_all` the merged list is not truncated: the caller
    regroups these per module, and capping a flat list before grouping would
    show a module only some of whose matches survived.

    The timeout is shorter than a ranked search's because filtering runs on
    every keystroke — a catalog that has gone away must cost the user a short
    pause, not a five-second one.
    """
    return _query_all(
        sources,
        lambda src: src.filter(query, limit, case_sensitive=case_sensitive),
        timeout,
    )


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
        function.update(availability_fields(hit))

        if len(parts) >= 2:
            path = f"{path}/{parts[-2]}.py"
            module = entry("file", f"{parts[-2]}.py", path, siblings)
            function["path"] = path
            module["functions"].append(function)
        else:
            function["path"] = f"{path}/{func_name}"
            siblings.append(function)
    return top
