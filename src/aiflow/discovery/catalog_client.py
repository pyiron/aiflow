"""
catalog_client.py
=================
Thin, stdlib-only HTTP client for the Simulation Atlas node catalog backend.

All catalog I/O is isolated in this module.  Callers catch ``CatalogError``
and never deal with urllib internals.

Catalog URL
-----------
Base URL of the catalog service **including any version prefix**, e.g.
``https://pyiron-susmat.seibl-dev.hpccloud.mpg.de/api/v1``.  All endpoints
(``search``, ``nodes/<id>``, ``filter_options``) are formed relative to this
base, so the prefix must be part of the value.  Every call is given it
(``base_url``); the servers to ask are configured only in the ``discovery``
section of the config file (:class:`aiflow.discovery.DiscoveryConfig`).
Without one, ``search()`` returns ``[]`` without raising.

No credentials are sent; the catalog is treated as a public read-only API.
"""

from __future__ import annotations

import json
import logging
import re
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from typing import Any

__all__ = [
    "CatalogError",
    "PackageRef",
    "RemoteFunctionArtifact",
    "search",
    "get_filter_options",
    "get_artifact",
]

#: The range the server's ``SearchRequest.limit`` accepts.  Outside it the
#: request is a 422, so a caller asking for more gets nothing at all rather
#: than a short page — clamp instead.
_LIMIT_MIN, _LIMIT_MAX = 1, 100

# ---------------------------------------------------------------------------
# Exception
# ---------------------------------------------------------------------------


class CatalogError(Exception):
    """Raised for any network or HTTP error from the catalog backend."""


# ---------------------------------------------------------------------------
# Data model
# ---------------------------------------------------------------------------


#: What a package's name, version and channel may hold in an install hint:
#: the hint is a command the user copies into a shell, and the record is the
#: server's word, not ours.  A name is a plain distribution name, never a URL.
_INSTALL_WORDS = {
    "name": re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*"),
    "version": re.compile(r"[A-Za-z0-9][A-Za-z0-9.+!*_-]*"),
    "channel": re.compile(r"[A-Za-z0-9][A-Za-z0-9._+/:-]*"),
}


@dataclass(frozen=True)
class PackageRef:
    """How to install the distribution a node was parsed from (a record's
    ``packages`` entry)."""

    #: ``"pypi"`` or ``"conda"``.
    ecosystem: str
    name: str
    version: str = ""
    channel: str = ""

    @property
    def install_command(self) -> str:
        """``pip install name==version``, or ``conda install [-c channel]
        name=version``; without a version, the name alone."""
        if self.ecosystem == "pypi":
            pin = f"=={self.version}" if self.version else ""
            return f"pip install {self.name}{pin}"
        channel = f"-c {self.channel} " if self.channel else ""
        pin = f"={self.version}" if self.version else ""
        return f"conda install {channel}{self.name}{pin}"


@dataclass
class RemoteFunctionArtifact:
    """Represents a single function artifact returned by the catalog."""

    artifact_id: str
    name: str
    python_import: str
    description: str = ""
    tags: list[str] = field(default_factory=list)
    source: str = ""
    #: The distributions the node was parsed from, as the record lists them.
    packages: list[PackageRef] = field(default_factory=list)
    #: Where the node's source lives upstream; ``""`` when not given.
    source_url: str = ""

    @property
    def install_hint(self) -> str:
        """The command that installs the node: from its first PyPI package,
        else its first conda package; ``""`` when the record names none."""
        for ecosystem in ("pypi", "conda"):
            for package in self.packages:
                if package.ecosystem == ecosystem:
                    return package.install_command
        return ""


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _resolve_base_url(explicit: str | None) -> str | None:
    """*explicit* without trailing slashes, or ``None`` for none."""
    url = (explicit or "").strip().rstrip("/")
    return url or None


def _http_post(url: str, body: dict[str, Any], timeout: float) -> Any:
    """POST *body* as JSON to *url*, return parsed JSON response."""
    data = json.dumps(body).encode()
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json", "Accept": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode())
    except urllib.error.HTTPError as exc:
        raise CatalogError(f"HTTP {exc.code} from {url}: {exc.reason}") from exc
    except urllib.error.URLError as exc:
        raise CatalogError(f"Network error reaching {url}: {exc.reason}") from exc
    except Exception as exc:
        raise CatalogError(f"Unexpected error calling {url}: {exc}") from exc


def _http_get(url: str, timeout: float) -> Any:
    """GET *url*, return parsed JSON response."""
    req = urllib.request.Request(
        url,
        headers={"Accept": "application/json"},
        method="GET",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode())
    except urllib.error.HTTPError as exc:
        raise CatalogError(f"HTTP {exc.code} from {url}: {exc.reason}") from exc
    except urllib.error.URLError as exc:
        raise CatalogError(f"Network error reaching {url}: {exc.reason}") from exc
    except Exception as exc:
        raise CatalogError(f"Unexpected error calling {url}: {exc}") from exc


def _parse_packages(raw: Any) -> list[PackageRef]:
    """The well-formed entries of a record's ``packages``; others are
    dropped, so a malformed entry cannot end up in an install hint."""
    packages = []
    for item in raw if isinstance(raw, list) else []:
        if not isinstance(item, dict) or item.get("ecosystem") not in ("pypi", "conda"):
            continue
        words = {key: item.get(key) or "" for key in ("name", "version", "channel")}
        if not words["name"] or not all(
            isinstance(word, str) and (not word or _INSTALL_WORDS[key].fullmatch(word))
            for key, word in words.items()
        ):
            continue
        packages.append(PackageRef(ecosystem=item["ecosystem"], **words))
    return packages


def _parse_artifact(raw: dict[str, Any]) -> RemoteFunctionArtifact | None:
    """
    Convert a raw API dict to ``RemoteFunctionArtifact``.

    Returns ``None`` when:

    * The artifact is not of type ``function`` (guards against accidental
      ``WorkflowResponse`` items leaking through server-side filtering).
    * ``python_import`` is absent or empty (node cannot be resolved locally).
    """
    # Accept either "function" or "Function" in the artifact_type field.
    artifact_type = (raw.get("artifact_type") or "").lower()
    if artifact_type not in ("function", ""):
        return None

    python_import = (raw.get("python_import") or "").strip()
    if not python_import:
        return None

    return RemoteFunctionArtifact(
        artifact_id=str(raw.get("id") or ""),
        name=(raw.get("name") or "").strip(),
        python_import=python_import,
        description=(
            raw.get("brief_description") or raw.get("description") or ""
        ).strip(),
        tags=list(raw.get("keywords") or []),
        source=(raw.get("source_code") or "").strip(),
        packages=_parse_packages(raw.get("packages")),
        source_url=(raw.get("source_url") or "").strip(),
    )


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def search(
    query: str,
    *,
    base_url: str | None = None,
    timeout: float = 5.0,
    limit: int | None = None,
    mode: str = "keyword",
) -> list[RemoteFunctionArtifact]:
    """
    Search the catalog for function artifacts matching *query*.

    Parameters
    ----------
    query:
        Free-text search query.
    base_url:
        The server's base URL.  Returns ``[]`` when none is given.
    timeout:
        Request timeout in seconds.
    limit:
        Cap on the number of artifacts returned.  Sent to the server *and*
        applied to the parsed response, so the cap holds even against a
        server that predates the parameter or ignores it.  Clamped to the
        range the server accepts: a value outside it is rejected outright,
        which would fail the whole query rather than return a long page.
    mode:
        Which ranking the server should run — ``"keyword"``, ``"substring"``,
        ``"semantic"`` or ``"hybrid"``.  ``"substring"`` is the literal
        name/import-path match the sidebar's filter needs; it reaches the same
        storage call the in-process index makes.  Always sent, so the ranking
        does not quietly change with the server's default.

    Returns
    -------
    list[RemoteFunctionArtifact]
        Matching artifacts.  Always a list; empty on no match or when the
        catalog URL is not configured.

    Raises
    ------
    CatalogError
        On any network or HTTP failure.
    """
    url = _resolve_base_url(base_url)
    if not url:
        return []

    endpoint = f"{url}/search"
    payload: dict[str, Any] = {
        "query": query,
        "filter": {"artifact_type": ["function"]},
        "mode": mode,
    }
    if limit is not None:
        payload["limit"] = max(_LIMIT_MIN, min(int(limit), _LIMIT_MAX))
    # Debug, not print: the sidebar fires this on every debounced keystroke,
    # and a print lands in the notebook's output area under the widget.
    logging.getLogger(__name__).debug(
        "Searching catalog at %s with payload %s", endpoint, payload
    )
    raw_response = _http_post(endpoint, payload, timeout)

    # Parse ScoredSearchResponse: {"results": {"data": [{"score": ..., "node": {...}}]}}
    items: list[dict[str, Any]] = []
    if isinstance(raw_response, dict):
        results_block = raw_response.get("results")
        if isinstance(results_block, dict):
            for scored_item in results_block.get("data", []):
                if isinstance(scored_item, dict):
                    node = scored_item.get("node")
                    if isinstance(node, dict):
                        items.append(node)

    results: list[RemoteFunctionArtifact] = []
    for raw in items:
        if not isinstance(raw, dict):
            continue
        artifact = _parse_artifact(raw)
        if artifact is not None:
            results.append(artifact)

    # Also applied here: an older server ignores the payload's "limit" and
    # returns its own page size, which would otherwise outweigh the local
    # results purely by being longer.
    return results[:limit] if limit is not None else results


def get_filter_options(
    base_url: str | None = None,
    timeout: float = 5.0,
) -> dict:
    """
    Retrieve the available filter options from the catalog.

    Returns an empty dict when the catalog URL is not configured.

    Raises
    ------
    CatalogError
        On any network or HTTP failure.
    """
    url = _resolve_base_url(base_url)
    if not url:
        return {}

    endpoint = f"{url}/filter_options"
    result = _http_get(endpoint, timeout)
    return result if isinstance(result, dict) else {}


def get_artifact(
    artifact_id: str,
    base_url: str | None = None,
    timeout: float = 5.0,
) -> RemoteFunctionArtifact | None:
    """
    Retrieve a single node record by its id (``GET /nodes/{id}``).

    Returns ``None`` when the node is not found or the catalog URL is not
    configured.

    Raises
    ------
    CatalogError
        On any network or HTTP failure other than 404.
    """
    url = _resolve_base_url(base_url)
    if not url:
        return None

    endpoint = f"{url}/nodes/{urllib.parse.quote(artifact_id, safe='')}"
    try:
        raw = _http_get(endpoint, timeout)
    except CatalogError as exc:
        if "HTTP 404" in str(exc):
            return None
        raise
    if not isinstance(raw, dict):
        return None
    return _parse_artifact(raw)
