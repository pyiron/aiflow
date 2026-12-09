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
(``search``, ``artifacts/<id>``, ``filter_options``) are formed relative to this
base, so the prefix must be part of the value.  It is read on every call: the
``node_catalog_url`` the settings panel saved, else the ``SIM_ATLAS_API_URL``
environment variable.  With neither, the module is inert: ``search()`` returns
``[]`` without raising.

No credentials are sent; the catalog is treated as a public read-only API.
"""

from __future__ import annotations

import json
import logging
import os
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from typing import Any

from aiflow.core import settings

#: The config-file section the GUI saves ``node_catalog_url`` in.
SECTION = "gui"

__all__ = [
    "CatalogError",
    "RemoteFunctionArtifact",
    "ENV_VAR",
    "search",
    "get_filter_options",
    "get_artifact",
    "get_base_url",
    "catalog_url",
]

#: The environment variable this module falls back to when no catalog URL is
#: saved in the settings.
ENV_VAR = "SIM_ATLAS_API_URL"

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


@dataclass
class RemoteFunctionArtifact:
    """Represents a single function artifact returned by the catalog."""

    artifact_id: str
    name: str
    python_import: str
    description: str = ""
    tags: list[str] = field(default_factory=list)
    source: str = ""


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

_ENV_VAR = ENV_VAR


def catalog_url(value) -> str:
    """A saved ``node_catalog_url``, cleaned up; ``""`` for none.

    Trailing slashes are stripped here rather than at every use, so a URL
    pasted with one still forms "<base>/search" and not "<base>//search".
    """
    return str(value or "").strip().rstrip("/")


def _resolve_base_url(explicit: str | None) -> str | None:
    """*explicit* if given, else the saved URL, else the env variable."""
    if explicit is not None:
        return explicit.rstrip("/")
    saved = catalog_url(settings.load_section(SECTION).get("node_catalog_url"))
    url = saved or os.environ.get(_ENV_VAR, "").strip()
    return url.rstrip("/") if url else None


def get_base_url() -> str | None:
    """Return the catalog base URL that ``search()`` would use, or ``None``."""
    return _resolve_base_url(None)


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
        Override the catalog URL.  Falls back to the saved setting, then to
        the ``SIM_ATLAS_API_URL`` environment variable.  Returns ``[]`` when
        none is set.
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
    Retrieve a single artifact by ID.

    Returns ``None`` when the artifact is not found or the catalog URL is not
    configured.

    Raises
    ------
    CatalogError
        On any network or HTTP failure other than 404.
    """
    url = _resolve_base_url(base_url)
    if not url:
        return None

    endpoint = f"{url}/artifacts/{urllib.parse.quote(artifact_id, safe='')}"
    try:
        raw = _http_get(endpoint, timeout)
    except CatalogError as exc:
        if "HTTP 404" in str(exc):
            return None
        raise
    if not isinstance(raw, dict):
        return None
    return _parse_artifact(raw)
