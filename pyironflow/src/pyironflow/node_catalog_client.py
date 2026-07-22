"""
node_catalog_client.py
======================
Thin, stdlib-only HTTP client for the Simulation Atlas node catalog backend.

All catalog I/O is isolated in this module.  Callers catch ``CatalogError``
and never deal with urllib internals.

Environment
-----------
``PYIRON_CATALOG_URL``
    Base URL of the catalog service, e.g.
    ``https://pyiron-susmat.seibl-dev.hpccloud.mpg.de``.
    When the variable is not set the module is inert: ``search()`` returns
    ``[]`` without raising.

No credentials are sent; the catalog is treated as a public read-only API.
"""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from typing import Any

__all__ = [
    "CatalogError",
    "RemoteFunctionArtifact",
    "search",
    "get_filter_options",
    "get_artifact",
]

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


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

_ENV_VAR = "PYIRON_CATALOG_URL"


def _resolve_base_url(explicit: str | None) -> str | None:
    """Return *explicit* if given, else fall back to the env variable."""
    if explicit is not None:
        return explicit.rstrip("/")
    env = os.environ.get(_ENV_VAR, "").strip()
    return env.rstrip("/") if env else None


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

    # Tolerate slight differences in the python-import field name.
    python_import = (
        raw.get("python_import")
        or raw.get("import_path")
        or raw.get("python_path")
        or ""
    ).strip()

    if not python_import:
        return None

    return RemoteFunctionArtifact(
        artifact_id=str(raw.get("id") or raw.get("artifact_id") or ""),
        name=(raw.get("name") or raw.get("function_name") or "").strip(),
        python_import=python_import,
        description=(raw.get("description") or "").strip(),
        tags=list(raw.get("tags") or []),
    )


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def search(
    query: str,
    *,
    base_url: str | None = None,
    timeout: float = 5.0,
) -> list[RemoteFunctionArtifact]:
    """
    Search the catalog for function artifacts matching *query*.

    Parameters
    ----------
    query:
        Free-text search query.
    base_url:
        Override the catalog URL.  Falls back to ``PYIRON_CATALOG_URL``
        environment variable.  Returns ``[]`` when neither is set.
    timeout:
        Request timeout in seconds.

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

    endpoint = f"{url}/api/v1/search"
    payload = {"q": query, "artifact_type": ["function"]}
    raw_response = _http_post(endpoint, payload, timeout)

    # The response may be a list directly or wrapped in a results/items key.
    if isinstance(raw_response, list):
        items = raw_response
    elif isinstance(raw_response, dict):
        items = (
            raw_response.get("results")
            or raw_response.get("items")
            or raw_response.get("data")
            or []
        )
    else:
        items = []

    results: list[RemoteFunctionArtifact] = []
    for raw in items:
        if not isinstance(raw, dict):
            continue
        artifact = _parse_artifact(raw)
        if artifact is not None:
            results.append(artifact)

    return results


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

    endpoint = f"{url}/api/v1/filter_options"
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

    endpoint = f"{url}/api/v1/artifacts/{urllib.parse.quote(artifact_id, safe='')}"
    try:
        raw = _http_get(endpoint, timeout)
    except CatalogError as exc:
        if "HTTP 404" in str(exc):
            return None
        raise
    if not isinstance(raw, dict):
        return None
    return _parse_artifact(raw)
