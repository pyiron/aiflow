"""
tests/unit/core/test_node_catalog_client.py
===========================================
Unit tests for pyironflow.node_catalog_client.

All HTTP calls are mocked; no live network access is made.
"""

import importlib
import json
import os
import sys
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

# ---------------------------------------------------------------------------
# Make the pyironflow package importable without a full conda environment.
# We import node_catalog_client directly (not via the package __init__, which
# eagerly pulls in flow_widget → core → many heavy dependencies).
# ---------------------------------------------------------------------------
_REPO_ROOT = Path(__file__).parent.parent.parent.parent
_PYIRONFLOW_SRC = _REPO_ROOT / "pyironflow" / "src"
if str(_PYIRONFLOW_SRC) not in sys.path:
    sys.path.insert(0, str(_PYIRONFLOW_SRC))

# Stub out the pyironflow package __init__ before importing the submodule
if "pyironflow" not in sys.modules:
    import types
    _stub = types.ModuleType("pyironflow")
    _stub.__path__ = [str(_PYIRONFLOW_SRC / "pyironflow")]
    _stub.__package__ = "pyironflow"
    sys.modules["pyironflow"] = _stub


def _load_submodule(name: str, filename: str):
    """Import ``pyironflow.<name>`` without executing ``pyironflow/__init__``.

    When the real package is already imported — which happens as soon as any
    other test in the run touches it — reuse that module instead of executing
    the file a second time.  Two module objects for one file cannot both be
    the ``pyironflow.<name>`` attribute of the package, so the loser keeps a
    private copy of every function: ``mock.patch("pyironflow.<name>.f")``
    would then replace ``f`` on one copy while the code under test calls the
    other, and the patch silently does nothing.
    """
    dotted = f"pyironflow.{name}"
    # Reuse it wherever it was loaded from: an installed pyironflow lives in
    # site-packages, not in the source tree this file points at.
    existing = getattr(sys.modules["pyironflow"], name, None)
    if existing is not None:
        sys.modules[dotted] = existing
        return existing
    spec = importlib.util.spec_from_file_location(
        dotted, _PYIRONFLOW_SRC / "pyironflow" / filename
    )
    mod = importlib.util.module_from_spec(spec)
    sys.modules[dotted] = mod
    spec.loader.exec_module(mod)
    setattr(sys.modules["pyironflow"], name, mod)
    return mod


# Now import the module under test directly
_ncc_mod = _load_submodule("node_catalog_client", "node_catalog_client.py")

CatalogError = _ncc_mod.CatalogError
RemoteFunctionArtifact = _ncc_mod.RemoteFunctionArtifact
search = _ncc_mod.search
get_filter_options = _ncc_mod.get_filter_options
get_artifact = _ncc_mod.get_artifact


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_response(body: dict | list, status: int = 200):
    """Return a mock urllib response context manager."""
    raw = json.dumps(body).encode()
    resp = MagicMock()
    resp.read.return_value = raw
    resp.status = status
    resp.__enter__ = lambda s: s
    resp.__exit__ = MagicMock(return_value=False)
    return resp


def _patch_urlopen(response):
    return patch.object(_ncc_mod.urllib.request, "urlopen", return_value=response)


def _scored_response(artifacts: list) -> dict:
    """Wrap a list of artifact dicts in the real ScoredSearchResponse envelope."""
    return {
        "results": {
            "data": [{"score": 1.0, "node": art} for art in artifacts],
            "page": 1,
            "limit": 10,
            "total_items": len(artifacts),
            "total_pages": 1,
        }
    }


# ---------------------------------------------------------------------------
# Tests: search()
# ---------------------------------------------------------------------------

class TestSearch(unittest.TestCase):

    def _artifact_dict(self, **overrides):
        base = {
            "id": "abc123",
            "name": "Relax",
            "python_import": "pyiron_nodes.atomistics.relax.Relax",
            "brief_description": "Structural relaxation node",
            "keywords": ["atomistics"],
            "artifact_type": "function",
        }
        base.update(overrides)
        return base

    # -- happy path ----------------------------------------------------------

    def test_returns_list_of_artifacts(self):
        resp = _make_response(_scored_response([self._artifact_dict()]))
        with _patch_urlopen(resp):
            results = search("relax", base_url="http://catalog.example.com")
        self.assertEqual(len(results), 1)
        art = results[0]
        self.assertIsInstance(art, RemoteFunctionArtifact)
        self.assertEqual(art.artifact_id, "abc123")
        self.assertEqual(art.name, "Relax")
        self.assertEqual(art.python_import, "pyiron_nodes.atomistics.relax.Relax")
        self.assertEqual(art.description, "Structural relaxation node")
        self.assertEqual(art.tags, ["atomistics"])

    def test_handles_scored_search_response_format(self):
        resp = _make_response(_scored_response([self._artifact_dict()]))
        with _patch_urlopen(resp):
            results = search("relax", base_url="http://catalog.example.com")
        self.assertEqual(len(results), 1)

    # -- limit ---------------------------------------------------------------

    def test_limit_is_sent_in_the_payload(self):
        resp = _make_response(_scored_response([]))
        with patch.object(
            _ncc_mod.urllib.request, "urlopen", return_value=resp
        ) as mock_open:
            search("relax", base_url="http://catalog.example.com", limit=25)
        body = json.loads(mock_open.call_args.args[0].data.decode())
        self.assertEqual(body["limit"], 25)

    def test_limit_is_omitted_when_not_given(self):
        resp = _make_response(_scored_response([]))
        with patch.object(
            _ncc_mod.urllib.request, "urlopen", return_value=resp
        ) as mock_open:
            search("relax", base_url="http://catalog.example.com")
        body = json.loads(mock_open.call_args.args[0].data.decode())
        self.assertNotIn("limit", body)

    def test_limit_is_clamped_to_what_the_server_accepts(self):
        """Outside 1..100 the request is a 422, i.e. no results at all.

        Clamping returns a short page instead of failing the whole catalog.
        """
        resp = _make_response(_scored_response([]))
        for asked, sent in ((200, 100), (0, 1)):
            with patch.object(
                _ncc_mod.urllib.request, "urlopen", return_value=resp
            ) as mock_open:
                search(
                    "relax", base_url="http://catalog.example.com", limit=asked
                )
            body = json.loads(mock_open.call_args.args[0].data.decode())
            self.assertEqual(body["limit"], sent)

    # -- mode ----------------------------------------------------------------

    def test_mode_defaults_to_keyword_and_is_always_sent(self):
        """Never left to the server's default, which can change under us."""
        resp = _make_response(_scored_response([]))
        with patch.object(
            _ncc_mod.urllib.request, "urlopen", return_value=resp
        ) as mock_open:
            search("relax", base_url="http://catalog.example.com")
        body = json.loads(mock_open.call_args.args[0].data.decode())
        self.assertEqual(body["mode"], "keyword")

    def test_substring_mode_is_sent_when_asked(self):
        """What the sidebar's filter needs: literal matching, not ranking."""
        resp = _make_response(_scored_response([]))
        with patch.object(
            _ncc_mod.urllib.request, "urlopen", return_value=resp
        ) as mock_open:
            search(
                "elax",
                base_url="http://catalog.example.com",
                mode="substring",
            )
        body = json.loads(mock_open.call_args.args[0].data.decode())
        self.assertEqual(body["mode"], "substring")

    def test_limit_caps_a_server_that_ignores_it(self):
        """An older server returns its own page size; the cap still holds."""
        many = [self._artifact_dict(id=f"id{i}", python_import=f"pkg.mod.F{i}")
                for i in range(10)]
        resp = _make_response(_scored_response(many))
        with _patch_urlopen(resp):
            results = search(
                "relax", base_url="http://catalog.example.com", limit=3
            )
        self.assertEqual(len(results), 3)

    def test_empty_response_returns_empty_list(self):
        resp = _make_response(_scored_response([]))
        with _patch_urlopen(resp):
            results = search("nothing", base_url="http://catalog.example.com")
        self.assertEqual(results, [])

    # -- filtering -----------------------------------------------------------

    def test_workflow_artifacts_are_filtered_out(self):
        items = [
            self._artifact_dict(artifact_type="workflow"),
            self._artifact_dict(artifact_type="function", name="Keep"),
        ]
        resp = _make_response(_scored_response(items))
        with _patch_urlopen(resp):
            results = search("test", base_url="http://catalog.example.com")
        self.assertEqual(len(results), 1)
        self.assertEqual(results[0].name, "Keep")

    def test_artifact_without_python_import_is_skipped(self):
        items = [
            self._artifact_dict(python_import=""),
            self._artifact_dict(name="Good"),
        ]
        resp = _make_response(_scored_response(items))
        with _patch_urlopen(resp):
            results = search("test", base_url="http://catalog.example.com")
        self.assertEqual(len(results), 1)
        self.assertEqual(results[0].name, "Good")

    # -- no-catalog-URL behaviour -------------------------------------------

    def test_no_env_var_returns_empty_without_raising(self):
        env_backup = os.environ.pop("SIM_ATLAS_API_URL", None)
        try:
            results = search("relax")
        finally:
            if env_backup is not None:
                os.environ["SIM_ATLAS_API_URL"] = env_backup
        self.assertEqual(results, [])

    def test_env_var_used_when_base_url_is_none(self):
        resp = _make_response(_scored_response([self._artifact_dict()]))
        with _patch_urlopen(resp):
            with patch.dict(
                os.environ, {"SIM_ATLAS_API_URL": "http://env.example.com"}
            ):
                results = search("relax")
        self.assertEqual(len(results), 1)

    # -- error handling ------------------------------------------------------

    def test_http_error_raises_catalog_error(self):
        import urllib.error
        http_err = urllib.error.HTTPError(
            url="http://catalog.example.com/api/v1/search",
            code=500,
            msg="Internal Server Error",
            hdrs=None,
            fp=None,
        )
        with patch.object(
            _ncc_mod.urllib.request, "urlopen", side_effect=http_err
        ):
            with self.assertRaises(CatalogError) as ctx:
                search("relax", base_url="http://catalog.example.com")
        self.assertIn("500", str(ctx.exception))

    def test_network_error_raises_catalog_error(self):
        import urllib.error
        url_err = urllib.error.URLError(reason="Name or service not known")
        with patch.object(
            _ncc_mod.urllib.request, "urlopen", side_effect=url_err
        ):
            with self.assertRaises(CatalogError):
                search("relax", base_url="http://catalog.example.com")

    def test_catalog_error_is_not_urllib_exception(self):
        """CatalogError must not be a subclass of urllib internals."""
        import urllib.error
        self.assertFalse(issubclass(CatalogError, urllib.error.URLError))


# ---------------------------------------------------------------------------
# Tests: remote_artifact_to_node mapper (imported from treeview)
# ---------------------------------------------------------------------------

def _import_treeview_module():
    """Import treeview.py directly, bypassing pyironflow/__init__."""
    return _load_submodule("treeview", "treeview.py")


class TestRemoteArtifactToNode(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls._tv = _import_treeview_module()

    def _make_artifact(self, **kw):
        defaults = dict(
            artifact_id="id1",
            name="MyNode",
            python_import="pkg.module.MyNode",
            description="desc",
            tags=["a", "b"],
        )
        defaults.update(kw)
        return RemoteFunctionArtifact(**defaults)

    def test_mapper_preserves_all_fields(self):
        art = self._make_artifact()
        node = self._tv.remote_artifact_to_node(art)
        self.assertIsInstance(node, self._tv.RemoteNode)
        self.assertEqual(node.name, "MyNode")
        self.assertEqual(node.python_import, "pkg.module.MyNode")
        self.assertEqual(node.artifact_id, "id1")
        self.assertEqual(node.description, "desc")
        self.assertEqual(node.tags, ["a", "b"])

    def test_mapper_returns_none_for_missing_python_import(self):
        art = self._make_artifact(python_import="")
        result = self._tv.remote_artifact_to_node(art)
        self.assertIsNone(result)

    def test_mapper_falls_back_to_last_segment_for_empty_name(self):
        art = self._make_artifact(name="", python_import="pkg.module.FallbackName")
        node = self._tv.remote_artifact_to_node(art)
        self.assertEqual(node.name, "FallbackName")


# ---------------------------------------------------------------------------
# Tests: get_filter_options()
# ---------------------------------------------------------------------------

class TestGetFilterOptions(unittest.TestCase):

    def test_returns_dict_on_success(self):
        resp = _make_response({"categories": ["atomistics", "ml"]})
        with _patch_urlopen(resp):
            result = get_filter_options(base_url="http://catalog.example.com")
        self.assertIsInstance(result, dict)
        self.assertIn("categories", result)

    def test_returns_empty_dict_when_no_url(self):
        env_backup = os.environ.pop("SIM_ATLAS_API_URL", None)
        try:
            result = get_filter_options()
        finally:
            if env_backup is not None:
                os.environ["SIM_ATLAS_API_URL"] = env_backup
        self.assertEqual(result, {})

    def test_raises_catalog_error_on_http_failure(self):
        import urllib.error
        with patch.object(
            _ncc_mod.urllib.request, "urlopen",
            side_effect=urllib.error.URLError("timeout"),
        ):
            with self.assertRaises(CatalogError):
                get_filter_options(base_url="http://catalog.example.com")


# ---------------------------------------------------------------------------
# Tests: get_artifact()
# ---------------------------------------------------------------------------

class TestGetArtifact(unittest.TestCase):

    def _artifact_dict(self):
        return {
            "id": "xyz",
            "name": "SingleArtifact",
            "python_import": "pkg.SingleArtifact",
            "description": "",
            "tags": [],
            "artifact_type": "function",
        }

    def test_returns_artifact_on_success(self):
        resp = _make_response(self._artifact_dict())
        with _patch_urlopen(resp):
            art = get_artifact("xyz", base_url="http://catalog.example.com")
        self.assertIsNotNone(art)
        self.assertEqual(art.artifact_id, "xyz")

    def test_returns_none_when_no_url(self):
        env_backup = os.environ.pop("SIM_ATLAS_API_URL", None)
        try:
            result = get_artifact("xyz")
        finally:
            if env_backup is not None:
                os.environ["SIM_ATLAS_API_URL"] = env_backup
        self.assertIsNone(result)

    def test_returns_none_on_404(self):
        import urllib.error
        http_err = urllib.error.HTTPError(
            url="http://catalog.example.com/api/v1/artifacts/xyz",
            code=404,
            msg="Not Found",
            hdrs=None,
            fp=None,
        )
        with patch.object(
            _ncc_mod.urllib.request, "urlopen", side_effect=http_err
        ):
            result = get_artifact("xyz", base_url="http://catalog.example.com")
        self.assertIsNone(result)

    def test_raises_catalog_error_on_other_http_failure(self):
        import urllib.error
        http_err = urllib.error.HTTPError(
            url="http://catalog.example.com/api/v1/artifacts/xyz",
            code=503,
            msg="Service Unavailable",
            hdrs=None,
            fp=None,
        )
        with patch.object(
            _ncc_mod.urllib.request, "urlopen", side_effect=http_err
        ):
            with self.assertRaises(CatalogError):
                get_artifact("xyz", base_url="http://catalog.example.com")


# ---------------------------------------------------------------------------
# Tests: endpoint construction — every endpoint is formed relative to the
# base URL, which must already carry any version prefix (e.g. ``/api/v1``).
# Guards against a re-introduced hardcoded ``/api/v1`` that would double the
# prefix when the env var already includes it.
# ---------------------------------------------------------------------------

class TestEndpointConstruction(unittest.TestCase):

    _BASE = "http://catalog.example.com/api/v1"

    def _captured_url(self, response, call):
        """Invoke *call* with urlopen mocked and return the requested URL."""
        with patch.object(
            _ncc_mod.urllib.request, "urlopen", return_value=response
        ) as mock_open:
            call()
        req = mock_open.call_args.args[0]
        return req.full_url

    def test_search_endpoint_is_relative_to_base(self):
        resp = _make_response(_scored_response([]))
        url = self._captured_url(resp, lambda: search("relax", base_url=self._BASE))
        self.assertEqual(url, f"{self._BASE}/search")

    def test_filter_options_endpoint_is_relative_to_base(self):
        resp = _make_response({"categories": []})
        url = self._captured_url(
            resp, lambda: get_filter_options(base_url=self._BASE)
        )
        self.assertEqual(url, f"{self._BASE}/filter_options")

    def test_artifact_endpoint_is_relative_to_base(self):
        resp = _make_response(
            {"id": "xyz", "name": "A", "python_import": "pkg.A",
             "artifact_type": "function"}
        )
        url = self._captured_url(
            resp, lambda: get_artifact("xyz", base_url=self._BASE)
        )
        self.assertEqual(url, f"{self._BASE}/artifacts/xyz")

    def test_no_endpoint_double_prefixes_api_v1(self):
        """A base URL ending in /api/v1 must never yield /api/v1/api/v1/...."""
        artifact_resp = {
            "id": "id", "name": "A", "python_import": "p.A",
            "artifact_type": "function",
        }
        cases = (
            (lambda: search("q", base_url=self._BASE), _scored_response([])),
            (lambda: get_filter_options(base_url=self._BASE), {"categories": []}),
            (lambda: get_artifact("id", base_url=self._BASE), artifact_resp),
        )
        for call, body in cases:
            url = self._captured_url(_make_response(body), call)
            self.assertNotIn("/api/v1/api/v1", url)



if __name__ == "__main__":
    unittest.main()
