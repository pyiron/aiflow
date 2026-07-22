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

# Now import the module under test directly
_ncc_spec = importlib.util.spec_from_file_location(
    "pyironflow.node_catalog_client",
    _PYIRONFLOW_SRC / "pyironflow" / "node_catalog_client.py",
)
_ncc_mod = importlib.util.module_from_spec(_ncc_spec)
sys.modules["pyironflow.node_catalog_client"] = _ncc_mod
_ncc_spec.loader.exec_module(_ncc_mod)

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


# ---------------------------------------------------------------------------
# Tests: search()
# ---------------------------------------------------------------------------

class TestSearch(unittest.TestCase):

    def _artifact_dict(self, **overrides):
        base = {
            "id": "abc123",
            "name": "Relax",
            "python_import": "pyiron_nodes.atomistics.relax.Relax",
            "description": "Structural relaxation node",
            "tags": ["atomistics"],
            "artifact_type": "function",
        }
        base.update(overrides)
        return base

    # -- happy path ----------------------------------------------------------

    def test_returns_list_of_artifacts(self):
        resp = _make_response([self._artifact_dict()])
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

    def test_response_wrapped_in_results_key(self):
        resp = _make_response({"results": [self._artifact_dict()]})
        with _patch_urlopen(resp):
            results = search("relax", base_url="http://catalog.example.com")
        self.assertEqual(len(results), 1)

    def test_response_wrapped_in_items_key(self):
        resp = _make_response({"items": [self._artifact_dict()]})
        with _patch_urlopen(resp):
            results = search("relax", base_url="http://catalog.example.com")
        self.assertEqual(len(results), 1)

    def test_response_wrapped_in_data_key(self):
        resp = _make_response({"data": [self._artifact_dict()]})
        with _patch_urlopen(resp):
            results = search("relax", base_url="http://catalog.example.com")
        self.assertEqual(len(results), 1)

    def test_empty_response_returns_empty_list(self):
        resp = _make_response([])
        with _patch_urlopen(resp):
            results = search("nothing", base_url="http://catalog.example.com")
        self.assertEqual(results, [])

    # -- filtering -----------------------------------------------------------

    def test_workflow_artifacts_are_filtered_out(self):
        items = [
            self._artifact_dict(artifact_type="workflow"),
            self._artifact_dict(artifact_type="function", name="Keep"),
        ]
        resp = _make_response(items)
        with _patch_urlopen(resp):
            results = search("test", base_url="http://catalog.example.com")
        self.assertEqual(len(results), 1)
        self.assertEqual(results[0].name, "Keep")

    def test_artifact_without_python_import_is_skipped(self):
        items = [
            self._artifact_dict(python_import=""),
            self._artifact_dict(name="Good"),
        ]
        resp = _make_response(items)
        with _patch_urlopen(resp):
            results = search("test", base_url="http://catalog.example.com")
        self.assertEqual(len(results), 1)
        self.assertEqual(results[0].name, "Good")

    # -- no-catalog-URL behaviour -------------------------------------------

    def test_no_env_var_returns_empty_without_raising(self):
        env_backup = os.environ.pop("PYIRON_CATALOG_URL", None)
        try:
            results = search("relax")
        finally:
            if env_backup is not None:
                os.environ["PYIRON_CATALOG_URL"] = env_backup
        self.assertEqual(results, [])

    def test_env_var_used_when_base_url_is_none(self):
        resp = _make_response([self._artifact_dict()])
        with _patch_urlopen(resp):
            with patch.dict(
                os.environ, {"PYIRON_CATALOG_URL": "http://env.example.com"}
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
    _tv_spec = importlib.util.spec_from_file_location(
        "pyironflow.treeview",
        _PYIRONFLOW_SRC / "pyironflow" / "treeview.py",
    )
    _tv_mod = importlib.util.module_from_spec(_tv_spec)
    sys.modules["pyironflow.treeview"] = _tv_mod
    _tv_spec.loader.exec_module(_tv_mod)
    return _tv_mod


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
        env_backup = os.environ.pop("PYIRON_CATALOG_URL", None)
        try:
            result = get_filter_options()
        finally:
            if env_backup is not None:
                os.environ["PYIRON_CATALOG_URL"] = env_backup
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
        env_backup = os.environ.pop("PYIRON_CATALOG_URL", None)
        try:
            result = get_artifact("xyz")
        finally:
            if env_backup is not None:
                os.environ["PYIRON_CATALOG_URL"] = env_backup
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


if __name__ == "__main__":
    unittest.main()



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
    return patch("pyironflow.node_catalog_client.urllib.request.urlopen", return_value=response)


# ---------------------------------------------------------------------------
# Tests: search()
# ---------------------------------------------------------------------------

class TestSearch(unittest.TestCase):

    def _artifact_dict(self, **overrides):
        base = {
            "id": "abc123",
            "name": "Relax",
            "python_import": "pyiron_nodes.atomistics.relax.Relax",
            "description": "Structural relaxation node",
            "tags": ["atomistics"],
            "artifact_type": "function",
        }
        base.update(overrides)
        return base

    # -- happy path ----------------------------------------------------------

    def test_returns_list_of_artifacts(self):
        resp = _make_response([self._artifact_dict()])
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

    def test_response_wrapped_in_results_key(self):
        resp = _make_response({"results": [self._artifact_dict()]})
        with _patch_urlopen(resp):
            results = search("relax", base_url="http://catalog.example.com")
        self.assertEqual(len(results), 1)

    def test_response_wrapped_in_items_key(self):
        resp = _make_response({"items": [self._artifact_dict()]})
        with _patch_urlopen(resp):
            results = search("relax", base_url="http://catalog.example.com")
        self.assertEqual(len(results), 1)

    def test_response_wrapped_in_data_key(self):
        resp = _make_response({"data": [self._artifact_dict()]})
        with _patch_urlopen(resp):
            results = search("relax", base_url="http://catalog.example.com")
        self.assertEqual(len(results), 1)

    def test_empty_response_returns_empty_list(self):
        resp = _make_response([])
        with _patch_urlopen(resp):
            results = search("nothing", base_url="http://catalog.example.com")
        self.assertEqual(results, [])

    # -- filtering -----------------------------------------------------------

    def test_workflow_artifacts_are_filtered_out(self):
        items = [
            self._artifact_dict(artifact_type="workflow"),
            self._artifact_dict(artifact_type="function", name="Keep"),
        ]
        resp = _make_response(items)
        with _patch_urlopen(resp):
            results = search("test", base_url="http://catalog.example.com")
        self.assertEqual(len(results), 1)
        self.assertEqual(results[0].name, "Keep")

    def test_artifact_without_python_import_is_skipped(self):
        items = [
            self._artifact_dict(python_import=""),
            self._artifact_dict(name="Good"),
        ]
        resp = _make_response(items)
        with _patch_urlopen(resp):
            results = search("test", base_url="http://catalog.example.com")
        self.assertEqual(len(results), 1)
        self.assertEqual(results[0].name, "Good")

    # -- no-catalog-URL behaviour -------------------------------------------

    def test_no_env_var_returns_empty_without_raising(self):
        env_backup = os.environ.pop("PYIRON_CATALOG_URL", None)
        try:
            results = search("relax")
        finally:
            if env_backup is not None:
                os.environ["PYIRON_CATALOG_URL"] = env_backup
        self.assertEqual(results, [])

    def test_env_var_used_when_base_url_is_none(self):
        resp = _make_response([self._artifact_dict()])
        with _patch_urlopen(resp):
            with patch.dict(
                os.environ, {"PYIRON_CATALOG_URL": "http://env.example.com"}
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
        with patch(
            "pyironflow.node_catalog_client.urllib.request.urlopen",
            side_effect=http_err,
        ):
            with self.assertRaises(CatalogError) as ctx:
                search("relax", base_url="http://catalog.example.com")
        self.assertIn("500", str(ctx.exception))

    def test_network_error_raises_catalog_error(self):
        import urllib.error
        url_err = urllib.error.URLError(reason="Name or service not known")
        with patch(
            "pyironflow.node_catalog_client.urllib.request.urlopen",
            side_effect=url_err,
        ):
            with self.assertRaises(CatalogError):
                search("relax", base_url="http://catalog.example.com")

    def test_catalog_error_is_not_requests_exception(self):
        """CatalogError must not be a subclass of urllib internals."""
        import urllib.error
        self.assertFalse(issubclass(CatalogError, urllib.error.URLError))


# ---------------------------------------------------------------------------
# Tests: remote_artifact_to_node mapper (imported from treeview)
# ---------------------------------------------------------------------------

class TestRemoteArtifactToNode(unittest.TestCase):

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
        # Import mapper from treeview without needing the core module
        # (root_path is not None so core is not imported)
        sys.path.insert(0, str(_PYIRONFLOW_SRC))
        from pyironflow.treeview import remote_artifact_to_node, RemoteNode

        art = self._make_artifact()
        node = remote_artifact_to_node(art)

        self.assertIsInstance(node, RemoteNode)
        self.assertEqual(node.name, "MyNode")
        self.assertEqual(node.python_import, "pkg.module.MyNode")
        self.assertEqual(node.artifact_id, "id1")
        self.assertEqual(node.description, "desc")
        self.assertEqual(node.tags, ["a", "b"])

    def test_mapper_returns_none_for_missing_python_import(self):
        from pyironflow.treeview import remote_artifact_to_node

        art = self._make_artifact(python_import="")
        result = remote_artifact_to_node(art)
        self.assertIsNone(result)

    def test_mapper_falls_back_to_last_segment_for_empty_name(self):
        from pyironflow.treeview import remote_artifact_to_node

        art = self._make_artifact(name="", python_import="pkg.module.FallbackName")
        node = remote_artifact_to_node(art)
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
        env_backup = os.environ.pop("PYIRON_CATALOG_URL", None)
        try:
            result = get_filter_options()
        finally:
            if env_backup is not None:
                os.environ["PYIRON_CATALOG_URL"] = env_backup
        self.assertEqual(result, {})

    def test_raises_catalog_error_on_http_failure(self):
        import urllib.error
        with patch(
            "pyironflow.node_catalog_client.urllib.request.urlopen",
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
        env_backup = os.environ.pop("PYIRON_CATALOG_URL", None)
        try:
            result = get_artifact("xyz")
        finally:
            if env_backup is not None:
                os.environ["PYIRON_CATALOG_URL"] = env_backup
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
        with patch(
            "pyironflow.node_catalog_client.urllib.request.urlopen",
            side_effect=http_err,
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
        with patch(
            "pyironflow.node_catalog_client.urllib.request.urlopen",
            side_effect=http_err,
        ):
            with self.assertRaises(CatalogError):
                get_artifact("xyz", base_url="http://catalog.example.com")


if __name__ == "__main__":
    unittest.main()
