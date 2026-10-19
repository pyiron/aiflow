"""
tests/unit/core/test_treeview_remote.py
=======================================
Unit tests for the remote-catalog integration in TreeView.

All external calls (node_catalog_client.search) are mocked so no live
network access is needed.  ipytree and ipywidgets *are* imported, but no
Jupyter kernel is required.
"""

import importlib
import importlib.util
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

# ---------------------------------------------------------------------------
# Make the modules importable without the full conda environment.
# We import treeview.py and node_catalog_client.py directly, bypassing
# pyironflow/__init__.py which eagerly imports flow_widget → core → heavy deps.
# ---------------------------------------------------------------------------
_REPO_ROOT = Path(__file__).parent.parent.parent.parent
_PYIRONFLOW_SRC = _REPO_ROOT / "pyironflow" / "src"
if str(_PYIRONFLOW_SRC) not in sys.path:
    sys.path.insert(0, str(_PYIRONFLOW_SRC))

# Stub the pyironflow package before loading submodules so Python does not
# try to execute __init__.py.
if "pyironflow" not in sys.modules:
    import types as _types
    _stub = _types.ModuleType("pyironflow")
    _stub.__path__ = [str(_PYIRONFLOW_SRC / "pyironflow")]
    _stub.__package__ = "pyironflow"
    sys.modules["pyironflow"] = _stub


def _load_module(name: str, filepath: Path):
    """Load a single Python file as a named module, caching in sys.modules."""
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, filepath)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


_ncc = _load_module(
    "pyironflow.node_catalog_client",
    _PYIRONFLOW_SRC / "pyironflow" / "node_catalog_client.py",
)
_tv = _load_module(
    "pyironflow.treeview",
    _PYIRONFLOW_SRC / "pyironflow" / "treeview.py",
)

CatalogError = _ncc.CatalogError
RemoteFunctionArtifact = _ncc.RemoteFunctionArtifact
RemoteNode = _tv.RemoteNode
TreeView = _tv.TreeView
remote_artifact_to_node = _tv.remote_artifact_to_node
_UNSET = _tv._UNSET


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_artifact(name="Relax", python_import="pyiron_nodes.relax.Relax", **kw):
    defaults = dict(
        artifact_id="id1",
        name=name,
        python_import=python_import,
        description="desc",
        tags=[],
    )
    defaults.update(kw)
    return RemoteFunctionArtifact(**defaults)


def _make_tree_view(tmp_path, catalog_url=_UNSET):
    """Create a minimal TreeView pointing at a temp directory."""
    # Create a dummy .py file so the tree has something to show
    (tmp_path / "dummy.py").write_text("# empty\n")
    return TreeView(
        root_path=tmp_path,
        flow_widget=None,
        log=None,
        show_toolbar=False,
        catalog_base_url=catalog_url,
    )


# ---------------------------------------------------------------------------
# Tests: RemoteNode dataclass and mapper
# ---------------------------------------------------------------------------

class TestRemoteNode(unittest.TestCase):

    def test_remote_node_fields(self):
        node = RemoteNode(
            name="MyNode",
            python_import="pkg.MyNode",
            artifact_id="abc",
            description="a desc",
            tags=["tag1"],
        )
        self.assertEqual(node.name, "MyNode")
        self.assertEqual(node.python_import, "pkg.MyNode")
        self.assertEqual(node.artifact_id, "abc")
        self.assertEqual(node.description, "a desc")
        self.assertEqual(node.tags, ["tag1"])

    def test_remote_node_default_description_and_tags(self):
        node = RemoteNode(name="X", python_import="p.X", artifact_id="1")
        self.assertEqual(node.description, "")
        self.assertEqual(node.tags, [])

    def test_mapper_preserves_fields(self):
        art = _make_artifact(description="relaxation", tags=["phys"])
        node = remote_artifact_to_node(art)
        self.assertEqual(node.name, "Relax")
        self.assertEqual(node.python_import, "pyiron_nodes.relax.Relax")
        self.assertEqual(node.artifact_id, "id1")
        self.assertEqual(node.description, "relaxation")
        self.assertEqual(node.tags, ["phys"])

    def test_mapper_returns_none_for_empty_import(self):
        art = _make_artifact(python_import="")
        self.assertIsNone(remote_artifact_to_node(art))

    def test_mapper_uses_last_segment_when_name_empty(self):
        art = _make_artifact(name="", python_import="pkg.module.FuncName")
        node = remote_artifact_to_node(art)
        self.assertEqual(node.name, "FuncName")


# ---------------------------------------------------------------------------
# Tests: TreeView._remote_mode property
# ---------------------------------------------------------------------------

class TestRemoteMode(unittest.TestCase):

    def test_remote_mode_false_when_no_catalog_url(self):
        with tempfile.TemporaryDirectory() as d:
            tv = _make_tree_view(Path(d), catalog_url=None)
            tv._filter = "relax"
            self.assertFalse(tv._remote_mode)

    def test_remote_mode_false_when_empty_query(self):
        with tempfile.TemporaryDirectory() as d:
            tv = _make_tree_view(Path(d), catalog_url="http://catalog.example.com")
            tv._filter = ""
            self.assertFalse(tv._remote_mode)

    def test_remote_mode_true_when_url_and_query(self):
        with tempfile.TemporaryDirectory() as d:
            tv = _make_tree_view(Path(d), catalog_url="http://catalog.example.com")
            tv._filter = "relax"
            self.assertTrue(tv._remote_mode)


# ---------------------------------------------------------------------------
# Tests: TreeView.on_click with RemoteNode
# ---------------------------------------------------------------------------

class TestOnClickRemoteNode(unittest.TestCase):

    def test_remote_node_click_calls_add_node(self):
        with tempfile.TemporaryDirectory() as d:
            tv = _make_tree_view(Path(d))
            mock_fw = MagicMock()
            tv.flow_widget = mock_fw

            remote = RemoteNode(
                name="Relax",
                python_import="pyiron_nodes.relax.Relax",
                artifact_id="id1",
            )
            # Simulate an ipytree node whose .path is a RemoteNode
            from ipytree import Node
            ipy_node = Node("Relax")
            ipy_node.path = remote

            tv.on_click(ipy_node)
            mock_fw.add_node.assert_called_once_with(
                "pyiron_nodes.relax.Relax", "Relax"
            )

    def test_remote_node_click_no_flow_widget_does_not_raise(self):
        with tempfile.TemporaryDirectory() as d:
            tv = _make_tree_view(Path(d))
            tv.flow_widget = None

            remote = RemoteNode(
                name="X", python_import="pkg.X", artifact_id="2"
            )
            from ipytree import Node
            ipy_node = Node("X")
            ipy_node.path = remote

            # Should not raise
            tv.on_click(ipy_node)


# ---------------------------------------------------------------------------
# Tests: TreeView._add_remote_results
# ---------------------------------------------------------------------------

class TestAddRemoteResults(unittest.TestCase):

    def _make_tv_with_catalog(self, tmp_path):
        return _make_tree_view(tmp_path, catalog_url="http://catalog.example.com")

    def test_remote_results_added_to_tree(self):
        with tempfile.TemporaryDirectory() as d:
            tv = self._make_tv_with_catalog(Path(d))
            tv._filter = "relax"

            artifacts = [_make_artifact()]
            with patch(
                "pyironflow.node_catalog_client.search", return_value=artifacts
            ):
                tv._add_remote_results(tv.gui, "relax")

            # The tree should now have at least one child (Remote Results header)
            top_names = [n.name for n in tv.gui.nodes]
            self.assertTrue(
                any("Remote" in name for name in top_names),
                f"Expected a 'Remote Results' node, got: {top_names}",
            )

    def test_remote_results_leaf_has_correct_path(self):
        with tempfile.TemporaryDirectory() as d:
            tv = self._make_tv_with_catalog(Path(d))
            tv._filter = "relax"

            artifacts = [_make_artifact()]
            with patch(
                "pyironflow.node_catalog_client.search", return_value=artifacts
            ):
                tv._add_remote_results(tv.gui, "relax")

            # Find the remote results section
            remote_header = next(
                (n for n in tv.gui.nodes if "Remote" in n.name), None
            )
            self.assertIsNotNone(remote_header)
            # Its children should be RemoteNode leaves
            self.assertGreater(len(remote_header.nodes), 0)
            leaf = remote_header.nodes[0]
            self.assertIsInstance(leaf.path, RemoteNode)
            self.assertEqual(leaf.path.python_import, "pyiron_nodes.relax.Relax")

    def test_catalog_error_triggers_local_fallback(self):
        with tempfile.TemporaryDirectory() as d:
            tv = self._make_tv_with_catalog(Path(d))
            tv._filter = "dummy"

            mock_log = MagicMock()
            tv.log = mock_log

            with patch(
                "pyironflow.node_catalog_client.search",
                side_effect=CatalogError("network down"),
            ):
                with patch.object(tv, "_add_nodes_filtered") as mock_local:
                    tv._add_remote_results(tv.gui, "dummy")
                    mock_local.assert_called_once()

    def test_empty_remote_results_triggers_local_fallback(self):
        with tempfile.TemporaryDirectory() as d:
            tv = self._make_tv_with_catalog(Path(d))
            tv._filter = "nothing"

            with patch(
                "pyironflow.node_catalog_client.search", return_value=[]
            ):
                with patch.object(tv, "_add_nodes_filtered") as mock_local:
                    tv._add_remote_results(tv.gui, "nothing")
                    mock_local.assert_called_once()


# ---------------------------------------------------------------------------
# Tests: TreeView._build_tree routing
# ---------------------------------------------------------------------------

class TestBuildTreeRouting(unittest.TestCase):

    def test_empty_query_uses_local_tree(self):
        with tempfile.TemporaryDirectory() as d:
            tv = _make_tree_view(Path(d), catalog_url="http://catalog.example.com")
            tv._filter = ""  # empty → local
            with patch.object(tv, "add_nodes") as mock_add, \
                 patch.object(tv, "_add_nodes_filtered") as mock_filt, \
                 patch.object(tv, "_add_remote_results") as mock_remote:
                tv._build_tree()
                mock_add.assert_called_once()
                mock_filt.assert_not_called()
                mock_remote.assert_not_called()

    def test_non_empty_query_with_catalog_uses_remote(self):
        with tempfile.TemporaryDirectory() as d:
            tv = _make_tree_view(Path(d), catalog_url="http://catalog.example.com")
            tv._filter = "relax"
            with patch.object(tv, "add_nodes") as mock_add, \
                 patch.object(tv, "_add_nodes_filtered") as mock_filt, \
                 patch.object(tv, "_add_remote_results") as mock_remote:
                tv._build_tree()
                mock_remote.assert_called_once()
                mock_add.assert_not_called()

    def test_non_empty_query_without_catalog_uses_local_filter(self):
        with tempfile.TemporaryDirectory() as d:
            tv = _make_tree_view(Path(d), catalog_url=None)
            tv._filter = "relax"
            with patch.object(tv, "add_nodes") as mock_add, \
                 patch.object(tv, "_add_nodes_filtered") as mock_filt, \
                 patch.object(tv, "_add_remote_results") as mock_remote:
                tv._build_tree()
                mock_filt.assert_called_once()
                mock_remote.assert_not_called()
                mock_add.assert_not_called()


# ---------------------------------------------------------------------------
# Tests: existing local search behavior regression
# ---------------------------------------------------------------------------

class TestLocalSearchRegression(unittest.TestCase):
    """Ensure existing local filtered search still works when no catalog URL."""

    def setUp(self):
        self._tmpdir = tempfile.mkdtemp()
        self._path = Path(self._tmpdir)
        # Create a simple .py file with a recognisable name
        (self._path / "atomistics.py").write_text(
            "# dummy\ndef relax(): pass\n"
        )

    def tearDown(self):
        import shutil
        shutil.rmtree(self._tmpdir, ignore_errors=True)

    def test_empty_query_shows_all_nodes(self):
        tv = _make_tree_view(self._path, catalog_url=None)
        tv._filter = ""
        tv._build_tree()
        names = [n.name for n in tv.gui.nodes]
        self.assertIn("atomistics", names)

    def test_matching_query_shows_file(self):
        tv = _make_tree_view(self._path, catalog_url=None)
        tv._filter = "atomistics"
        tv._build_tree()
        names = [n.name for n in tv.gui.nodes]
        self.assertIn("atomistics", names)

    def test_non_matching_query_hides_file(self):
        tv = _make_tree_view(self._path, catalog_url=None)
        tv._filter = "zzznomatch"
        tv._build_tree()
        self.assertEqual(len(tv.gui.nodes), 0)

    def test_catalog_url_from_env_var_is_picked_up(self):
        import os
        with patch.dict(os.environ, {"SIM_ATLAS_API_URL": "http://env.example.com"}):
            tv = _make_tree_view(self._path)  # no explicit catalog_url
        self.assertEqual(tv._catalog_url, "http://env.example.com")

    def test_explicit_catalog_url_overrides_env(self):
        import os
        with patch.dict(os.environ, {"SIM_ATLAS_API_URL": "http://env.example.com"}):
            tv = _make_tree_view(self._path, catalog_url="http://explicit.example.com")
        self.assertEqual(tv._catalog_url, "http://explicit.example.com")


# ---------------------------------------------------------------------------
# Tests: debounce timer
# ---------------------------------------------------------------------------

class TestDebounce(unittest.TestCase):
    """Check that remote searches are debounced."""

    @pytest.mark.slow
    def test_debounce_timer_is_cancelled_on_rapid_input(self):
        with tempfile.TemporaryDirectory() as d:
            tv = _make_tree_view(Path(d), catalog_url="http://catalog.example.com")

            fired_count = [0]

            def fake_build():
                fired_count[0] += 1

            with patch.object(tv, "_do_build_tree", side_effect=fake_build):
                # Simulate rapid typing — 3 changes within 100 ms
                tv._filter = "r"
                tv._on_search_change({"new": "r"})
                tv._filter = "re"
                tv._on_search_change({"new": "re"})
                tv._filter = "rel"
                tv._on_search_change({"new": "rel"})
                # Wait for the debounce window (400 ms) to expire
                time.sleep(0.6)

            # Only the final timer should have fired
            self.assertEqual(fired_count[0], 1)


if __name__ == "__main__":
    unittest.main()
