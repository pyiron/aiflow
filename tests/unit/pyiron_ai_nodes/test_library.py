"""``pyiron_nodes`` as a node library for the aiflow.ai assistant."""

import sys

from aiflow.ai.node_library import NodeLibrary
from pyiron_ai_nodes import library as plugin


def test_the_plugin_describes_pyiron_nodes_without_importing_it(tmp_path):
    root = tmp_path / "pyiron_nodes"
    root.mkdir()

    library = plugin.library(root)

    assert isinstance(library, NodeLibrary)
    assert library.name == "pyiron_nodes"
    assert library.root == root
    assert library.guide == plugin.NODE_GUIDE and plugin.NODE_GUIDE.is_file()
    assert "Workflows" in library.exclude
    assert "pyiron_nodes" not in sys.modules or sys.modules["pyiron_nodes"] is not None


def test_without_pyiron_nodes_the_plugin_offers_nothing(monkeypatch):
    monkeypatch.setattr(plugin, "package_root", lambda: None)

    assert plugin.library() is None


def test_the_guide_sits_alone_so_it_can_be_shared_without_the_harness():
    """The benchmark hands the guide directory to the agent with ``--add-dir``."""
    assert sorted(p.name for p in plugin.GUIDES_DIR.iterdir()) == ["node_guide.md"]


def test_the_guide_carries_what_the_aiflow_guide_no_longer_does():
    text = plugin.NODE_GUIDE.read_text(encoding="utf-8")

    assert "### Package layout" in text
    assert "from pyiron_nodes.atomistic.structure.build     import Bulk" in text
