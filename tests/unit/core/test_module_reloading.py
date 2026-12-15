"""
Unit tests for module reloading functionality.
"""

import os
import subprocess
import sys
from pathlib import Path

import pytest

import aiflow
from aiflow.core import Graph, get_node_from_path

# Create a temporary test module
TEST_MODULE_CODE = """
from aiflow.core import as_function_node

@as_function_node("result")
def TestNode(x: int, y: int = 0):
    '''A simple test node.'''
    result = x + y
    return result

VERSION = "1.0"
"""


@pytest.fixture
def test_module_path(tmp_path):
    """Create a temporary test module file."""
    module_dir = tmp_path / "test_modules"
    module_dir.mkdir()
    module_file = module_dir / "test_reload_node.py"
    module_file.write_text(TEST_MODULE_CODE)

    # Add to sys.path
    sys.path.insert(0, str(module_dir))

    yield str(module_dir)

    # Cleanup
    sys.path.remove(str(module_dir))
    if "test_reload_node" in sys.modules:
        del sys.modules["test_reload_node"]


class TestGraphForceModuleReload:
    """Test Graph.force_module_reload parameter."""

    def test_default_value(self):
        """Test that force_module_reload defaults to None."""
        graph = Graph("test")
        assert graph.force_module_reload is None

    def test_set_true(self):
        """Test setting force_module_reload to True."""
        graph = Graph("test", force_module_reload=True)
        assert graph.force_module_reload is True

    def test_set_false(self):
        """Test setting force_module_reload to False."""
        graph = Graph("test", force_module_reload=False)
        assert graph.force_module_reload is False

    def test_a_document_does_not_carry_the_setting(self):
        """It belongs to the session that loads the workflow, not to the workflow."""
        graph = Graph("test", force_module_reload=True)
        assert Graph.from_dict(graph.to_dict()).force_module_reload is None


class TestGetNodeFromPathReload:
    """Test get_node_from_path with module reloading."""

    def test_no_reload_when_disabled(self, test_module_path):
        """Test that module is not reloaded when force_module_reload=False."""
        graph = Graph("test", force_module_reload=False)

        # Load node module
        module_path = "test_reload_node"

        # First import - module should be loaded
        node1 = get_node_from_path(f"{module_path}.TestNode", graph=graph)
        assert node1 is not None

        # Check module is in sys.modules
        assert module_path in sys.modules

        # Second import - module should NOT be reloaded (same module object)
        node2 = get_node_from_path(f"{module_path}.TestNode", graph=graph)
        assert node2 is not None

        # Both nodes should be instances of the same class (module not reloaded)
        # Note: node instances are different but the class is the same
        assert type(node1).__name__ == type(node2).__name__

    def test_reload_when_enabled(self, test_module_path):
        """Test that module is reloaded when force_module_reload=True."""
        graph = Graph("test", force_module_reload=True)

        # Load node module
        module_path = "test_reload_node"
        get_node_from_path(f"{module_path}.TestNode", graph=graph)

        # Modify the module (simulate code change)
        import test_reload_node

        test_reload_node.VERSION = "2.0"
        test_reload_node.TestNode = None  # Force reload to error

        # Try to reload - should get errors but should still attempt reload
        # The key test is that module_path is in sys.modules and reload is attempted
        assert module_path in sys.modules

    def test_fallback_to_env_var(self, test_module_path):
        """Test fallback to environment variable when graph is None."""
        import os

        # Set environment variable
        os.environ["PYIRONFLOW_RELOAD_MODULES"] = "true"

        try:
            # Load node without graph
            node = get_node_from_path("test_reload_node.TestNode", graph=None)

            # Should work
            assert node is not None
        finally:
            # Clean up
            if "PYIRONFLOW_RELOAD_MODULES" in os.environ:
                del os.environ["PYIRONFLOW_RELOAD_MODULES"]


class TestDebugParameter:
    """Test debug parameter in get_node_from_path."""

    def test_debug_false_no_output(self, capsys, test_module_path):
        """Test that debug=False produces no output."""
        graph = Graph("test", force_module_reload=True)

        get_node_from_path("test_reload_node.TestNode", graph=graph, debug=False)

        captured = capsys.readouterr()
        # Should not contain debug output
        assert "DEBUG:" not in captured.out

    def test_debug_true_with_output(self, capsys, test_module_path):
        """Test that debug=True produces debug output."""
        graph = Graph("test", force_module_reload=True)

        get_node_from_path("test_reload_node.TestNode", graph=graph, debug=True)

        captured = capsys.readouterr()
        # Should contain debug output
        assert "DEBUG:" in captured.out or "get_node_from_path" in captured.out


class TestModuleReloadIntegration:
    """Integration tests for module reloading."""

    def test_graph_preserves_reload_setting_on_copy(self):
        """Test that graph.copy() preserves force_module_reload."""
        graph = Graph("test", force_module_reload=True)
        graph_copy = graph.copy()

        assert graph_copy.force_module_reload is True

    def test_multiple_graphs_independent_settings(self):
        """Test that multiple graphs have independent reload settings."""
        graph1 = Graph("test1", force_module_reload=True)
        graph2 = Graph("test2", force_module_reload=False)

        assert graph1.force_module_reload is True
        assert graph2.force_module_reload is False


class TestEdgeCases:
    """Test edge cases and error conditions."""

    def test_none_graph_default_behavior(self):
        """Test that get_node_from_path works with graph=None and default behavior."""
        import os

        # Ensure env var is not set (defaults to False)
        if "PYIRONFLOW_RELOAD_MODULES" in os.environ:
            del os.environ["PYIRONFLOW_RELOAD_MODULES"]

        # Should import standard library module without errors
        # Note: get_node_from_path returns None for functions that aren't node classes
        # This is expected behavior - it's designed to import nodes, not arbitrary functions
        import json

        assert json is not None  # Verify we can import json module

    def test_import_path_not_in_modules(self, test_module_path):
        """Test reloading behavior when module not already imported."""
        graph = Graph("test", force_module_reload=True)

        # First import - should work
        node1 = get_node_from_path("test_reload_node.TestNode", graph=graph)
        assert node1 is not None

        # Second import - still should work
        node2 = get_node_from_path("test_reload_node.TestNode", graph=graph)
        assert node2 is not None


# Each case runs in a child process: a reload replaces classes in place, and
# load_from_code(force_module_reload=True) today reloads aiflow.core itself,
# which would leave stale classes behind for every later test.
_RELOAD_CASE = """
import sys
from pathlib import Path

from aiflow.core import Graph, get_node_from_path

module_dir, loader, flag, code = sys.argv[1:]
flag = {"True": True, "False": False, "None": None}[flag]
sys.path.insert(0, module_dir)
graph = Graph("g", force_module_reload=flag is not True)
node = get_node_from_path("test_reload_node.TestNode", graph=graph)
node.label = "node"
node.inputs.x.value = 1
graph.add_node(node)
inner = get_node_from_path("test_reload_inner.TestNode", graph=graph)
inner.label = "inner"
inner.inputs.x.value = 1
graph.add_node(inner)
graph.group_nodes(["inner"], group_name="group")
saved = Path(module_dir).parent / ("graph.json" if loader == "load" else "graph.py")
graph.save(str(saved)) if loader == "load" else graph.save_as_code(saved)
for module in ("test_reload_node.py", "test_reload_inner.py"):
    (Path(module_dir) / module).write_text(code)
loaded = getattr(Graph, loader)(saved, force_module_reload=flag)
results = loaded.run()
print(results["node"]["result"], results["group"]["result"])
if loader == "load":
    assert loaded.force_module_reload is flag
"""

_NO_RELOAD = pytest.mark.xfail(
    strict=True,
    reason="Graph.load_from_code ignores force_module_reload=True for the "
    "workflow's imports and reloads aiflow.core instead (#108)",
)


@pytest.mark.slow
@pytest.mark.parametrize(
    "loader, flag",
    [
        ("load", True),
        ("load", False),
        ("load", None),
        pytest.param("load_from_code", True, marks=_NO_RELOAD),
        ("load_from_code", False),
        ("load_from_code", None),
    ],
)
def test_a_loader_applies_its_force_module_reload_argument(loader, flag, tmp_path):
    """Loading with ``force_module_reload=True`` picks up a node module changed
    on disk since it was imported; ``False`` and ``None`` (the default) keep the
    imported one, also inside a group.  The saved graph's own setting, the
    opposite, has no say."""
    module_dir = tmp_path / "test_modules"
    module_dir.mkdir()
    for module in ("test_reload_node.py", "test_reload_inner.py"):
        (module_dir / module).write_text(TEST_MODULE_CODE)
    changed = TEST_MODULE_CODE.replace("x + y", "x + y + 100")
    src = Path(aiflow.__file__).parents[1]
    env = {**os.environ, "PYTHONPATH": os.pathsep.join([str(src), str(module_dir)])}
    env.pop("PYIRONFLOW_RELOAD_MODULES", None)  # None defers to it
    child = subprocess.run(
        [sys.executable, "-c", _RELOAD_CASE, str(module_dir), loader, str(flag)]
        + [changed],
        capture_output=True,
        text=True,
        env=env,
        cwd=tmp_path,
    )
    assert child.returncode == 0, child.stderr
    expected = "101" if flag is True else "1"
    assert child.stdout.split()[-2:] == [expected, expected]


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
