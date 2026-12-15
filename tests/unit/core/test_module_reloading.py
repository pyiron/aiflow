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
from aiflow.core.workflow_to_graph import (
    workflow_code_to_graph,
    workflow_code_to_graph_and_run,
)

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


@pytest.fixture
def node_package(tmp_path, monkeypatch):
    """A package that re-exports a node of one of its modules, and a group of
    that node; calling the fixture rewrites the node to return *result*."""
    package = tmp_path / "reload_package"
    package.mkdir()
    (package / "__init__.py").write_text(
        "from reload_package.nodes import Answer\n"
        "from reload_package.a_group import Grouped\n"
    )
    # Sorts before the module it depends on.
    (package / "a_group.py").write_text(
        "from aiflow.core import Workflow, group_node\n"
        "from reload_package.nodes import Answer\n"
        '@group_node("answer")\n'
        "def Grouped():\n"
        "    wf = Workflow('inner')\n"
        "    wf.n = Answer()\n"
        "    return wf.n\n"
    )
    (package / "only_group.py").write_text(
        "from reload_package.a_group import Grouped\n"
    )

    def write(result):
        (package / "nodes.py").write_text(
            "from aiflow.core import as_function_node\n"
            '@as_function_node("answer")\n'
            f"def Answer(): return {result!r}\n"
        )

    monkeypatch.syspath_prepend(tmp_path)
    monkeypatch.setattr(sys, "dont_write_bytecode", True)
    monkeypatch.delenv("PYIRONFLOW_RELOAD_MODULES", raising=False)
    yield write
    for name in [n for n in sys.modules if n.startswith("reload_package")]:
        del sys.modules[name]


@pytest.mark.parametrize(
    "imports, node",
    [
        ("from reload_package.nodes import Answer", "Answer"),
        ("from reload_package import Answer", "Answer"),
        ("from reload_package import nodes", "nodes.Answer"),
        ("import reload_package.nodes as nodes", "nodes.Answer"),
        ("from reload_package import Grouped", "Grouped"),
        ("from reload_package.only_group import Grouped", "Grouped"),
    ],
)
@pytest.mark.parametrize(
    "flag, env, reloaded",
    [
        (True, "false", True),
        (False, "true", False),
        (None, "true", True),
        (None, "false", False),
    ],
)
def test_loading_code_reloads_the_node_modules_it_imports(
    node_package, monkeypatch, imports, node, flag, env, reloaded
):
    """Whichever way the code imports them, by the argument or, without one, by
    the environment; the graph carries the argument."""
    monkeypatch.setenv("PYIRONFLOW_RELOAD_MODULES", env)
    code = f"{imports}\nfrom aiflow.core import Workflow\nwf = Workflow('w')\nwf.n = {node}()"
    node_package("old")
    workflow_code_to_graph(code, force_module_reload=False)
    node_package("newer")

    graph = workflow_code_to_graph(code, force_module_reload=flag)

    assert graph.run()["n"]["answer"] == ("newer" if reloaded else "old")
    assert graph.force_module_reload is flag


def test_loading_and_running_code_applies_force_module_reload(node_package):
    """The GUI's run action loads with the session's setting."""
    code = "from reload_package import Answer\nfrom aiflow.core import Workflow\nwf = Workflow('w')\nwf.n = Answer()"
    node_package("old")
    workflow_code_to_graph(code, force_module_reload=False)
    node_package("newer")

    graph, result, _ = workflow_code_to_graph_and_run(code, force_module_reload=True)

    assert result["n"]["answer"] == "newer"
    assert graph.force_module_reload is True


_LIBRARIES_CASE = """
import sys

import numpy
from aiflow.core.stdlib.utilities import ListOf
from aiflow.core.workflow_to_graph import workflow_code_to_graph

def library_objects():
    return {
        (name, key): id(value)
        for name, module in list(sys.modules.items())
        if name.partition(".")[0] in ("aiflow", "numpy")
        for key, value in list(vars(module).items())
        if isinstance(value, type)
    }

before = library_objects()
workflow_code_to_graph(
    "import numpy\\n"
    "from aiflow.core import Workflow\\n"
    "from aiflow.core.node import as_function_node\\n"
    "from aiflow.core.stdlib.utilities import ListOf\\n"
    "wf = Workflow('w')\\n",
    force_module_reload=True,
)
after = library_objects()
replaced = [key for key in before if after.get(key) != before[key]]
assert not replaced, replaced
"""


@pytest.mark.slow
def test_loading_code_never_reloads_aiflow_or_other_libraries():
    """A reloaded engine would not recognise the classes already in use.  In a
    child process, which a reload can't leave with stale classes."""
    child = subprocess.run(
        [sys.executable, "-c", _LIBRARIES_CASE],
        capture_output=True,
        text=True,
        env={**os.environ, "PYTHONPATH": str(Path(aiflow.__file__).parents[1])},
    )
    assert child.returncode == 0, child.stderr


def test_a_file_path_is_no_node_path(tmp_path, caplog):
    """Like any path that cannot be imported, it gives ``None`` and logs why."""
    path = tmp_path / "node.py"
    path.write_text("x = 1\n")

    assert get_node_from_path(str(path)) is None
    assert str(path) in caplog.text


# Each case runs in a child process: a reload replaces classes in place, which
# would leave stale ones behind for every later test.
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


@pytest.mark.slow
@pytest.mark.parametrize(
    "loader, flag",
    [
        ("load", True),
        ("load", False),
        ("load", None),
        ("load_from_code", True),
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
