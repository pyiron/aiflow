"""The node index, and how the assistant finds the node library to index."""

import pathlib

from aiflow.ai import node_library as nl


# --------------------------------------------------------------------------- #
#  Node index                                                                  #
# --------------------------------------------------------------------------- #


def _toy_library(root: pathlib.Path) -> pathlib.Path:
    lib = root / "my_nodes"
    (lib / "atomistic").mkdir(parents=True)
    (lib / "Workflows").mkdir()
    (lib / "atomistic" / "engine.py").write_text(
        "from aiflow.core import as_function_node, group_node\n"
        "@as_function_node('engine')\n"
        "def Emt(fix: bool = True):\n"
        "    '''The ASE EMT potential. Second line is not indexed.'''\n"
        "    return 1\n"
        "@as_function_node\n"
        "def Pair(a: int = 1):\n"
        "    return a, a\n"
        "@group_node('out')\n"
        "def Combo(x: int = 0):\n"
        "    return x\n"
        "def not_a_node(x):\n"
        "    return x\n"
    )
    (lib / "broken.py").write_text(
        "import a_package_that_is_not_installed\n"
        "from aiflow.core import as_function_node\n"
        "@as_function_node('y')\n"
        "def Survivor(x: int = 0):\n"
        "    return x\n"
    )
    (lib / "Workflows" / "solved.py").write_text(
        "from aiflow.core import as_function_node\n"
        "@as_function_node('answer')\n"
        "def TheAnswer():\n"
        "    return 42\n"
    )
    return lib


def test_node_index_lists_every_node_with_its_ports(tmp_path):
    index = nl.build_node_index(_toy_library(tmp_path))

    assert "## my_nodes.atomistic.engine" in index
    assert "`Emt(fix: bool=True)` -> engine" in index
    assert "The ASE EMT potential." in index
    assert "`Pair(a: int=1)` -> a, a" in index, "labels come from the return statement"
    assert "[group]" in index and "Combo" in index
    assert "not_a_node" not in index, "only decorated nodes are nodes"


def test_node_index_survives_a_module_whose_dependency_is_missing(tmp_path):
    """Pure ``ast``: the index must not inherit the library's import problems.

    This is the whole reason it is parsed rather than imported — the drift that
    broke ``M3GNet`` would otherwise have taken the catalogue down with it.
    """
    index = nl.build_node_index(_toy_library(tmp_path))

    assert "`Survivor(x: int=0)` -> y" in index


def test_write_node_index_lands_in_the_agents_workdir_not_the_library(tmp_path):
    lib = _toy_library(tmp_path)
    workdir = tmp_path / "run"

    target = nl.write_node_index(lib, workdir)

    assert target == workdir / nl.NODE_INDEX_NAME
    assert target.is_file() and "Emt" in target.read_text()
    assert not (lib / nl.NODE_INDEX_NAME).exists(), "never write into the library"


def test_return_labels_ignores_a_nested_helpers_return():
    import ast

    func = ast.parse(
        "def node(x):\n"
        "    def helper(v):\n"
        "        return v.energy()\n"
        "    a = helper(x)\n"
        "    return a, x\n"
    ).body[0]
    assert nl._return_labels(func) == ["a", "x"]


def test_node_index_names_modules_after_the_import_name_not_the_directory(tmp_path):
    lib = _toy_library(tmp_path)

    index = nl.build_node_index(lib, name="their_nodes")

    assert "# their_nodes node index" in index
    assert "## their_nodes.atomistic.engine" in index


def test_node_index_example_is_a_real_node_unless_one_is_given(tmp_path):
    lib = _toy_library(tmp_path)

    derived = nl.build_node_index(lib, exclude=("Workflows",))
    given = nl.build_node_index(lib, example_import="from my_nodes.x import Y")

    assert "    from my_nodes.atomistic.engine import Emt\n" in derived
    assert "    from my_nodes.x import Y\n" in given


def test_node_index_leaves_out_what_a_library_excludes(tmp_path):
    lib = _toy_library(tmp_path)

    assert "TheAnswer" in nl.build_node_index(lib)
    assert "TheAnswer" not in nl.build_node_index(lib, exclude=("Workflows",))


def test_node_index_sees_a_node_added_after_it_was_built(tmp_path):
    lib = _toy_library(tmp_path)
    assert "Fresh" not in nl.build_node_index(lib)

    (lib / "fresh.py").write_text(
        "from aiflow.core import as_function_node\n"
        "@as_function_node\n"
        "def Fresh(x: int = 0):\n"
        "    return x\n"
    )

    assert "Fresh(" in nl.build_node_index(lib)


# --------------------------------------------------------------------------- #
#  Finding the library                                                         #
# --------------------------------------------------------------------------- #


class _EntryPoint:
    def __init__(self, obj):
        self._obj = obj

    def load(self):
        if isinstance(self._obj, Exception):
            raise self._obj
        return self._obj


def _plugins(monkeypatch, *objects, legacy=()):
    """Pretend these objects are registered under the entry-point group
    (and *legacy* under the group's pre-aiflow name)."""
    import importlib.metadata

    def entry_points(group=None):
        if group == nl.LEGACY_ENTRY_POINT_GROUP:
            return [_EntryPoint(o) for o in legacy]
        assert group == nl.ENTRY_POINT_GROUP
        return [_EntryPoint(o) for o in objects]

    monkeypatch.setattr(importlib.metadata, "entry_points", entry_points)


def test_a_plugin_under_the_legacy_group_is_still_found(monkeypatch, tmp_path):
    lib = _toy_library(tmp_path)
    _plugins(monkeypatch, legacy=[nl.NodeLibrary(name="old_nodes", root=lib)])

    assert [lib.name for lib in nl.registered_libraries()] == ["old_nodes"]


def test_without_a_path_or_a_plugin_there_is_no_library(monkeypatch):
    _plugins(monkeypatch)

    assert nl.resolve_library() is None
    assert nl.resolve_library("/no/such/directory") is None


def test_a_directory_is_a_library_named_after_it(monkeypatch, tmp_path):
    _plugins(monkeypatch)
    lib = _toy_library(tmp_path)

    library = nl.resolve_library(lib)

    assert library == nl.NodeLibrary(name="my_nodes", root=lib.resolve())
    assert "Emt" in library.index()


def test_a_plugin_is_used_when_no_path_is_given(monkeypatch, tmp_path):
    lib = _toy_library(tmp_path)
    plugin = nl.NodeLibrary(name="my_nodes", root=lib, description="toys")
    _plugins(monkeypatch, lambda: None, RuntimeError("broken plugin"), lambda: plugin)

    # A plugin whose library is not installed, and one that fails to load, are
    # skipped rather than taking the assistant down.
    assert nl.resolve_library() is plugin


def test_a_plugin_describing_the_given_directory_wins_over_a_bare_one(
    monkeypatch, tmp_path
):
    lib = _toy_library(tmp_path)
    plugin = nl.NodeLibrary(name="my_nodes", root=lib, guide=tmp_path / "guide.md")
    _plugins(monkeypatch, plugin)

    assert nl.resolve_library(lib) is plugin
    other = tmp_path / "other_nodes"
    other.mkdir()
    assert nl.resolve_library(other).name == "other_nodes"


def test_a_library_writes_its_index_into_a_workdir(tmp_path):
    lib = _toy_library(tmp_path)
    library = nl.NodeLibrary(name="my_nodes", root=str(lib), exclude=["Workflows"])

    target = library.write_index(tmp_path / "run")

    assert target == tmp_path / "run" / nl.NODE_INDEX_NAME
    text = target.read_text()
    assert "Emt" in text and "TheAnswer" not in text
