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


def test_a_plugin_under_the_legacy_group_is_still_found(
    register_node_libraries, tmp_path
):
    lib = _toy_library(tmp_path)
    register_node_libraries(legacy=[nl.NodeLibrary(name="old_nodes", root=lib)])

    assert [lib.name for lib in nl.registered_libraries()] == ["old_nodes"]


def test_without_a_path_or_a_plugin_there_is_no_library(register_node_libraries):
    register_node_libraries()

    assert nl.resolve_library() is None
    assert nl.resolve_library("/no/such/directory") is None


def test_a_directory_is_a_library_named_after_it(register_node_libraries, tmp_path):
    register_node_libraries()
    lib = _toy_library(tmp_path)

    library = nl.resolve_library(lib)

    assert library == nl.NodeLibrary(name="my_nodes", root=lib.resolve())
    assert "Emt" in library.index()


def test_a_plugin_is_used_when_no_path_is_given(register_node_libraries, tmp_path):
    lib = _toy_library(tmp_path)
    plugin = nl.NodeLibrary(name="my_nodes", root=lib, description="toys")
    register_node_libraries(lambda: None, RuntimeError("broken plugin"), lambda: plugin)

    # A plugin whose library is not installed, and one that fails to load, are
    # skipped rather than taking the assistant down.
    assert nl.resolve_library() is plugin


def test_a_plugin_describing_the_given_directory_wins_over_a_bare_one(
    register_node_libraries, tmp_path
):
    lib = _toy_library(tmp_path)
    plugin = nl.NodeLibrary(name="my_nodes", root=lib, guide=tmp_path / "guide.md")
    register_node_libraries(plugin)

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
