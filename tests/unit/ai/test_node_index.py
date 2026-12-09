"""``NODE_INDEX.md``: every installed node discovery yields, as one page.

The renderer's contract: every library, every module under its import name,
every node with its ports and first doc line; broken modules said to be broken;
the folder shown for a library replaceable (the benchmark shows a mirror).
Libraries are throwaway packages below ``tmp_path``, put on ``sys.path`` by
the test.
"""

import importlib
import json
import sys
import urllib.request
import uuid

import pytest

from aiflow.ai.node_index import NODE_INDEX_NAME, render_node_index, write_node_index
from aiflow.discovery import DiscoveryConfig, NodeDiscovery

ENGINE = '''\
from aiflow.core import Workflow, as_function_node, as_inp_dataclass_node, group_node


@as_function_node("engine")
def Emt(fix: bool = True, cutoff: float | None = None):
    """The ASE EMT potential.

    The rest of the docstring is not indexed.
    """
    return 1


@as_function_node
def Pair(a: int = 1, b: int = 2):
    total = a + b
    return a, total


@group_node("out")
def Combo(x: int = 0):
    wf = Workflow("inner")
    wf.pair = Pair(a=x)
    return wf.pair.outputs.total


@as_inp_dataclass_node
class Settings:
    steps: int = 10


def not_a_node(x):
    return x
'''

OPS = '''\
from aiflow.core import as_function_node


@as_function_node
def Scale(x: float = 1.0):
    """Double x."""
    scaled = 2 * x
    return scaled
'''


@pytest.fixture
def package(tmp_path, monkeypatch):
    """``package(files)`` makes a package of *files* (relative path → text)
    below ``tmp_path``, on ``sys.path``; returns its name and folder."""
    site = tmp_path / "site"
    site.mkdir()
    monkeypatch.syspath_prepend(str(site))
    names = []

    def make(files):
        name = f"lib_{uuid.uuid4().hex[:8]}"
        names.append(name)
        root = site / name
        root.mkdir()
        (root / "__init__.py").write_text("")
        for rel, text in files.items():
            (root / rel).parent.mkdir(parents=True, exist_ok=True)
            (root / rel).write_text(text)
        importlib.invalidate_caches()
        return name, root

    yield make
    for module in [m for m in sys.modules if m.split(".")[0] in names]:
        del sys.modules[module]


def _discovery(*libraries, servers=()):
    return NodeDiscovery(DiscoveryConfig(libraries=libraries, servers=servers))


def test_the_index_lists_every_installed_node_of_every_library_under_its_module(
    package, register_node_libraries
):
    first, first_root = package({"atomistic/engine.py": ENGINE})
    second, second_root = package({"ops.py": OPS})
    register_node_libraries(first)  # a plugin, and a configured library

    index = render_node_index(_discovery(second))

    engine = f"## {first}.atomistic.engine\n"
    assert (
        engine
        + (
            "- `Emt(fix: bool, cutoff: float | None)` -> engine — The ASE EMT potential.\n"
            "- `Pair(a: int, b: int)` -> a, total\n"
            "- `Combo(x: int)` -> out [group]\n"
            "- `Settings(steps: int)` -> output [dataclass]\n"
        )
        in index
    )
    assert f"## {second}.ops\n- `Scale(x: float)` -> scaled — Double x.\n" in index
    assert "not_a_node" not in index, "only decorated nodes are nodes"
    assert "5 nodes across 2 modules" in index
    assert f"    from {first}.atomistic.engine import Emt\n" in index
    for name, root in ((first, first_root), (second, second_root)):
        assert f"module `{name}.a.b` is the file `{root}/a/b.py`" in index


def test_a_module_that_cannot_be_imported_is_listed_as_broken(package):
    broken = "import a_package_that_is_not_installed\n" + OPS
    name, _ = package({"broken.py": broken, "ops.py": OPS})

    index = render_node_index(_discovery(name))

    (line,) = [line for line in index.splitlines() if line.startswith("- `broken`")]
    assert "[broken]" in line and "a_package_that_is_not_installed" in line
    assert "Scale(" not in index.split(f"## {name}.broken")[1].split("##")[0]
    assert "1 nodes across 2 modules" in index, "a broken module holds no node"


def test_a_library_is_shown_at_the_folder_root_for_gives(package, tmp_path):
    name, root = package({"ops.py": OPS})
    mirror = tmp_path / "mirror" / name

    index = render_node_index(_discovery(name), root_for=lambda library: mirror)

    assert f"is the file `{mirror}/a/b.py`" in index
    assert str(root) not in index
    assert f"## {name}.ops\n- `Scale(x: float)`" in index


def test_without_a_library_the_index_says_there_is_none():
    index = render_node_index(_discovery())

    assert "No node library is installed or configured." in index
    assert "##" not in index


@pytest.mark.parametrize("servers", [(), ("https://atlas.example/api/v1",)])
def test_the_index_lists_installed_nodes_only_and_says_search_finds_the_others(
    package, servers, monkeypatch
):
    """A server's nodes stay out of the index, which says search finds them."""
    hit = {
        "id": "id-far",
        "name": "Scale",
        "python_import": "far_nodes.ops.Scale",
        "artifact_type": "function",
        "keywords": ["aiflow", "function_node"],
        "source_code": "def Scale(): ...",
    }

    class Response:
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def read(self):
            body = {"results": {"data": [{"score": 1.0, "node": hit}]}}
            return json.dumps(body).encode()

    monkeypatch.setattr(urllib.request, "urlopen", lambda *a, **k: Response())
    name, _ = package({"ops.py": OPS})

    index = render_node_index(_discovery(name, servers=servers))

    assert "complete for installed nodes" in index
    assert ("not installed here" in index) == bool(servers)
    assert "far_nodes" not in index


def test_the_index_is_written_into_the_agents_workdir_not_the_library(
    package, tmp_path
):
    name, root = package({"ops.py": OPS})
    workdir = tmp_path / "run"

    target = write_node_index(_discovery(name), workdir)

    assert target == workdir / NODE_INDEX_NAME
    assert "Scale(" in target.read_text()
    assert not (root / NODE_INDEX_NAME).exists(), "never write into the library"
