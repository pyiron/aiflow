"""The Nodes section and the sidebar search are served by a local sim-atlas index.

Every module under ``nodes_path`` is imported and parsed by the sim-atlas
``aiflow`` parser into an in-process store.  The sidebar's function listings
come from that store instead of an ``ast`` scan of the source, and the search
box runs a keyword search against it.
"""

import json
import os
import sys
import textwrap
import uuid

import pytest

from core import Workflow

from fixtures.nodes import Add

from pyironflow import node_catalog_client
from pyironflow.sim_atlas_index import NodeIndex

OPS = '''
from core import as_function_node, as_inp_dataclass_node


@as_function_node
def Multiply(x: float = 1.0, y: float = 2.0):
    product = x * y
    return product


@as_function_node
def Negate(x: float = 1.0):
    negated = -x
    return negated


@as_inp_dataclass_node
class Settings:
    cutoff: float = 1.0


def not_a_node(x):
    return x
'''

REEXPORT = '''
from {pkg}.ops import Multiply
'''

BROKEN = '''
import a_module_that_does_not_exist
'''


@pytest.fixture
def package(tmp_path, monkeypatch):
    """A throwaway node package ``<pkg>`` below ``tmp_path``, importable."""
    name = f"atlas_nodes_{uuid.uuid4().hex[:8]}"
    root = tmp_path / name
    root.mkdir()
    (root / "__init__.py").write_text("")
    (root / "ops.py").write_text(OPS)
    (root / "reexport.py").write_text(REEXPORT.format(pkg=name))
    (root / "broken.py").write_text(BROKEN)
    (root / "_private.py").write_text(OPS)
    monkeypatch.syspath_prepend(str(tmp_path))
    yield root
    for mod in [m for m in sys.modules if m == name or m.startswith(name + ".")]:
        del sys.modules[mod]


@pytest.fixture
def index(package):
    idx = NodeIndex(package)
    idx.build()
    return idx


# --------------------------------------------------------------------------- #
#  Listing                                                                      #
# --------------------------------------------------------------------------- #


def test_nodes_of_a_module_are_listed_in_definition_order(index, package):
    functions = index.functions_for_file(package / "ops.py")

    assert [f["name"] for f in functions] == ["Multiply", "Negate", "Settings"]
    assert functions[0] == {
        "name": "Multiply",
        "type": "function",
        "decorator": "as_function_node",
        "import_path": f"{package.name}.ops.Multiply",
    }
    assert functions[2]["type"] == "class"
    assert functions[2]["decorator"] == "as_inp_dataclass_node"


def test_an_imported_node_is_listed_where_it_is_defined(index, package):
    assert index.functions_for_file(package / "reexport.py") == []


def test_an_unimportable_module_shows_its_import_error(index, package):
    (entry,) = index.functions_for_file(package / "broken.py")

    assert entry["type"] == "error"
    assert "a_module_that_does_not_exist" in entry["error"]


def test_underscore_modules_are_not_indexed(index, package):
    assert f"{package.name}._private" not in index._modules


# --------------------------------------------------------------------------- #
#  Search                                                                       #
# --------------------------------------------------------------------------- #


def test_search_finds_nodes_by_name(index, package):
    hits = [n.python_import for n in index.search("multiply")]

    # Stored once, although reexport.py also holds it.
    assert hits == [f"{package.name}.ops.Multiply"]


def test_search_skips_modules_that_failed_to_import(index):
    assert index.search("a_module_that_does_not_exist") == []


# --------------------------------------------------------------------------- #
#  Changes on disk                                                              #
# --------------------------------------------------------------------------- #


def _rewrite(path, text):
    """Write *text* and push the mtime forward, so the change is always seen."""
    before = path.stat().st_mtime
    path.write_text(text)
    os.utime(path, (before + 10, before + 10))


def test_a_changed_module_is_reimported_on_rebuild(index, package):
    _rewrite(
        package / "ops.py", OPS.replace("Negate", "Invert").replace("negated", "inverted")
    )

    index.build()

    names = [f["name"] for f in index.functions_for_file(package / "ops.py")]
    assert names == ["Multiply", "Invert", "Settings"]
    # The old record is gone from the store, not just from the listing.
    assert [n.python_import for n in index.search("negate")] == []


def test_an_unchanged_module_is_not_reparsed(index, package, monkeypatch):
    calls = []
    monkeypatch.setattr(index, "_import", lambda *a, **k: calls.append(a))

    index.build()

    assert calls == []


def test_a_deleted_module_leaves_the_index(index, package):
    (package / "ops.py").unlink()

    index.build()

    assert index.search("multiply") == []


# --------------------------------------------------------------------------- #
#  The widget                                                                   #
# --------------------------------------------------------------------------- #


@pytest.fixture
def widget(tmp_path, package, monkeypatch):
    from pyironflow.flow_widget import PyironFlowWidget
    from pyironflow.reactflow import ReactFlowWidget

    monkeypatch.delenv(node_catalog_client.ENV_VAR, raising=False)
    wf_root = tmp_path / "wf"
    wf_root.mkdir()

    wf = Workflow("chain")
    wf.a = Add(x=1, y=2)

    w = PyironFlowWidget(
        workflow_path=str(wf_root),
        nodes_path=str(package),
        wf=wf,
        flow_widget=ReactFlowWidget(),
    )
    w._refresh_tree_data()
    w._node_index()._build_thread.join()
    return w


def _tree(widget) -> list:
    return json.loads(widget.flow_widget.tree_data or "[]")


def _find(nodes, path):
    for node in nodes:
        if node.get("path") == path:
            return node
        found = _find(node.get("children", []), path)
        if found:
            return found
    return None


def _results(widget):
    return next((n for n in _tree(widget) if n.get("path") == "remote::results"), None)


def test_expanding_a_module_lists_its_nodes_from_the_index(widget, package):
    path = str(package / "ops.py")

    widget._dispatch_command("get_module_functions", path)

    functions = _find(_tree(widget), path)["functions"]
    assert [f["importPath"] for f in functions] == [
        f"{package.name}.ops.Multiply",
        f"{package.name}.ops.Negate",
        f"{package.name}.ops.Settings",
    ]


def test_load_all_fills_every_module(widget, package):
    widget._dispatch_command("loadAllNodeFunctions", "")

    tree = _tree(widget)
    assert len(_find(tree, str(package / "ops.py"))["functions"]) == 3
    assert _find(tree, str(package / "broken.py"))["functions"][0]["nodeType"] == "error"


def test_search_shows_local_results_without_a_catalog(widget, package):
    widget._dispatch_command("search_catalog", "multiply")

    section = _results(widget)
    assert section["name"] == "🔍 Sim-Atlas Results"
    assert [c["importPath"] for c in section["children"]] == [
        f"{package.name}.ops.Multiply"
    ]
    assert section["children"][0]["nodeType"] == "remote"


def test_a_search_without_matches_clears_previous_results(widget):
    widget._dispatch_command("search_catalog", "multiply")
    widget._dispatch_command("search_catalog", "nothing-matches-this")

    assert _results(widget) is None


def test_remote_results_follow_the_local_ones(widget, package, monkeypatch):
    monkeypatch.setenv(node_catalog_client.ENV_VAR, "https://catalog.example.org/api/v1")
    monkeypatch.setattr(
        node_catalog_client,
        "search",
        lambda *a, **k: [
            node_catalog_client.RemoteFunctionArtifact(
                artifact_id="r1", name="Multiply", python_import="remote_pkg.Multiply"
            ),
            # The same node as the local hit: listed once.
            node_catalog_client.RemoteFunctionArtifact(
                artifact_id="r2",
                name="Multiply",
                python_import=f"{package.name}.ops.Multiply",
            ),
        ],
    )

    widget._dispatch_command("search_catalog", "multiply")

    assert [c["importPath"] for c in _results(widget)["children"]] == [
        f"{package.name}.ops.Multiply",
        "remote_pkg.Multiply",
    ]


def test_saving_a_node_updates_the_listing(widget, package):
    path = package / "ops.py"
    code = OPS + textwrap.dedent(
        '''

        @as_function_node
        def Square(x: float = 1.0):
            squared = x * x
            return squared
        '''
    )

    widget._dispatch_command(
        "saveNodeSource", json.dumps({"code": code, "file_path": str(path)})
    )

    names = [f["name"] for f in _find(_tree(widget), str(path))["functions"]]
    assert "Square" in names
    assert [n.python_import for n in widget._node_index().search("square")] == [
        f"{package.name}.ops.Square"
    ]
