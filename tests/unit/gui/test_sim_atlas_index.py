"""The Nodes section and the sidebar search are served by a local sim-atlas index.

Every module under ``nodes_path`` is imported and parsed by the sim-atlas
``aiflow`` parser into an in-process store.  The sidebar's function listings
come from that store instead of an ``ast`` scan of the source, and the search
box runs a keyword search against it.
"""

import json
import os
import textwrap

import pytest

from aiflow.gui.sim_atlas_index import NodeIndex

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
    hits = [n.python_import for n in index.search_nodes("multiply")]

    # Stored once, although reexport.py also holds it.
    assert hits == [f"{package.name}.ops.Multiply"]


def test_search_skips_modules_that_failed_to_import(index):
    assert index.search_nodes("a_module_that_does_not_exist") == []


# --------------------------------------------------------------------------- #
#  Changes on disk                                                              #
# --------------------------------------------------------------------------- #


def _rewrite(path, text):
    """Write *text* and push the mtime forward, so the change is always seen."""
    before = path.stat().st_mtime
    path.write_text(text)
    os.utime(path, (before + 10, before + 10))


def test_a_changed_module_is_reimported_on_rebuild(index, package, ops_source):
    _rewrite(
        package / "ops.py",
        ops_source.replace("Negate", "Invert").replace("negated", "inverted"),
    )

    index.build()

    names = [f["name"] for f in index.functions_for_file(package / "ops.py")]
    assert names == ["Multiply", "Invert", "Settings"]
    # The old record is gone from the store, not just from the listing.
    assert [n.python_import for n in index.search_nodes("negate")] == []


def test_an_unchanged_module_is_not_reparsed(index, package, monkeypatch):
    calls = []
    monkeypatch.setattr(index, "_import", lambda *a, **k: calls.append(a))

    index.build()

    assert calls == []


def test_a_deleted_module_leaves_the_index(index, package):
    (package / "ops.py").unlink()

    index.build()

    assert index.search_nodes("multiply") == []


# --------------------------------------------------------------------------- #
#  The widget                                                                   #
# --------------------------------------------------------------------------- #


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


def test_saving_a_node_updates_the_listing(widget, package, ops_source):
    path = package / "ops.py"
    code = ops_source + textwrap.dedent(
        """

        @as_function_node
        def Square(x: float = 1.0):
            squared = x * x
            return squared
        """
    )

    widget._dispatch_command(
        "saveNodeSource", json.dumps({"code": code, "file_path": str(path)})
    )

    names = [f["name"] for f in _find(_tree(widget), str(path))["functions"]]
    assert "Square" in names
    assert [n.python_import for n in widget._node_index().search_nodes("square")] == [
        f"{package.name}.ops.Square"
    ]


# --------------------------------------------------------------------------- #
#  Resolving a hit back to its file                                             #
# --------------------------------------------------------------------------- #


def test_a_hit_resolves_to_the_file_that_defines_it(index, package):
    """Atlas records know only an import path; the tree needs a path on disk."""
    (hit,) = [h for h in index.filter_nodes("Multiply") if h.name == "Multiply"]
    assert index.file_for_node_id(hit.artifact_id) == (package / "ops.py")


def test_an_unknown_id_resolves_to_nothing(index):
    assert index.file_for_node_id("not-a-node-id") is None


def test_both_modes_forget_a_node_deleted_from_its_module(index, package, ops_source):
    """The whole word changes, body included: the ranking is typo-tolerant,
    so leaving ``negated`` behind would still score the renamed node."""
    _rewrite(
        package / "ops.py",
        ops_source.replace("Negate", "Invert").replace("negated", "inverted"),
    )
    index.build()

    assert index.search_nodes("negate") == []
    assert [h.name for h in index.filter_nodes("Negate")] == []
    assert [h.name for h in index.filter_nodes("Invert")] == ["Invert"]


# --------------------------------------------------------------------------- #
#  Thread safety                                                                #
# --------------------------------------------------------------------------- #


@pytest.mark.slow
def test_querying_while_a_build_runs_does_not_blow_up(package):
    """``FileSystemStorage`` keeps its nodes in a plain dict and does no
    locking, so a query iterating it while the build thread writes would raise
    "dictionary changed size during iteration".  Every storage call therefore
    runs under the index lock; this is what notices if one escapes.
    """
    import threading

    idx = NodeIndex(package)
    errors = []
    stop = threading.Event()

    def _query():
        while not stop.is_set():
            try:
                idx.filter_nodes("a")
                idx.search_nodes("a")
            except Exception as exc:  # noqa: BLE001 - the point of the test
                errors.append(exc)
                return

    readers = [threading.Thread(target=_query) for _ in range(4)]
    for reader in readers:
        reader.start()
    try:
        for _ in range(5):
            idx.build()
    finally:
        stop.set()
        for reader in readers:
            reader.join()

    assert errors == []


@pytest.mark.parametrize("force", [False, True], ids=["touched", "forced"])
def test_reindexing_an_unchanged_module_keeps_its_nodes_findable(index, package, force):
    """Re-saving a module or pressing Refresh re-parses it into the same ids."""
    ops = package / "ops.py"
    if not force:
        _rewrite(ops, ops.read_text())
    index.functions_for_file(ops, force=force)

    (hit,) = index.search_nodes("multiply")
    assert hit.python_import == f"{package.name}.ops.Multiply"
    assert [h.name for h in index.filter_nodes("negate")] == ["Negate"]
    assert index.file_for_node_id(hit.artifact_id) == ops


def test_a_build_keeps_a_module_indexed_after_it_listed_the_files(
    index, package, monkeypatch
):
    """A build forgets modules gone from disk, not ones it did not walk."""
    fresh = package / "fresh.py"
    listed = index.module_files

    def _listing_then_the_user_adds_a_module():
        files = listed()
        if not fresh.exists():
            fresh.write_text(
                "from aiflow.core import as_function_node\n\n\n"
                "@as_function_node\n"
                "def Halve(x: float = 1.0):\n"
                "    half = x / 2\n"
                "    return half\n"
            )
            index.functions_for_file(fresh)
        return files

    monkeypatch.setattr(index, "module_files", _listing_then_the_user_adds_a_module)
    index.build()

    assert [h.python_import for h in index.search_nodes("halve")] == [
        f"{package.name}.fresh.Halve"
    ]


def test_the_index_answers_while_a_module_is_being_imported(index, package, tmp_path):
    """Importing a node module can take seconds; the widget asks the index
    for listings, searches and new builds from the kernel thread meanwhile.
    None of those needs the module being imported, so none may wait for it.
    """
    import threading
    import time

    started, gate = tmp_path / "started", tmp_path / "gate"
    (package / "stalls.py").write_text(
        textwrap.dedent(
            f"""
            import pathlib, time
            pathlib.Path({str(started)!r}).touch()
            deadline = time.monotonic() + 30
            while not pathlib.Path({str(gate)!r}).exists():
                if time.monotonic() > deadline:
                    break
                time.sleep(0.01)
            """
        )
    )
    build = index.build_in_background()
    answered = threading.Event()

    def _ask():
        index.build_in_background()
        index.search_nodes("multiply")
        index.filter_nodes("mul")
        index.file_for_node_id("unknown")
        index.functions_for_file(package / "ops.py")
        answered.set()

    try:
        deadline = time.monotonic() + 30
        while not started.exists():
            assert time.monotonic() < deadline, "the build never imported stalls.py"
            time.sleep(0.01)
        threading.Thread(target=_ask, daemon=True).start()
        assert answered.wait(10), "a query waited for an unrelated module import"
        assert build.is_alive()
    finally:
        gate.touch()
        build.join()


def test_a_blank_filter_query_matches_nothing(index):
    """Not everything.

    ``FileSystemStorage.search_substring`` reads a blank query as "no
    constraint" and returns the whole catalog.  A filter with nothing typed
    is not a filter, so the index answers that case itself.
    """
    assert index.filter_nodes("") == []
    assert index.filter_nodes("   ") == []


def test_filter_is_case_sensitive_when_asked(index):
    assert [h.name for h in index.filter_nodes("multiply", case_sensitive=True)] == []
    assert [h.name for h in index.filter_nodes("Multiply", case_sensitive=True)] == [
        "Multiply"
    ]
