"""The sidebar's remote catalog search asks the servers discovery is set up with.

The sidebar searches through ``NodeDiscovery.search``, so the servers it asks
are the ``servers`` of the ``discovery`` settings: none unless configured, and
then no request is made at all.
"""

import json

import pytest

from aiflow.core import Workflow
from aiflow.discovery import DiscoveryConfig, catalog_client
from aiflow.discovery.catalog_client import CatalogError, RemoteFunctionArtifact
from fixtures.nodes import Add


@pytest.fixture
def widget(tmp_path, monkeypatch):
    """A widget built without ``node_store_path`` — as the notebooks build it,
    with no node library and no server."""
    from aiflow.gui.flow_widget import PyironFlowWidget
    from aiflow.gui.reactflow import ReactFlowWidget

    nodes = tmp_path / "nodes"
    nodes.mkdir()

    # No catalog unless a test says otherwise, whatever the developer running
    # the suite happens to have exported.
    monkeypatch.delenv(catalog_client.ENV_VAR, raising=False)

    wf = Workflow("chain")
    wf.a = Add(x=1, y=2)

    return PyironFlowWidget(
        workflow_path=str(tmp_path),
        nodes_path=str(nodes),
        wf=wf,
        flow_widget=ReactFlowWidget(),
    )


URL = "https://catalog.example.org/api/v1"


@pytest.fixture
def catalog(widget, monkeypatch):
    """``catalog(answer)`` adds the server *URL* to the discovery settings and
    has its searches *answer* (a ``catalog_client.search`` stand-in)."""

    def serve(answer):
        monkeypatch.setattr(catalog_client, "search", answer)
        DiscoveryConfig(servers=(URL,)).save()

    return serve


def _artifact(name="relax_structure", suffix="a"):
    return RemoteFunctionArtifact(
        artifact_id=f"id-{suffix}",
        name=name,
        python_import=f"remote_pkg.{name}",
        description="",
    )


def _tree(widget) -> list:
    return json.loads(widget.flow_widget.tree_data or "[]")


def _remote_section(widget):
    return next((n for n in _tree(widget) if n.get("path") == "remote::results"), None)


def _search(widget, query: str) -> None:
    """Run *query* in search mode, with the libraries already indexed.

    The command defers while an index build is still running, so a test that
    did not wait would assert against nothing.
    """
    widget._index_nodes()
    widget._index_state["done"].wait(timeout=60)
    widget._dispatch_command(
        "search_catalog", json.dumps({"query": query, "mode": "search"})
    )


# --------------------------------------------------------------------------- #
#  The gate                                                                     #
# --------------------------------------------------------------------------- #


def test_no_catalog_configured_makes_no_request(widget, monkeypatch):
    called = []
    monkeypatch.setattr(catalog_client, "search", lambda *a, **k: called.append(a))

    _search(widget, "relax")

    # No catalog is the default state, not an error: the local index answers
    # alone and the client is never reached.
    assert called == []
    section = _remote_section(widget)
    # The user asked for a search, so an empty answer is stated rather than
    # left looking like nothing happened — but it is not dressed as a failure.
    assert "no matches" in section["name"]
    assert "⚠" not in section["name"]
    levels = {e["level"] for e in json.loads(widget.flow_widget.log_data or "[]")}
    assert "error" not in levels


def test_results_are_injected_without_node_store_path(widget, catalog):
    """The configured server alone is enough to switch search on."""
    assert widget.node_store_path is None

    catalog(lambda *a, **k: [_artifact()])

    _search(widget, "relax")

    section = _remote_section(widget)
    assert section is not None
    assert [c["importPath"] for c in section["children"]] == [
        "remote_pkg.relax_structure"
    ]


def test_the_query_reaches_the_client(widget, catalog):
    seen = []
    catalog(lambda q, *a, **k: (seen.append(q), [_artifact()])[1])

    _search(widget, "relax")

    assert seen == ["relax"]


# --------------------------------------------------------------------------- #
#  Placement in the tree                                                        #
# --------------------------------------------------------------------------- #


def test_results_land_at_the_bottom_of_the_tree(widget, catalog):
    """Below the user's own sections, not above them.

    A search only runs with a query typed, and the sidebar has by then filtered
    the local tree down to the matching entries, so the trailing section is in
    view anyway.  Injecting at the top pushed "Workflows" and "Nodes" down the
    sidebar on every keystroke instead.
    """
    catalog(lambda *a, **k: [_artifact()])

    _search(widget, "relax")

    assert _tree(widget)[-1]["path"] == "remote::results"


def test_the_local_tree_survives_a_search(widget, catalog):
    catalog(lambda *a, **k: [_artifact()])
    local_before = [n["name"] for n in _tree(widget)]

    _search(widget, "relax")

    local_after = [n["name"] for n in _tree(widget) if n["path"] != "remote::results"]
    assert local_after == local_before


def test_a_second_search_replaces_the_first(widget, catalog, monkeypatch):
    catalog(lambda *a, **k: [_artifact("first", "1")])
    _search(widget, "first")

    monkeypatch.setattr(
        catalog_client, "search", lambda *a, **k: [_artifact("second", "2")]
    )
    _search(widget, "second")

    sections = [n for n in _tree(widget) if n.get("path") == "remote::results"]
    assert len(sections) == 1
    assert [c["name"] for c in sections[0]["children"]] == ["second"]


# --------------------------------------------------------------------------- #
#  Failure modes                                                                #
# --------------------------------------------------------------------------- #


def test_a_catalog_error_becomes_a_warning_section(widget, catalog):
    def _boom(*a, **k):
        raise CatalogError("Network error reaching the catalog")

    catalog(_boom)

    _search(widget, "relax")

    section = _remote_section(widget)
    assert section is not None
    assert "search failed" in section["name"]
    # Configured but unreachable is worth saying out loud, unlike "not
    # configured", which is the normal state.
    levels = {e["level"] for e in json.loads(widget.flow_widget.log_data or "[]")}
    assert "error" in levels


def test_a_library_that_cannot_be_found_is_no_failed_search(widget):
    """It is worth a warning, but the search itself went fine."""
    DiscoveryConfig(libraries=("a_library_that_is_not_installed",)).save()

    _search(widget, "relax")

    section = _remote_section(widget)
    assert "search failed" not in section["name"]
    entries = json.loads(widget.flow_widget.log_data or "[]")
    assert "error" not in {e["level"] for e in entries}
    assert any(
        e["level"] == "warning" and "a_library_that_is_not_installed" in e["message"]
        for e in entries
    )


def test_an_empty_result_says_so_rather_than_looking_broken(widget, catalog):
    catalog(lambda *a, **k: [])

    _search(widget, "nothing-matches-this")

    section = _remote_section(widget)
    assert section is not None
    assert "no matches" in section["name"]
    assert section["children"] == []


def test_artifacts_without_an_import_path_are_skipped(widget, catalog):
    """Nothing can be dragged onto the canvas from one, so it would be a dead
    row in the tree."""
    usable = _artifact("usable", "1")
    broken = RemoteFunctionArtifact(artifact_id="id-2", name="broken", python_import="")
    catalog(lambda *a, **k: [broken, usable])

    _search(widget, "relax")

    assert [c["name"] for c in _remote_section(widget)["children"]] == ["usable"]
