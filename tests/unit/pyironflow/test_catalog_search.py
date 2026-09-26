"""The sidebar's remote catalog search is gated on the configured URL.

It used to be gated on ``PyironFlow(node_store_path=...)`` — an undocumented
constructor keyword that defaulted to ``None``, was never persisted in
settings, and was read for nothing else.  So ``Settings → Node catalog`` could
be filled in, ``SIM_ATLAS_API_URL`` exported, and the search would still return
before it ever reached the client.  The gate is now ``get_base_url()``, which is
the same resolution ``search()`` itself performs: the sidebar can no longer be
live while the client would return nothing, nor dead while it would return
something.
"""

import json

import pytest

from core import Workflow

from fixtures.nodes import Add

from pyironflow import node_catalog_client
from pyironflow.node_catalog_client import CatalogError, RemoteFunctionArtifact


@pytest.fixture
def widget(tmp_path, monkeypatch):
    """A widget built without ``node_store_path`` — as the notebooks build it."""
    from pyironflow.flow_widget import PyironFlowWidget
    from pyironflow.reactflow import ReactFlowWidget

    nodes = tmp_path / "nodes"
    nodes.mkdir()

    # No catalog unless a test says otherwise, whatever the developer running
    # the suite happens to have exported.
    monkeypatch.delenv(node_catalog_client.ENV_VAR, raising=False)

    wf = Workflow("chain")
    wf.a = Add(x=1, y=2)

    return PyironFlowWidget(
        workflow_path=str(tmp_path),
        nodes_path=str(nodes),
        wf=wf,
        flow_widget=ReactFlowWidget(),
    )


URL = "https://catalog.example.org/api/v1"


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
    return next(
        (n for n in _tree(widget) if n.get("path") == "remote::results"), None
    )


# --------------------------------------------------------------------------- #
#  The gate                                                                     #
# --------------------------------------------------------------------------- #


def test_no_catalog_configured_is_a_silent_no_op(widget, monkeypatch):
    before = widget.flow_widget.tree_data
    called = []
    monkeypatch.setattr(
        node_catalog_client, "search", lambda *a, **k: called.append(a)
    )

    widget._dispatch_command("search_catalog", "relax")

    # No catalog is the default state, not an error: no warning section, no
    # log noise, and above all no HTTP request.
    assert called == []
    assert widget.flow_widget.tree_data == before
    assert _remote_section(widget) is None


def test_results_are_injected_without_node_store_path(widget, monkeypatch):
    """The regression: the URL alone must be enough to switch search on."""
    assert widget.node_store_path is None

    monkeypatch.setenv(node_catalog_client.ENV_VAR, URL)
    monkeypatch.setattr(
        node_catalog_client, "search", lambda *a, **k: [_artifact()]
    )

    widget._dispatch_command("search_catalog", "relax")

    section = _remote_section(widget)
    assert section is not None
    assert [c["importPath"] for c in section["children"]] == [
        "remote_pkg.relax_structure"
    ]


def test_the_query_reaches_the_client(widget, monkeypatch):
    monkeypatch.setenv(node_catalog_client.ENV_VAR, URL)
    seen = []
    monkeypatch.setattr(
        node_catalog_client,
        "search",
        lambda q, *a, **k: (seen.append(q), [_artifact()])[1],
    )

    widget._dispatch_command("search_catalog", "relax")

    assert seen == ["relax"]


# --------------------------------------------------------------------------- #
#  Placement in the tree                                                        #
# --------------------------------------------------------------------------- #


def test_results_land_at_the_bottom_of_the_tree(widget, monkeypatch):
    """Below the user's own sections, not above them.

    A search only runs with a query typed, and the sidebar has by then filtered
    the local tree down to the matching entries, so the trailing section is in
    view anyway.  Injecting at the top pushed "Workflows" and "Nodes" down the
    sidebar on every keystroke instead.
    """
    monkeypatch.setenv(node_catalog_client.ENV_VAR, URL)
    monkeypatch.setattr(
        node_catalog_client, "search", lambda *a, **k: [_artifact()]
    )

    widget._dispatch_command("search_catalog", "relax")

    assert _tree(widget)[-1]["path"] == "remote::results"


def test_the_local_tree_survives_a_search(widget, monkeypatch):
    monkeypatch.setenv(node_catalog_client.ENV_VAR, URL)
    monkeypatch.setattr(
        node_catalog_client, "search", lambda *a, **k: [_artifact()]
    )
    local_before = [n["name"] for n in _tree(widget)]

    widget._dispatch_command("search_catalog", "relax")

    local_after = [n["name"] for n in _tree(widget) if n["path"] != "remote::results"]
    assert local_after == local_before


def test_a_second_search_replaces_the_first(widget, monkeypatch):
    monkeypatch.setenv(node_catalog_client.ENV_VAR, URL)
    monkeypatch.setattr(
        node_catalog_client, "search", lambda *a, **k: [_artifact("first", "1")]
    )
    widget._dispatch_command("search_catalog", "first")

    monkeypatch.setattr(
        node_catalog_client, "search", lambda *a, **k: [_artifact("second", "2")]
    )
    widget._dispatch_command("search_catalog", "second")

    sections = [n for n in _tree(widget) if n.get("path") == "remote::results"]
    assert len(sections) == 1
    assert [c["name"] for c in sections[0]["children"]] == ["second"]


# --------------------------------------------------------------------------- #
#  Failure modes                                                                #
# --------------------------------------------------------------------------- #


def test_a_catalog_error_becomes_a_warning_section(widget, monkeypatch):
    monkeypatch.setenv(node_catalog_client.ENV_VAR, URL)

    def _boom(*a, **k):
        raise CatalogError("Network error reaching the catalog")

    monkeypatch.setattr(node_catalog_client, "search", _boom)

    widget._dispatch_command("search_catalog", "relax")

    section = _remote_section(widget)
    assert section is not None
    assert "search failed" in section["name"]
    # Configured but unreachable is worth saying out loud, unlike "not
    # configured", which is the normal state.
    levels = {e["level"] for e in json.loads(widget.flow_widget.log_data or "[]")}
    assert "error" in levels


def test_an_empty_result_says_so_rather_than_looking_broken(widget, monkeypatch):
    monkeypatch.setenv(node_catalog_client.ENV_VAR, URL)
    monkeypatch.setattr(node_catalog_client, "search", lambda *a, **k: [])

    widget._dispatch_command("search_catalog", "nothing-matches-this")

    section = _remote_section(widget)
    assert section is not None
    assert "no matches" in section["name"]
    assert section["children"] == []


def test_artifacts_without_an_import_path_are_skipped(widget, monkeypatch):
    """Nothing can be dragged onto the canvas from one, so it would be a dead
    row in the tree."""
    monkeypatch.setenv(node_catalog_client.ENV_VAR, URL)
    usable = _artifact("usable", "1")
    broken = RemoteFunctionArtifact(
        artifact_id="id-2", name="broken", python_import=""
    )
    monkeypatch.setattr(
        node_catalog_client, "search", lambda *a, **k: [broken, usable]
    )

    widget._dispatch_command("search_catalog", "relax")

    assert [c["name"] for c in _remote_section(widget)["children"]] == ["usable"]
