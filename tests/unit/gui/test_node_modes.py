"""The sidebar's text box has two modes, and they are meant to disagree.

``filter`` matches substrings and shows a pruned tree — the behaviour the
sidebar always had, which used to be a JS substring match over every module's
functions, eagerly preloaded into the browser.

``search`` ranks with sim-atlas's keyword search and shows a flat list.

Since sim-atlas learned to split CamelCase identifiers the two agree on the
case that originally motivated the split ("grain" finds
``BuildMgGrainBoundary`` either way).  What is left is narrower and pinned
below: ranking matches whole tokens, their prefixes and near spellings, so
only ``filter`` catches a fragment starting mid-word ("oundar"); and only
``search`` matches a multi-word query against a name that joins the words
together ("grain boundary").
"""

import json

import pytest

from aiflow.discovery import NodeDiscovery, catalog_client, get_discovery


def _tree(widget) -> list:
    return json.loads(widget.flow_widget.tree_data or "[]")


def _results(widget):
    return next((n for n in _tree(widget) if n.get("path") == "remote::results"), None)


def _names(nodes) -> list:
    """Every function name anywhere in *nodes*."""
    found = []
    for node in nodes:
        for fn in node.get("functions") or []:
            found.append(fn["name"])
        found.extend(_names(node.get("children") or []))
    return found


def _paths(nodes) -> list:
    found = []
    for node in nodes:
        found.append(node.get("path"))
        found.extend(_paths(node.get("children") or []))
    return found


def _filter(widget, query, *, case_sensitive=False):
    widget._dispatch_command(
        "search_catalog",
        json.dumps({"query": query, "mode": "filter", "caseSensitive": case_sensitive}),
    )


def _search(widget, query, limit=50):
    widget._dispatch_command(
        "search_catalog",
        json.dumps({"query": query, "mode": "search", "limit": limit}),
    )


# --------------------------------------------------------------------------- #
#  The divergence the two modes exist for                                       #
# --------------------------------------------------------------------------- #


def test_filter_finds_a_camelcase_node_by_an_inner_word(widget):
    _filter(widget, "grain")
    assert "BuildMgGrainBoundary" in _names(_tree(widget))


def test_search_also_finds_a_camelcase_node_by_an_inner_word(widget):
    """sim-atlas splits CamelCase now, so the modes agree on the common case.

    This used to be the gap the toggle existed for: ``BuildMgGrainBoundary``
    lowercased to a single token, so ranking could not reach "grain".  Since
    the tokenizer splits camel boundaries, both modes find it.
    """
    _search(widget, "grain")
    assert "BuildMgGrainBoundary" in [c["name"] for c in _results(widget)["children"]]


def test_only_filter_matches_a_fragment_that_starts_mid_word(widget):
    """What is left of the divergence, part one.

    "oundar" starts inside a token, and ranking matches whole tokens, their
    prefixes and near spellings — never their middles.
    """
    _filter(widget, "oundar")
    assert "BuildMgGrainBoundary" in _names(_tree(widget))

    _search(widget, "oundar")
    assert _results(widget)["children"] == []


def test_only_search_matches_words_the_name_joins_together(widget):
    """What is left of the divergence, part two.

    "grain boundary" is two tokens; as a literal substring it appears in
    neither name, so filter cannot see it.
    """
    _search(widget, "grain boundary")
    assert "BuildMgGrainBoundary" in [c["name"] for c in _results(widget)["children"]]

    _filter(widget, "grain boundary")
    assert _names(_tree(widget)) == []


# --------------------------------------------------------------------------- #
#  Both modes show what discovery finds                                         #
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("query", ["uple", "Double", "installed_"])
def test_filter_shows_the_installed_nodes_discovery_finds(library_widget, query):
    widget, _ = library_widget
    expected = {
        e.import_path
        for e in get_discovery().search(query, mode="contains", limit=50)
        if e.installed
    }

    _filter(widget, query)

    rows = [f for n in _walk(_tree(widget)) for f in n.get("functions") or []]
    assert expected and {f["importPath"] for f in rows} == expected


@pytest.mark.parametrize("query", ["quadruple", "triple double", "scaled"])
def test_search_lists_what_discovery_finds_in_its_order(library_widget, query):
    widget, _ = library_widget
    expected = [e.import_path for e in get_discovery().search(query, limit=50)]

    _search(widget, query)

    assert expected
    assert [c["importPath"] for c in _results(widget)["children"]] == expected


# --------------------------------------------------------------------------- #
#  filter mode                                                                  #
# --------------------------------------------------------------------------- #


def test_filter_returns_a_tree_not_a_flat_list(widget, node_package):
    _filter(widget, "multiply")
    assert str(node_package / "ops.py") in _paths(_tree(widget))
    assert _results(widget) is None


def test_filter_drops_modules_with_no_match(widget, node_package):
    _filter(widget, "multiply")
    paths = _paths(_tree(widget))
    assert str(node_package / "ops.py") in paths
    assert str(node_package / "structure.py") not in paths


def test_filter_keeps_only_the_matching_functions_of_a_module(widget):
    _filter(widget, "multiply")
    assert _names(_tree(widget)) == ["Multiply"]


def test_filter_expands_the_modules_it_kept(widget, node_package):
    """The backend does what the client-side autoExpandPaths used to."""
    _filter(widget, "multiply")
    ops = next(
        n for n in _walk(_tree(widget)) if n.get("path") == str(node_package / "ops.py")
    )
    assert ops["expanded"] is True


def _walk(nodes):
    for node in nodes:
        yield node
        yield from _walk(node.get("children") or [])


def test_filter_is_case_insensitive_by_default(widget):
    _filter(widget, "MULTIPLY")
    assert "Multiply" in _names(_tree(widget))


def test_filter_honours_case_sensitivity(widget):
    _filter(widget, "multiply", case_sensitive=True)
    assert "Multiply" not in _names(_tree(widget))
    _filter(widget, "Multiply", case_sensitive=True)
    assert "Multiply" in _names(_tree(widget))


def test_filter_matches_the_import_path_too(widget, node_package):
    """Typing a package or module name keeps that module's nodes."""
    _filter(widget, "structure")
    assert "BuildMgGrainBoundary" in _names(_tree(widget))


def test_filter_matching_nothing_empties_the_tree(widget):
    _filter(widget, "nothing-matches-this")
    assert _names(_tree(widget)) == []


# --------------------------------------------------------------------------- #
#  search mode                                                                  #
# --------------------------------------------------------------------------- #


def test_search_returns_a_flat_list_under_one_section(widget):
    _search(widget, "multiply")
    section = _results(widget)
    assert [c["importPath"].rsplit(".", 1)[-1] for c in section["children"]] == [
        "Multiply"
    ]
    assert all(c["type"] == "function" for c in section["children"])


def test_search_results_are_rendered_verbatim(widget):
    """A ranked hit need not contain the query, so it is not re-filtered."""
    _search(widget, "multiply")
    assert all(c["nodeType"] == "remote" for c in _results(widget)["children"])


def test_search_replaces_the_tree_with_the_result_list(widget, node_package):
    """The ranked list is the view, not an addendum below the library.

    Appending it under the tree only ever worked because the old client-side
    filter had pruned the tree down first.
    """
    _search(widget, "multiply")

    top = _tree(widget)
    assert [n["path"] for n in top] == ["remote::results"]
    assert str(node_package / "ops.py") not in _paths(top)


def test_search_keeps_the_library_available_to_other_panels(widget, node_package):
    """Only the sidebar view is replaced; `tree_data_full` is untouched."""
    _search(widget, "multiply")

    full = json.loads(widget.flow_widget.tree_data_full or "[]")
    assert str(node_package / "ops.py") in _paths(full)
    assert str(node_package / "structure.py") in _paths(full)


def test_search_asks_for_more_than_the_ten_sim_atlas_defaults_to(widget, monkeypatch):
    seen = {}
    original = NodeDiscovery.search

    def spy(self, query, **kwargs):
        seen["limit"] = kwargs.get("limit", 25)
        return original(self, query, **kwargs)

    monkeypatch.setattr(NodeDiscovery, "search", spy)
    _search(widget, "multiply")
    assert seen["limit"] > 10


def test_a_search_without_matches_says_so(widget):
    _search(widget, "zzzz-nothing-matches-this")
    section = _results(widget)
    assert "no matches" in section["name"]
    assert section["children"] == []


# --------------------------------------------------------------------------- #
#  Switching between them                                                       #
# --------------------------------------------------------------------------- #


def test_an_empty_query_restores_the_whole_tree(widget, node_package):
    _filter(widget, "multiply")
    assert str(node_package / "structure.py") not in _paths(_tree(widget))

    _filter(widget, "   ")

    assert str(node_package / "structure.py") in _paths(_tree(widget))
    assert _results(widget) is None


def test_switching_to_filter_clears_the_search_results(widget):
    _search(widget, "multiply")
    assert _results(widget) is not None

    _filter(widget, "multiply")

    assert _results(widget) is None


def test_switching_to_search_drops_the_pruned_tree(widget, node_package):
    _filter(widget, "multiply")
    assert str(node_package / "ops.py") in _paths(_tree(widget))

    _search(widget, "multiply")

    assert [n["path"] for n in _tree(widget)] == ["remote::results"]


def test_clearing_the_box_after_a_search_restores_the_tree(widget, node_package):
    _search(widget, "multiply")
    _search(widget, "")

    paths = _paths(_tree(widget))
    assert str(node_package / "ops.py") in paths
    assert str(node_package / "structure.py") in paths
    assert _results(widget) is None


def test_a_bare_string_payload_still_filters(widget):
    """A frontend built before the modes existed keeps working."""
    widget._dispatch_command("search_catalog", "multiply")
    assert _names(_tree(widget)) == ["Multiply"]
    assert _results(widget) is None


# --------------------------------------------------------------------------- #
#  Interaction with the rest of the sidebar                                     #
# --------------------------------------------------------------------------- #


def test_saving_a_node_while_filtered_keeps_the_filter(
    widget, node_package, ops_source
):
    """The tree is republished *through* the filter, not over it."""
    import textwrap

    _filter(widget, "multiply")

    code = ops_source + textwrap.dedent(
        """

        @as_function_node
        def MultiplyThrice(x: float = 1.0):
            product = x * x * x
            return product
        """
    )
    widget._dispatch_command(
        "saveNodeSource",
        json.dumps({"code": code, "file_path": str(node_package / "ops.py")}),
    )

    names = _names(_tree(widget))
    assert "MultiplyThrice" in names
    # Still filtered: structure.py has no "multiply" match and stays hidden.
    assert str(node_package / "structure.py") not in _paths(_tree(widget))


def test_remote_results_follow_the_local_ones(widget, node_package, serve):
    serve(
        lambda *a, **k: [
            catalog_client.RemoteFunctionArtifact(
                artifact_id="r1", name="Multiply", python_import="remote_pkg.Multiply"
            ),
            # The same node as the local hit: listed once, local copy kept.
            catalog_client.RemoteFunctionArtifact(
                artifact_id="r2",
                name="Multiply",
                python_import=f"{node_package.name}.ops.Multiply",
            ),
        ],
    )

    _search(widget, "multiply")

    assert [c["importPath"] for c in _results(widget)["children"]] == [
        f"{node_package.name}.ops.Multiply",
        "remote_pkg.Multiply",
    ]


def test_filter_asks_the_remote_catalog_for_substring_matches(widget, serve):
    """``mode="substring"`` runs the server's own ``search_substring``.

    That is the same storage call the in-process index makes, so both halves
    of a filter answer the question the user actually asked, rather than one
    matching and the other ranking.
    """
    modes = []
    serve(lambda *a, **k: modes.append(k.get("mode")) or [])

    _filter(widget, "multiply")

    assert modes == ["substring"]


def test_the_unfiltered_tree_stays_available_to_other_panels(widget, node_package):
    """The Migrate node picker browses the library in its own right.

    It reads ``tree_data_full``, so a query typed in the sidebar must not
    shorten its list — the two panels are visible at the same time.
    """
    _filter(widget, "multiply")

    assert str(node_package / "structure.py") not in _paths(_tree(widget))
    full = json.loads(widget.flow_widget.tree_data_full or "[]")
    assert str(node_package / "structure.py") in _paths(full)


def test_clearing_a_filter_gives_every_module_all_its_nodes_back(widget, node_package):
    """Filtering must not write its matches into the tree it filters.

    The pruned view used to be built by overwriting each module's
    ``functions`` with the matching ones, so clearing the box left ``ops.py``
    holding just the one node that had matched.
    """
    _filter(widget, "multiply")
    _filter(widget, "")

    ops = next(
        n for n in _walk(_tree(widget)) if n.get("path") == str(node_package / "ops.py")
    )
    names = [f["name"] for f in ops.get("functions") or []]
    # Either untouched (lazily loaded on expand) or complete — never truncated.
    assert names in ([], ["Multiply", "Negate", "Settings"])


# --------------------------------------------------------------------------- #
#  Availability badges                                                          #
# --------------------------------------------------------------------------- #
#
# A row says which catalogs hold its node: "local", "remote", "synced" (both,
# agreeing) or "differs" (both, but the copies deviate).  Agreement is decided
# on the catalogs' node ids, which are both sha256 of the node's source.


ATLAS_URL = "https://catalog.example.org/api/v1"


@pytest.fixture
def serve(widget, node_package, configure_discovery, monkeypatch):
    """``serve(answer)`` adds a sim-atlas server to the discovery settings
    whose searches *answer* (a ``catalog_client.search`` stand-in)."""

    def serve(answer):
        monkeypatch.setattr(catalog_client, "search", answer)
        configure_discovery(
            widget, custom_nodes=node_package.name, servers=(ATLAS_URL,)
        )

    return serve


@pytest.fixture
def remote(serve):
    """``remote(*artifacts)``: a server that answers with *artifacts*."""
    return lambda *artifacts: serve(lambda *a, **k: list(artifacts))


def _local_hit(node_package, name):
    """The installed node *name* of ``ops.py``, with its id and source."""
    discovery = get_discovery()
    (entry,) = [
        e for e in discovery.nodes(f"{node_package.name}.ops") if e.name == name
    ]
    return catalog_client.RemoteFunctionArtifact(
        artifact_id=entry.atlas_id,
        name=name,
        python_import=entry.import_path,
        source=discovery.source(entry),
    )


def _function(widget, name):
    """The function dict for *name* anywhere in the published tree."""
    for node in _walk(_tree(widget)):
        for fn in node.get("functions") or []:
            if fn["name"] == name:
                return fn
        if node.get("type") == "function" and node.get("name") == name:
            return node
    raise AssertionError(f"no row for {name}")


def test_filter_badges_a_node_both_catalogs_hold_as_synced(
    widget, node_package, remote
):
    """Same import path, same node id — one row, badged as shared."""
    local = _local_hit(node_package, "Multiply")
    remote(
        catalog_client.RemoteFunctionArtifact(
            artifact_id=local.artifact_id,
            name="Multiply",
            python_import=local.python_import,
            source=local.source,
        ),
    )

    _filter(widget, "Multiply")

    assert _function(widget, "Multiply")["availability"] == "synced"


def test_filter_badges_a_node_the_catalog_lacks_as_local(widget, node_package, remote):
    remote()

    _filter(widget, "Multiply")

    assert _function(widget, "Multiply")["availability"] == "local"


def test_filter_badges_a_deviating_copy_as_differs(widget, node_package, remote):
    """Same import path, different id *and* different source."""
    local = _local_hit(node_package, "Multiply")
    remote(
        catalog_client.RemoteFunctionArtifact(
            artifact_id="a-different-hash",
            name="Multiply",
            python_import=local.python_import,
            source="@as_function_node\ndef Multiply(x, y):\n    return x / y\n",
        ),
    )

    _filter(widget, "Multiply")

    row = _function(widget, "Multiply")
    assert row["availability"] == "differs"
    assert "differ" in row["availabilityDetail"]


def test_filter_does_not_add_rows_for_nodes_only_the_catalog_has(
    widget, node_package, remote
):
    """A filtered row is a file the user can open; a remote-only node is not.

    The badge tells them a node they *have* is also published; it does not
    turn the tree into a catalogue of things they do not have.
    """
    remote(
        catalog_client.RemoteFunctionArtifact(
            artifact_id="r1",
            name="MultiplyRemotely",
            python_import="remote_pkg.MultiplyRemotely",
        ),
    )

    _filter(widget, "Multiply")

    assert "MultiplyRemotely" not in _names(_tree(widget))


def test_filter_falls_back_to_the_local_catalog_when_the_remote_fails(
    widget, node_package, serve
):
    """A catalog that has gone away costs a log line, not the filter."""

    def boom(*a, **k):
        raise catalog_client.CatalogError("connection refused")

    serve(boom)

    _filter(widget, "Multiply")

    assert _function(widget, "Multiply")["availability"] == "local"
    levels = {e["level"] for e in json.loads(widget.flow_widget.log_data or "[]")}
    assert "error" in levels


def test_search_badges_its_results(widget, node_package, remote):
    """The ranked list carries the same badge the filtered tree does."""
    local = _local_hit(node_package, "Multiply")
    remote(
        catalog_client.RemoteFunctionArtifact(
            artifact_id=local.artifact_id,
            name="Multiply",
            python_import=local.python_import,
            source=local.source,
        ),
        catalog_client.RemoteFunctionArtifact(
            artifact_id="r9",
            name="Elsewhere",
            python_import="remote_pkg.Elsewhere",
        ),
    )

    _search(widget, "multiply")

    badges = {c["name"]: c.get("availability") for c in _results(widget)["children"]}
    assert badges["Multiply"] == "synced"
    assert badges["Elsewhere"] == "remote"


def test_filter_badges_a_shared_node_whose_catalog_path_differs(
    widget, node_package, remote
):
    """The catalog records the uploader's import path, not the user's.

    A node published from a differently-rooted library has the same content
    hash under a different path.  Keying the merge on the path alone split it
    into a "local" row beside a "remote" one, each claiming the other did not
    exist — and both carrying the same ``remote::<hash>`` key.
    """
    local = _local_hit(node_package, "Multiply")
    remote(
        catalog_client.RemoteFunctionArtifact(
            artifact_id=local.artifact_id,
            name="Multiply",
            python_import="pyiron_nodes.ops.Multiply",
            source=local.source,
        ),
    )

    _filter(widget, "Multiply")

    rows = [
        n
        for n in _walk(_tree(widget))
        for f in n.get("functions") or []
        if f["name"] == "Multiply"
    ]
    assert len(rows) == 1
    assert _function(widget, "Multiply")["availability"] == "synced"


def test_search_lists_a_shared_node_once_whatever_its_catalog_path(
    widget, node_package, remote
):
    """Two rows would also share a ``path``, which is the sidebar's React key."""
    local = _local_hit(node_package, "Multiply")
    remote(
        catalog_client.RemoteFunctionArtifact(
            artifact_id=local.artifact_id,
            name="Multiply",
            python_import="pyiron_nodes.ops.Multiply",
            source=local.source,
        ),
    )

    _search(widget, "multiply")

    children = _results(widget)["children"]
    assert [c["name"] for c in children] == ["Multiply"]
    assert children[0]["availability"] == "synced"
    assert len({c["path"] for c in children}) == len(children)
