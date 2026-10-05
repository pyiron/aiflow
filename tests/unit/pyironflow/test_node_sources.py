"""The sidebar's catalog sources: kind detection, merging, and tree shaping.

``node_sources`` must stay importable where sim-atlas is not installed — the
HTTP catalog is stdlib-only and the local index lives in
``pyironflow.sim_atlas_index`` for exactly that reason.  The first test pins
that boundary; the rest cover the pure logic the sidebar depends on.
"""

import sys
import time

import pytest

from pyironflow import node_catalog_client, node_sources
from pyironflow.node_catalog_client import CatalogError, RemoteFunctionArtifact
from pyironflow.node_sources import (
    CatalogHit,
    HttpAtlasSource,
    NodeSource,
    hit_kind,
    hits_to_tree,
    merge_hits,
    node_kind,
    search_all,
)


def _hit(import_path, **kw):
    return CatalogHit(
        name=kw.pop("name", import_path.rsplit(".", 1)[-1]),
        python_import=import_path,
        **kw,
    )


# ---------------------------------------------------------------------------
# Module boundary
# ---------------------------------------------------------------------------


def test_node_sources_does_not_import_sim_atlas():
    """The HTTP catalog must work where sim-atlas is absent."""
    source = node_sources.__file__
    with open(source) as fh:
        text = fh.read()
    assert "sim_atlas" not in text.replace("sim_atlas_index", "")


# ---------------------------------------------------------------------------
# node_kind / hit_kind
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "keyword, expected",
    [
        ("function_node", ("function", "as_function_node")),
        ("group_node", ("function", "group_node")),
        ("inp_dataclass_node", ("class", "as_inp_dataclass_node")),
        ("out_dataclass_node", ("class", "as_out_dataclass_node")),
    ],
)
def test_node_kind_reads_the_aiflow_keyword(keyword, expected):
    assert node_kind(["aiflow", keyword]) == expected


def test_node_kind_falls_back_to_function_node():
    """A node whose kind keyword is missing still renders as something."""
    assert node_kind(["aiflow"]) == ("function", "as_function_node")
    assert node_kind([]) == ("function", "as_function_node")


def test_hit_kind_reads_the_source_when_there_are_no_keywords():
    hit = _hit("pkg.mod.Conf", source="@as_inp_dataclass_node\nclass Conf:\n    x: int")
    assert hit_kind(hit) == ("function", "as_inp_dataclass_node")


def test_hit_kind_prefers_keywords_over_source():
    hit = _hit(
        "pkg.mod.Conf",
        keywords=["aiflow", "out_dataclass_node"],
        source="@as_function_node\ndef Conf():\n    pass",
    )
    assert hit_kind(hit) == ("class", "as_out_dataclass_node")


# ---------------------------------------------------------------------------
# merge_hits
# ---------------------------------------------------------------------------


def test_merge_hits_keeps_the_first_sources_copy():
    local = _hit("pkg.mod.Add", description="local")
    remote = _hit("pkg.mod.Add", description="remote")
    merged = merge_hits([("local", [local]), ("remote", [remote])])
    assert len(merged) == 1
    assert merged[0].description == "local"
    assert merged[0].origins == ["local", "remote"]


def test_merge_hits_ranks_a_node_both_sources_found_above_a_single_hit():
    both = _hit("pkg.mod.Both")
    only = _hit("pkg.mod.Only")
    merged = merge_hits([("a", [only, both]), ("b", [both])])
    assert [h.python_import for h in merged] == ["pkg.mod.Both", "pkg.mod.Only"]


def test_merge_hits_does_not_mutate_the_inputs():
    local = _hit("pkg.mod.Add")
    merge_hits([("local", [local])])
    assert local.origins == []


# ---------------------------------------------------------------------------
# search_all
# ---------------------------------------------------------------------------


class _Fake(NodeSource):
    def __init__(self, label, hits=(), exc=None, delay=0.0, status=None):
        self.label = label
        self._hits = list(hits)
        self._exc = exc
        self._delay = delay
        self._status = status

    @property
    def status(self):
        return self._status

    def search(self, query, limit):
        if self._delay:
            time.sleep(self._delay)
        if self._exc:
            raise self._exc
        return self._hits


def test_search_all_merges_every_ready_source():
    a = _Fake("a", [_hit("pkg.A")])
    b = _Fake("b", [_hit("pkg.B")])
    outcome = search_all([a, b], "q")
    assert {h.python_import for h in outcome.hits} == {"pkg.A", "pkg.B"}
    assert outcome.errors == []


def test_search_all_records_a_failing_source_without_losing_the_others():
    good = _Fake("good", [_hit("pkg.A")])
    bad = _Fake("bad", exc=CatalogError("boom"))
    outcome = search_all([good, bad], "q")
    assert [h.python_import for h in outcome.hits] == ["pkg.A"]
    assert outcome.errors == [("bad", "boom")]


def test_search_all_times_out_a_hung_source_and_keeps_the_rest():
    good = _Fake("good", [_hit("pkg.A")])
    slow = _Fake("slow", [_hit("pkg.B")], delay=5.0)
    outcome = search_all([good, slow], "q", timeout=0.2)
    assert [h.python_import for h in outcome.hits] == ["pkg.A"]
    assert outcome.errors and outcome.errors[0][0] == "slow"
    assert "timed out" in outcome.errors[0][1]


def test_search_all_reports_a_pending_source():
    outcome = search_all([_Fake("local", status="indexing…")], "q")
    assert outcome.pending == [("local", "indexing…")]


def test_search_all_honours_the_limit():
    many = _Fake("a", [_hit(f"pkg.F{i}") for i in range(10)])
    assert len(search_all([many], "q", limit=3).hits) == 3


# ---------------------------------------------------------------------------
# hits_to_tree
# ---------------------------------------------------------------------------


def test_hits_to_tree_rebuilds_directories_from_the_import_path():
    tree = hits_to_tree([_hit("pkg.sub.mod.Alpha")], "root", ranked=False)
    (pkg,) = tree
    assert (pkg["name"], pkg["type"], pkg["path"]) == ("pkg", "directory", "root/pkg")
    (sub,) = pkg["children"]
    (mod,) = sub["children"]
    assert (mod["name"], mod["type"]) == ("mod.py", "file")
    (fn,) = mod["functions"]
    assert fn["name"] == "Alpha"
    assert fn["importPath"] == "pkg.sub.mod.Alpha"


def test_hits_to_tree_groups_two_nodes_of_one_module_together():
    tree = hits_to_tree(
        [_hit("pkg.mod.Alpha"), _hit("pkg.mod.Beta")], "root", ranked=False
    )
    (pkg,) = tree
    (mod,) = pkg["children"]
    assert [f["name"] for f in mod["functions"]] == ["Alpha", "Beta"]


def test_hits_to_tree_marks_every_entry_read_only():
    tree = hits_to_tree([_hit("pkg.mod.Alpha")], "root", ranked=False)
    (pkg,) = tree
    (mod,) = pkg["children"]
    assert pkg["catalog"] is True
    assert mod["catalog"] is True
    assert mod["functions"][0]["catalog"] is True


def test_unranked_entries_carry_their_real_node_type():
    """Filter results are the local tree: they must look like it."""
    tree = hits_to_tree(
        [_hit("pkg.mod.Conf", keywords=["aiflow", "inp_dataclass_node"])],
        "root",
        ranked=False,
    )
    fn = tree[0]["children"][0]["functions"][0]
    assert fn["nodeType"] == "class"
    assert fn["decorator"] == "as_inp_dataclass_node"
    assert "nodeType" not in tree[0]


def test_ranked_entries_are_tagged_remote():
    """A ranked hit need not contain the query, so it is rendered verbatim."""
    tree = hits_to_tree([_hit("pkg.mod.Alpha")], "root", ranked=True)
    assert tree[0]["nodeType"] == "remote"
    assert tree[0]["children"][0]["functions"][0]["nodeType"] == "remote"


def test_hits_to_tree_keeps_rank_order_of_modules():
    tree = hits_to_tree(
        [_hit("pkg.zeta.Z"), _hit("pkg.alpha.A")], "root", ranked=True
    )
    assert [c["name"] for c in tree[0]["children"]] == ["zeta.py", "alpha.py"]


def test_a_top_level_node_needs_no_module():
    tree = hits_to_tree([_hit("Alpha")], "root", ranked=False)
    (fn,) = tree
    assert fn["type"] == "function"
    assert fn["path"] == "root/Alpha"


# ---------------------------------------------------------------------------
# HttpAtlasSource
# ---------------------------------------------------------------------------


def test_http_source_forwards_the_limit(monkeypatch):
    seen = {}

    def fake_search(query, *, base_url=None, timeout=5.0, limit=None):
        seen.update(query=query, base_url=base_url, limit=limit)
        return []

    monkeypatch.setattr(node_catalog_client, "search", fake_search)
    HttpAtlasSource("https://atlas.example/api/v1").search("relax", 25)
    assert seen == {
        "query": "relax",
        "base_url": "https://atlas.example/api/v1",
        "limit": 25,
    }


def test_http_source_carries_tags_through_as_keywords(monkeypatch):
    """So a remote dataclass node shows its own icon, not a function's."""
    art = RemoteFunctionArtifact(
        artifact_id="id1",
        name="Conf",
        python_import="remote_pkg.Conf",
        tags=["aiflow", "inp_dataclass_node"],
    )
    monkeypatch.setattr(
        node_catalog_client, "search", lambda *a, **k: [art]
    )
    (hit,) = HttpAtlasSource("https://atlas.example/api/v1").search("conf", 25)
    assert hit.keywords == ["aiflow", "inp_dataclass_node"]
    assert hit_kind(hit) == ("class", "as_inp_dataclass_node")


def test_http_source_without_a_url_is_not_searchable(monkeypatch):
    monkeypatch.delenv(node_catalog_client.ENV_VAR, raising=False)
    source = HttpAtlasSource()
    assert source.can_search is False
    assert "SIM_ATLAS_API_URL" in source.status


def test_http_source_cannot_filter():
    """No substring endpoint server-side, and no file on disk to point at."""
    assert HttpAtlasSource("https://atlas.example/api/v1").filter("x", 25) == []
