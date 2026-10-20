"""The sidebar's catalog sources: kind detection, merging, and tree shaping.

``node_sources`` must stay importable where sim-atlas is not installed — the
HTTP catalog is stdlib-only and the local index lives in
``aiflow.gui.sim_atlas_index`` for exactly that reason.  The first test pins
that boundary; the rest cover the pure logic the sidebar depends on.
"""

import sys
import time

import pytest

from aiflow.gui import node_catalog_client, node_sources
from aiflow.gui.node_catalog_client import CatalogError, RemoteFunctionArtifact
from aiflow.gui.node_sources import (
    CatalogHit,
    HttpAtlasSource,
    NodeSource,
    SourceRef,
    availability,
    filter_all,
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


def _refs(*specs):
    """``SourceRef``s from ``(kind, artifact_id, source)`` triples."""
    return [
        SourceRef(
            label=f"{kind} catalog",
            kind=kind,
            artifact_id=artifact_id,
            fingerprint=node_sources._fingerprint(source),
        )
        for kind, artifact_id, source in specs
    ]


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
    assert local.refs == []


def test_merge_hits_records_each_sources_own_id():
    """The whole point of the refs: one node, two catalogs, two ids.

    Keeping only the surviving copy's id would make it impossible to tell a
    node both catalogs really hold from two that merely share a name.
    """
    local = _hit("pkg.mod.Add", artifact_id="aaa", source="def Add(): ...")
    remote = _hit("pkg.mod.Add", artifact_id="bbb", source="def Add(): ...")
    (merged,) = merge_hits(
        [
            (SourceRef(label="library", kind="local"), [local]),
            (SourceRef(label="atlas", kind="remote"), [remote]),
        ]
    )
    assert [(r.label, r.kind, r.artifact_id) for r in merged.refs] == [
        ("library", "local", "aaa"),
        ("atlas", "remote", "bbb"),
    ]
    # The surviving copy is still the local one.
    assert merged.artifact_id == "aaa"


def test_merge_hits_unifies_copies_that_share_a_content_hash():
    """A catalog records the import path of whoever uploaded the node.

    That need not be the path the same node has in a local library, so keying
    the merge on the path alone split every shared node into a "local" row
    beside a "remote" one, each claiming the other did not exist.
    """
    local = _hit("mylib.ops.Multiply", artifact_id="59d4a6", source=SRC)
    remote = _hit("pyiron_nodes.ops.Multiply", artifact_id="59d4a6", source=SRC)
    merged = merge_hits(
        [
            (SourceRef(label="library", kind="local"), [local]),
            (SourceRef(label="atlas", kind="remote"), [remote]),
        ]
    )
    assert len(merged) == 1
    # The local copy survives, so it still resolves to a file on disk.
    assert merged[0].python_import == "mylib.ops.Multiply"
    assert availability(merged[0])[0] == "synced"


def test_merge_hits_unifies_copies_that_share_only_an_import_path():
    """Differing ids at the same path is exactly an edited local copy."""
    local = _hit("pkg.ops.Add", artifact_id="aaa", source=SRC)
    remote = _hit("pkg.ops.Add", artifact_id="bbb", source="def Add(): return 0\n")
    merged = merge_hits(
        [
            (SourceRef(label="library", kind="local"), [local]),
            (SourceRef(label="atlas", kind="remote"), [remote]),
        ]
    )
    assert len(merged) == 1
    assert availability(merged[0])[0] == "differs"


def test_merge_hits_chains_sameness_through_both_keys():
    """One group, linked id-to-id on one side and path-to-path on the other."""
    local = _hit("mylib.ops.Add", artifact_id="aaa", source=SRC)
    by_id = _hit("published.ops.Add", artifact_id="aaa", source=SRC)
    by_path = _hit("mylib.ops.Add", artifact_id="ccc", source=SRC)
    merged = merge_hits(
        [
            (SourceRef(label="library", kind="local"), [local]),
            (SourceRef(label="atlas", kind="remote"), [by_id, by_path]),
        ]
    )
    assert len(merged) == 1
    assert merged[0].python_import == "mylib.ops.Add"


def test_merge_hits_keeps_a_ref_per_copy_but_names_a_catalog_once():
    """One catalog can hold several copies; it is still one catalog.

    Keeping only its first copy would have `availability` compare against
    whichever one happened to rank highest rather than against all of them.
    """
    local = _hit("pkg.ops.Add", artifact_id="aaa", source=SRC)
    stale = _hit("pkg.ops.Add", artifact_id="bbb", source="def Add(): return 0\n")
    same = _hit("other.ops.Add", artifact_id="aaa", source=SRC)
    (merged,) = merge_hits(
        [
            (SourceRef(label="library", kind="local"), [local]),
            (SourceRef(label="atlas", kind="remote"), [stale, same]),
        ]
    )
    assert [r.artifact_id for r in merged.refs] == ["aaa", "bbb", "aaa"]
    assert merged.origins == ["library", "atlas"]
    # The atlas does hold this exact code, even though it also holds another.
    assert availability(merged)[0] == "synced"


def test_merge_hits_still_takes_a_bare_label():
    """A caller with nothing to say beyond a name need not build a ref."""
    (merged,) = merge_hits([("local", [_hit("pkg.mod.Add")])])
    assert merged.origins == ["local"]
    assert merged.refs == [SourceRef(label="local")]


# ---------------------------------------------------------------------------
# search_all
# ---------------------------------------------------------------------------


class _Fake(NodeSource):
    def __init__(self, label, hits=(), exc=None, delay=0.0, status=None, kind=""):
        self.label = label
        self.kind = kind
        self._hits = list(hits)
        self._exc = exc
        self._delay = delay
        self._status = status

    @property
    def status(self):
        return self._status

    def _answer(self):
        if self._delay:
            time.sleep(self._delay)
        if self._exc:
            raise self._exc
        return self._hits

    def search(self, query, limit):
        return self._answer()

    def filter(self, query, limit, *, case_sensitive=False):
        return self._answer()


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
# filter_all
# ---------------------------------------------------------------------------


def test_filter_all_merges_every_ready_source():
    a = _Fake("a", [_hit("pkg.A")], kind="local")
    b = _Fake("b", [_hit("pkg.A"), _hit("pkg.B")], kind="remote")
    outcome = filter_all([a, b], "q")
    assert {h.python_import for h in outcome.hits} == {"pkg.A", "pkg.B"}
    shared = next(h for h in outcome.hits if h.python_import == "pkg.A")
    assert [r.kind for r in shared.refs] == ["local", "remote"]


def test_filter_all_times_out_a_hung_source_and_keeps_the_rest():
    """Filtering runs on every keystroke; a dead catalog must not hold it up."""
    good = _Fake("good", [_hit("pkg.A")], kind="local")
    slow = _Fake("slow", [_hit("pkg.B")], delay=5.0, kind="remote")
    outcome = filter_all([good, slow], "q", timeout=0.2)
    assert [h.python_import for h in outcome.hits] == ["pkg.A"]
    assert outcome.errors and outcome.errors[0][0] == "slow"
    assert "timed out" in outcome.errors[0][1]


def test_filter_all_records_a_failing_source_without_losing_the_others():
    good = _Fake("good", [_hit("pkg.A")], kind="local")
    bad = _Fake("bad", exc=CatalogError("boom"), kind="remote")
    outcome = filter_all([good, bad], "q")
    assert [h.python_import for h in outcome.hits] == ["pkg.A"]
    assert outcome.errors == [("bad", "boom")]


def test_filter_all_does_not_truncate():
    """The caller regroups these per module, so a cap would gut a module."""
    many = _Fake("a", [_hit(f"pkg.F{i}") for i in range(10)], kind="local")
    assert len(filter_all([many], "q", limit=3).hits) == 10


# ---------------------------------------------------------------------------
# availability
# ---------------------------------------------------------------------------

SRC = "@as_function_node\ndef Add(x, y):\n    total = x + y\n    return total\n"


@pytest.mark.parametrize(
    "specs, expected",
    [
        # Only one catalog knows it.
        ([("local", "aaa", SRC)], "local"),
        ([("remote", "aaa", SRC)], "remote"),
        # Both, agreeing on the id — the ordinary shared node.
        ([("local", "aaa", SRC), ("remote", "aaa", SRC)], "synced"),
        # Both, disagreeing on the id and on the code.
        (
            [("local", "aaa", SRC), ("remote", "bbb", "def Add(): return 0\n")],
            "differs",
        ),
        # Ids differ but the code does not: sim-atlas's toolkit parsers do not
        # all normalise source the same way before hashing, so an id mismatch
        # alone is not evidence of a deviation.
        (
            [
                ("local", "aaa", SRC),
                ("remote", "bbb", "  " + SRC.replace("\n", "\n  ")),
            ],
            "synced",
        ),
        (
            [("local", "aaa", SRC), ("remote", "bbb", SRC.replace("\n", "\r\n"))],
            "synced",
        ),
        # Ids differ and one side stored no source: nothing is known, so say
        # the quieter thing rather than cry wolf.
        ([("local", "aaa", SRC), ("remote", "bbb", "")], "synced"),
    ],
)
def test_availability_states(specs, expected):
    assert availability(_hit("pkg.Add", refs=_refs(*specs)))[0] == expected


def test_availability_is_silent_when_no_catalog_said_what_it_was():
    assert availability(_hit("pkg.Add", refs=[SourceRef(label="somewhere")])) == (
        "",
        "",
    )
    assert availability(_hit("pkg.Add")) == ("", "")


def test_availability_names_the_remote_catalog_in_its_detail():
    hit = _hit("pkg.Add", refs=_refs(("local", "aaa", SRC), ("remote", "aaa", SRC)))
    assert "remote catalog" in availability(hit)[1]


def test_availability_says_so_when_it_could_not_compare():
    """The uncertainty belongs in the tooltip, not in a scarier badge."""
    hit = _hit("pkg.Add", refs=_refs(("local", "aaa", SRC), ("remote", "bbb", "")))
    state, detail = availability(hit)
    assert state == "synced"
    assert "could not be compared" in detail


def test_availability_fields_are_json_safe():
    """The refs are dataclasses; only their verdict may reach ``tree_data``."""
    import json

    hit = _hit("pkg.Add", refs=_refs(("local", "aaa", SRC)))
    assert json.dumps(node_sources.availability_fields(hit))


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
    tree = hits_to_tree([_hit("pkg.zeta.Z"), _hit("pkg.alpha.A")], "root", ranked=True)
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

    def fake_search(query, *, base_url=None, timeout=5.0, limit=None, mode=""):
        seen.update(query=query, base_url=base_url, limit=limit, mode=mode)
        return []

    monkeypatch.setattr(node_catalog_client, "search", fake_search)
    HttpAtlasSource("https://atlas.example/api/v1").search("relax", 25)
    assert seen == {
        "query": "relax",
        "base_url": "https://atlas.example/api/v1",
        "limit": 25,
        # Named rather than left to the server's default, which can change.
        "mode": "hybrid",
    }


def test_http_source_carries_tags_through_as_keywords(monkeypatch):
    """So a remote dataclass node shows its own icon, not a function's."""
    art = RemoteFunctionArtifact(
        artifact_id="id1",
        name="Conf",
        python_import="remote_pkg.Conf",
        tags=["aiflow", "inp_dataclass_node"],
    )
    monkeypatch.setattr(node_catalog_client, "search", lambda *a, **k: [art])
    (hit,) = HttpAtlasSource("https://atlas.example/api/v1").search("conf", 25)
    assert hit.keywords == ["aiflow", "inp_dataclass_node"]
    assert hit_kind(hit) == ("class", "as_inp_dataclass_node")


def test_http_source_without_a_url_is_not_searchable(monkeypatch):
    monkeypatch.delenv(node_catalog_client.ENV_VAR, raising=False)
    source = HttpAtlasSource()
    assert source.can_search is False
    assert "SIM_ATLAS_API_URL" in source.status


def test_http_source_filters_with_the_substring_mode(monkeypatch):
    """``mode="substring"`` reaches the same storage call the local index makes.

    Without it the server ranks instead of matching, and a filtered row could
    be one that does not contain the query at all.
    """
    seen = {}

    def fake_search(query, *, base_url=None, timeout=5.0, limit=None, mode=""):
        seen.update(query=query, mode=mode)
        return [
            RemoteFunctionArtifact(
                artifact_id="r1", name="Relax", python_import="remote_pkg.Relax"
            )
        ]

    monkeypatch.setattr(node_catalog_client, "search", fake_search)
    hits = HttpAtlasSource("https://atlas.example/api/v1").filter("elax", 25)
    assert seen == {"query": "elax", "mode": "substring"}
    assert [h.python_import for h in hits] == ["remote_pkg.Relax"]


def test_http_source_without_a_url_does_not_filter():
    """Nothing to ask, so nothing comes back — and no exception either."""
    assert HttpAtlasSource("").filter("x", 25) == []


def test_http_source_narrows_a_case_sensitive_filter_itself(monkeypatch):
    """The server has no case_sensitive flag, so it always folds.

    Dropping the rows it should not have returned can only ever remove a
    badge, never invent one.
    """
    monkeypatch.setattr(
        node_catalog_client,
        "search",
        lambda *a, **k: [
            RemoteFunctionArtifact(
                artifact_id="r1", name="Relax", python_import="remote_pkg.Relax"
            ),
            RemoteFunctionArtifact(
                artifact_id="r2", name="relax", python_import="remote_pkg.relax"
            ),
        ],
    )
    source = HttpAtlasSource("https://atlas.example/api/v1")
    assert len(source.filter("relax", 25)) == 2
    kept = source.filter("relax", 25, case_sensitive=True)
    assert [h.python_import for h in kept] == ["remote_pkg.relax"]
