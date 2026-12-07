"""Node hashes of the roundtrip corpus, pinned.

A node's hash names the node each connected input comes from.  These values
were recorded while that source was read from ``Port.connections``; deriving
it from the graph's edges must give the same hashes for graphs that were never
grouped or ungrouped, because a changed hash silently orphans cached results.

The ``loaded`` hash of ``eval`` differs from the in-memory one.  That predates
the edge-derived source and is pinned as found.  Group children load with their
in-memory hashes.

Hashes are 16-character prefixes.  If a change to the hash is intended,
re-record them and note it in the changelog.
"""

import tempfile

import pytest
from test_roundtrip_corpus import CORPUS  # sibling test module, not a package

from aiflow import database
from aiflow.core.graph import Graph
from aiflow.core.node import GroupNode

PINNED = {
    "chain": {
        "before": {
            "add": "328cc594c7de9b4d",
            "mul": "b50e13c1d25c9374",
        },
        "after_run": {
            "add": "328cc594c7de9b4d",
            "mul": "b50e13c1d25c9374",
        },
        "loaded": {
            "add": "328cc594c7de9b4d",
            "mul": "b50e13c1d25c9374",
        },
    },
    "with_group": {
        "before": {
            "grp": "8a7a2ff66e5d963c",
            "grp/add": "328cc594c7de9b4d",
            "tail": "26efccb5cef68a2a",
        },
        "after_run": {
            "grp": "8a7a2ff66e5d963c",
            "grp/add": "328cc594c7de9b4d",
            "tail": "26efccb5cef68a2a",
        },
        "loaded": {
            "grp": "8a7a2ff66e5d963c",
            "grp/add": "328cc594c7de9b4d",
            "tail": "26efccb5cef68a2a",
        },
    },
    "multi_out_group": {
        "before": {
            "grp": "d0d45fab903d45b7",
            "grp/add": "5911c2dc964fb9ac",
            "grp/mul": "7d98817e9a7ca4a1",
        },
        "after_run": {
            "grp": "d0d45fab903d45b7",
            "grp/add": "5911c2dc964fb9ac",
            "grp/mul": "7d98817e9a7ca4a1",
        },
        "loaded": {
            "grp": "d0d45fab903d45b7",
            "grp/add": "5911c2dc964fb9ac",
            "grp/mul": "7d98817e9a7ca4a1",
        },
    },
    "higher_order": {
        "before": {
            "calc": "5d09a5a8104ec7f7",
            "eval": "8fd17c2b55d3d6d6",
        },
        "after_run": {
            "calc": "5d09a5a8104ec7f7",
            "eval": "8fd17c2b55d3d6d6",
        },
        "loaded": {
            "calc": "5d09a5a8104ec7f7",
            "eval": "8560fb0b491c01d8",
        },
    },
}


def _hashes(graph: Graph, prefix: str = "") -> dict[str, str]:
    out = {}
    for label, node in graph.nodes.items():
        out[prefix + label] = database.get_hash(node)[:16]
        if isinstance(node, GroupNode):
            out.update(_hashes(node.subgraph, f"{prefix}{label}/"))
    return out


@pytest.mark.parametrize("name", sorted(PINNED))
def test_hashes_match_the_pinned_values(name):
    wf = CORPUS[name]()
    graph = wf._graph
    assert _hashes(graph) == PINNED[name]["before"]

    with tempfile.TemporaryDirectory() as td:
        graph.save(f"{td}/graph.json")
        assert _hashes(Graph.load(f"{td}/graph.json")) == PINNED[name]["loaded"]

    wf.run()
    assert _hashes(graph) == PINNED[name]["after_run"]
