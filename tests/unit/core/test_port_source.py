"""Where a connected input comes from is read from the graph's edges.

Grouping, ungrouping and deleting edges rewrite the edges; anything that
remembered the source separately went stale.
"""

from aiflow import database
from aiflow.core import Workflow
from aiflow.database.instance_database.node import node_inputs_to_jsongroup
from fixtures.nodes import Add


def _chain() -> Workflow:
    wf = Workflow("chain")
    wf.a = Add(x=1.0, y=2.0)
    wf.b = Add(x=wf.a, y=3.0)
    return wf


def test_source_names_the_upstream_node_and_handle():
    graph = _chain()._graph

    assert graph.nodes["b"].inputs.x.source() == (graph.nodes["a"], "result")


def test_an_unconnected_input_has_no_source():
    graph = _chain()._graph

    assert graph.nodes["a"].inputs.x.source() is None
    assert graph.nodes["b"].inputs.y.source() is None


def test_a_deleted_edge_leaves_no_source():
    graph = _chain()._graph
    graph.delete_edge("a", "result", "b", "x")

    assert graph.nodes["b"].inputs.x.source() is None


def test_a_disconnected_input_keeps_its_new_value_when_saved():
    graph = _chain()._graph
    graph.delete_edge("a", "result", "b", "x")
    graph.nodes["b"].inputs.x.value = 5.0

    assert graph.nodes["b"].__getstate__()["inputs"]["x"] == {"value": 5.0}


def test_after_grouping_the_hash_names_the_group():
    graph = _chain()._graph
    graph.group_nodes(["a"], "grp")

    reference = node_inputs_to_jsongroup(graph.nodes["b"])["x"]

    assert reference == database.get_hash(graph.nodes["grp"]) + "@result"
