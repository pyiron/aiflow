"""Commands that address more than one thing must arrive as one command.

``sendCommand`` writes the ``commands`` traitlet and calls ``save_changes``.
ipywidgets allows a single widget sync message in flight and merges everything
after that into a buffer keyed by attribute name, so a burst of writes to the
same attribute in one tick collapses: the first goes out, the last overwrites
the buffer, and every message in between is dropped without a trace.

The frontend used to loop — one ``delete_node`` per selected node, one
``delete_edge`` per deleted edge.  Selecting three nodes and pressing Delete
therefore removed all three from the canvas and only two from the graph, and
the divergence survived until the next full redraw.  Both now send the whole
batch as one JSON array; these tests pin the backend half of that, and that a
plain single-item payload still works for anything that sends one.
"""

import json

import pytest

from core import Workflow

from fixtures.nodes import Add, Mul


@pytest.fixture
def widget(tmp_path):
    """A widget over ``a -> b -> c``, a straight three-node chain."""
    from pyironflow.flow_widget import PyironFlowWidget
    from pyironflow.reactflow import ReactFlowWidget

    wf = Workflow("chain")
    wf.a = Add(x=1, y=2)
    wf.b = Mul(x=wf.a, y=10)
    wf.c = Add(x=wf.b, y=1)

    return PyironFlowWidget(
        workflow_path=str(tmp_path),
        nodes_path="pyiron_nodes",
        wf=wf,
        flow_widget=ReactFlowWidget(),
    )


def labels(widget) -> set:
    return set(widget.graph.nodes)


def edge_count(widget) -> int:
    return len(widget.graph.edges)


# --------------------------------------------------------------------------- #
#  Unpacking                                                                   #
# --------------------------------------------------------------------------- #


def test_a_bare_payload_is_a_batch_of_one():
    from pyironflow.flow_widget import PyironFlowWidget

    assert PyironFlowWidget._payload_batch("a") == ["a"]


def test_a_json_array_is_unpacked():
    from pyironflow.flow_widget import PyironFlowWidget

    assert PyironFlowWidget._payload_batch('["a", "b"]') == ["a", "b"]


def test_a_payload_that_only_looks_like_json_is_left_alone():
    """A label must never be lost to a parse error."""
    from pyironflow.flow_widget import PyironFlowWidget

    assert PyironFlowWidget._payload_batch("[not json") == ["[not json"]


# --------------------------------------------------------------------------- #
#  Deleting nodes                                                              #
# --------------------------------------------------------------------------- #


def test_deleting_one_node_still_works(widget):
    widget._dispatch_command("delete_node", "c")

    assert labels(widget) == {"a", "b"}


def test_every_node_in_a_batch_is_deleted(widget):
    """The middle one is what a loop of sendCommand calls used to lose."""
    widget._dispatch_command("delete_node", json.dumps(["a", "b", "c"]))

    assert labels(widget) == set()


def test_one_bad_label_does_not_abandon_the_rest(widget):
    widget._dispatch_command("delete_node", json.dumps(["a", "nosuchnode", "c"]))

    assert labels(widget) == {"b"}


def test_a_proxy_id_is_skipped_without_stopping_the_batch(widget):
    widget._dispatch_command("delete_node", json.dumps(["group::inner", "c"]))

    assert labels(widget) == {"a", "b"}


# --------------------------------------------------------------------------- #
#  Deleting edges                                                              #
# --------------------------------------------------------------------------- #


def test_deleting_one_edge_still_works(widget):
    before = edge_count(widget)

    widget._dispatch_command("delete_edge", "a/result > b/x")

    assert edge_count(widget) == before - 1


def test_every_edge_in_a_batch_is_deleted(widget):
    """React Flow reports all of a deleted node's edges in one call."""
    widget._dispatch_command(
        "delete_edge",
        json.dumps(["a/result > b/x", "b/result > c/x"]),
    )

    assert edge_count(widget) == 0


# --------------------------------------------------------------------------- #
#  The canvas-focus hint                                                       #
# --------------------------------------------------------------------------- #


def test_a_single_delete_still_names_the_node_to_focus(widget):
    assert widget._focus_for_command("delete_node", "c") == {"node": "c"}


def test_a_batch_delete_asks_for_no_focus(widget):
    """Several nodes have no one node to pan to, so the viewport stays put."""
    assert widget._focus_for_command("delete_node", json.dumps(["a", "c"])) is None


def test_a_batch_edge_delete_asks_for_no_focus(widget):
    payload = json.dumps(["a/result > b/x", "b/result > c/x"])

    assert widget._focus_for_command("delete_edge", payload) is None
