"""Undo / Redo (Ctrl+Z / Ctrl+Y) on the workflow canvas.

Covers the snapshot-and-diff bookkeeping in _dispatch_command (see
_UNDOABLE_COMMANDS / _record_undo_snapshot) and the _cmd_undo/_cmd_redo
handlers themselves: a graph-mutating command pushes a pre-edit snapshot,
undo restores it and pushes the pre-undo state onto the redo stack, a
fresh edit clears whatever redo history was pending, and commands that
don't actually change anything (or aren't graph edits at all) push
nothing.
"""

import json

import pytest

from core import Workflow

from fixtures.nodes import Add, Mul


@pytest.fixture
def widget(tmp_path):
    """A widget over a->b->c, mirroring test_copy_paste.py's chain fixture."""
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


def log_messages(widget) -> list[str]:
    return [e["message"] for e in json.loads(widget.flow_widget.log_data or "[]")]


def edge_string(source: str, source_handle: str, target: str, target_handle: str) -> str:
    return f"{source}/{source_handle} > {target}/{target_handle}"


def mydata_focus(widget) -> dict | None:
    return json.loads(widget.flow_widget.mydata).get("focus")


# --------------------------------------------------------------------------- #
#  Basic undo/redo of a structural edit                                       #
# --------------------------------------------------------------------------- #


def test_undo_reverts_a_delete_node(widget):
    widget.dispatch_command("delete_node", "c")
    assert "c" not in widget.graph.nodes

    widget.dispatch_command("undo", "")

    assert "c" in widget.graph.nodes


def test_redo_reapplies_the_undone_delete(widget):
    widget.dispatch_command("delete_node", "c")
    widget.dispatch_command("undo", "")
    widget.dispatch_command("redo", "")

    assert "c" not in widget.graph.nodes


def test_undo_reverts_a_value_change(widget):
    widget.dispatch_command(
        "change_node_value",
        json.dumps({"label": "a", "handle": "x", "value": 99}),
    )
    assert widget.graph.nodes["a"].inputs["x"].value == 99

    widget.dispatch_command("undo", "")

    assert widget.graph.nodes["a"].inputs["x"].value == 1


def test_undo_reverts_an_added_edge(widget):
    # c's y input is a literal default (c = Add(x=wf.b, y=1)); wire a's
    # output onto it instead, then undo the rewiring away. (Wiring c/b
    # together the other way around would close a cycle, since c already
    # depends on b.)
    widget.dispatch_command("add_edge", edge_string("a", "result", "c", "y"))
    assert any(
        e.source == "a" and e.target == "c" for e in widget.graph.edges
    )

    widget.dispatch_command("undo", "")

    assert not any(e.source == "a" and e.target == "c" for e in widget.graph.edges)


# --------------------------------------------------------------------------- #
#  Stack semantics                                                             #
# --------------------------------------------------------------------------- #


def test_a_fresh_edit_clears_the_redo_stack(widget):
    widget.dispatch_command("delete_node", "c")
    widget.dispatch_command("undo", "")  # "c" restored, redo now holds it
    widget.dispatch_command("delete_node", "b")  # a new edit

    widget.dispatch_command("redo", "")

    # The pending "restore c" redo was dropped by the new edit, so redo was
    # a no-op: "b" (the most recent edit) stays deleted, "c" stays present.
    assert "b" not in widget.graph.nodes
    assert "c" in widget.graph.nodes


def test_multiple_undos_walk_back_in_order(widget):
    widget.dispatch_command("delete_node", "c")
    widget.dispatch_command("delete_node", "b")

    widget.dispatch_command("undo", "")
    assert "b" in widget.graph.nodes
    assert "c" not in widget.graph.nodes

    widget.dispatch_command("undo", "")
    assert "c" in widget.graph.nodes


def test_undo_with_empty_history_is_a_silent_no_op(widget):
    before = set(widget.graph.nodes)

    widget.dispatch_command("undo", "")

    assert set(widget.graph.nodes) == before
    assert "Nothing to undo." in log_messages(widget)


def test_redo_with_empty_history_is_a_silent_no_op(widget):
    before = set(widget.graph.nodes)

    widget.dispatch_command("redo", "")

    assert set(widget.graph.nodes) == before
    assert "Nothing to redo." in log_messages(widget)


# --------------------------------------------------------------------------- #
#  Commands that must not pollute the undo stack                              #
# --------------------------------------------------------------------------- #


def test_non_mutating_commands_are_not_undoable(widget):
    widget.dispatch_command("selected_nodes", "a")
    widget.dispatch_command("refreshGraphView", "")

    assert widget._undo_stack == []


def test_a_no_op_edit_pushes_nothing(widget):
    # Re-adding the exact same edge that already exists changes nothing in
    # the generated code, so it should not create an undo step.
    widget.dispatch_command("add_edge", edge_string("a", "result", "b", "x"))

    assert widget._undo_stack == []


def test_copy_alone_is_not_undoable(widget):
    # copyNodes only touches the clipboard, never self.graph.
    widget.dispatch_command(
        "copyNodes", json.dumps({"nodes": [{"id": "a", "x": 0, "y": 0}]})
    )

    assert widget._undo_stack == []


def test_cut_is_undoable(widget):
    widget.dispatch_command(
        "cutNodes", json.dumps({"nodes": [{"id": "c", "x": 0, "y": 0}]})
    )
    assert "c" not in widget.graph.nodes

    widget.dispatch_command("undo", "")

    assert "c" in widget.graph.nodes


# --------------------------------------------------------------------------- #
#  Focus: where the canvas should jump/highlight on undo/redo                 #
# --------------------------------------------------------------------------- #


def test_undo_of_a_value_change_focuses_the_node_and_port(widget):
    widget.dispatch_command(
        "change_node_value",
        json.dumps({"label": "a", "handle": "x", "value": 99}),
    )

    widget.dispatch_command("undo", "")

    assert mydata_focus(widget) == {"node": "a", "port": "x"}


def test_redo_of_a_value_change_focuses_the_same_node_and_port(widget):
    widget.dispatch_command(
        "change_node_value",
        json.dumps({"label": "a", "handle": "x", "value": 99}),
    )
    widget.dispatch_command("undo", "")

    widget.dispatch_command("redo", "")

    assert mydata_focus(widget) == {"node": "a", "port": "x"}


def test_undo_of_a_delete_node_focuses_the_restored_node(widget):
    widget.dispatch_command("delete_node", "c")

    widget.dispatch_command("undo", "")

    assert mydata_focus(widget) == {"node": "c"}


def test_undo_of_an_added_edge_focuses_the_edges_target(widget):
    widget.dispatch_command("add_edge", edge_string("a", "result", "c", "y"))

    widget.dispatch_command("undo", "")

    assert mydata_focus(widget) == {"node": "c", "port": "y"}


def test_a_command_with_no_clear_single_target_has_no_focus(widget):
    # clearFlow replaces the whole graph — there's no single node to point
    # at, so undoing it back to the original graph should leave focus unset
    # rather than pointing at something arbitrary.
    widget.dispatch_command("clearFlow", "")

    widget.dispatch_command("undo", "")

    assert mydata_focus(widget) is None


# --------------------------------------------------------------------------- #
#  Positions: undo/redo restores the *whole* layout as it looked pre-edit,    #
#  not just each surviving node's own independently-remembered spot          #
#  (deleting a node re-lays-out whatever's left, so those can otherwise      #
#  belong to two different layouts by the time of an undo).                  #
# --------------------------------------------------------------------------- #


def mydata_positions(widget) -> dict | None:
    return json.loads(widget.flow_widget.mydata).get("positions")


def set_frontend_positions(widget, **positions: dict) -> None:
    widget.flow_widget.nodes = json.dumps(
        [{"id": label, "position": pos} for label, pos in positions.items()]
    )


def test_undo_restores_the_full_pre_edit_layout(widget):
    # a/b/c sit at their "pre-delete" spots...
    set_frontend_positions(widget, a={"x": 0, "y": 0}, b={"x": 100, "y": 0}, c={"x": 200, "y": 0})
    widget.dispatch_command("delete_node", "c")
    # ...then a/b get auto-laid-out into new spots once c is gone, exactly
    # the way a live delete_node already re-lays-out the survivors — the
    # frontend syncs that back before the *next* undoable command runs.
    set_frontend_positions(widget, a={"x": 0, "y": 0}, b={"x": 50, "y": 0})

    widget.dispatch_command("undo", "")

    # The restored layout is the ORIGINAL a/b/c arrangement, not a mix of
    # b's post-delete spot with c's independently-remembered one.
    assert mydata_positions(widget) == {
        "a": {"x": 0, "y": 0},
        "b": {"x": 100, "y": 0},
        "c": {"x": 200, "y": 0},
    }


def test_redo_restores_the_post_edit_layout(widget):
    set_frontend_positions(widget, a={"x": 0, "y": 0}, b={"x": 100, "y": 0}, c={"x": 200, "y": 0})
    widget.dispatch_command("delete_node", "c")
    set_frontend_positions(widget, a={"x": 0, "y": 0}, b={"x": 50, "y": 0})

    widget.dispatch_command("undo", "")
    widget.dispatch_command("redo", "")

    assert mydata_positions(widget) == {"a": {"x": 0, "y": 0}, "b": {"x": 50, "y": 0}}
