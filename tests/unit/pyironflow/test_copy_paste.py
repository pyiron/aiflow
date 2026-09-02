"""Copy / Cut / Paste on the workflow canvas.

Covers the clipboard snapshot/restore semantics in _cmd_copy_nodes,
_cmd_cut_nodes and _cmd_paste_nodes, plus the friendly one-line log
messages that replaced the raw-JSON [cmd] line for these three commands
(e.g. "Copied node 'a'" instead of "[cmd] 'copyNodes' | '{"nodes":...}'").
"""

import json

import pytest

from core import Workflow

from fixtures.nodes import Add, Mul


@pytest.fixture
def widget(tmp_path):
    """A widget over a->b->c, mirroring test_run_stop.py's chain fixture."""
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


def clipboard_payload(*labels: str) -> str:
    return json.dumps({"nodes": [{"id": label, "x": 0, "y": 0} for label in labels]})


# --------------------------------------------------------------------------- #
#  Copy                                                                        #
# --------------------------------------------------------------------------- #


def test_copy_snapshots_the_node_without_touching_the_graph(widget):
    widget.dispatch_command("copyNodes", clipboard_payload("a"))

    owner = widget._clipboard_owner()
    assert "a" in owner._clipboard_nodes
    assert "a" in widget.graph.nodes


def test_copy_logs_a_friendly_singular_message(widget):
    widget.dispatch_command("copyNodes", clipboard_payload("a"))

    assert "Copied node 'a'" in log_messages(widget)


def test_copy_logs_a_friendly_plural_message(widget):
    widget.dispatch_command("copyNodes", clipboard_payload("a", "b"))

    assert "Copied 2 nodes: 'a', 'b'" in log_messages(widget)


def test_copy_does_not_log_the_raw_json_dump(widget):
    widget.dispatch_command("copyNodes", clipboard_payload("a"))

    assert not any("[cmd] 'copyNodes'" in m for m in log_messages(widget))


# --------------------------------------------------------------------------- #
#  Cut                                                                         #
# --------------------------------------------------------------------------- #


def test_cut_removes_the_node_but_keeps_it_in_the_clipboard(widget):
    widget.dispatch_command("cutNodes", clipboard_payload("a"))

    assert "a" not in widget.graph.nodes
    owner = widget._clipboard_owner()
    assert "a" in owner._clipboard_nodes


def test_cut_logs_a_friendly_message(widget):
    widget.dispatch_command("cutNodes", clipboard_payload("a"))

    assert "Cut node 'a'" in log_messages(widget)


# --------------------------------------------------------------------------- #
#  Paste                                                                       #
# --------------------------------------------------------------------------- #


def test_paste_after_copy_creates_a_clone_with_a_deduplicated_label(widget):
    widget.dispatch_command("copyNodes", clipboard_payload("a"))
    widget.dispatch_command("pasteNodes", clipboard_payload("a"))

    assert "a" in widget.graph.nodes  # original still there
    assert "a_1" in widget.graph.nodes  # clone got a fresh label


def test_paste_logs_a_friendly_message(widget):
    widget.dispatch_command("copyNodes", clipboard_payload("a"))
    widget.dispatch_command("pasteNodes", clipboard_payload("a"))

    assert "Pasted node 'a_1'" in log_messages(widget)


def test_paste_recreates_edges_purely_between_pasted_nodes(widget):
    # The fixture graph wires a's output into b's input; copying and
    # pasting both should recreate that same edge between their clones.
    widget.dispatch_command("copyNodes", clipboard_payload("a", "b"))
    widget.dispatch_command("pasteNodes", clipboard_payload("a", "b"))

    cloned_edges = [
        e for e in widget.graph.edges if e.source == "a_1" and e.target == "b_1"
    ]
    assert len(cloned_edges) == 1


def test_paste_with_nothing_copied_is_a_silent_no_op(widget):
    before = set(widget.graph.nodes)

    widget.dispatch_command("pasteNodes", clipboard_payload("a"))

    assert set(widget.graph.nodes) == before
    assert not any(m.startswith("Pasted") for m in log_messages(widget))
