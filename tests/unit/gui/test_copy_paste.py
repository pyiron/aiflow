"""Copy / Cut / Paste on the workflow canvas.

Covers the clipboard snapshot/restore semantics in _cmd_copy_nodes,
_cmd_cut_nodes and _cmd_paste_nodes, plus the friendly one-line log
messages that replaced the raw-JSON [cmd] line for these three commands
(e.g. "Copied node 'a'" instead of "[cmd] 'copyNodes' | '{"nodes":...}'").
"""

import json

import pytest

from aiflow.core import get_hash


@pytest.fixture
def widget(chain_widget):
    return chain_widget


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


INLINE = """
from aiflow.core import Workflow, as_function_node

@as_function_node
def Inline(x: float = 1.0) -> float:
    y = x * 2
    return y

wf = Workflow("w")
wf.inline = Inline(x=3.0)
"""


@pytest.mark.parametrize("label", ["a", "at_default", "inline"])
def test_a_pasted_node_is_the_node_that_was_copied(widget, label):
    """Same type, definition and inputs, so the same hash — also for a port
    left at its declared default (in the hash because it is declared), and
    for a node defined in a workflow file, whose module path is not its
    class's."""
    from aiflow.core.workflow_to_graph import workflow_code_to_graph
    from fixtures.nodes import Add

    if label == "inline":
        widget.graph.add_node(workflow_code_to_graph(INLINE).nodes["inline"])
    elif label == "at_default":
        node = Add(x=1)
        node.label = label
        widget.graph.add_node(node)
    original = widget.graph.nodes[label]

    widget.dispatch_command("copyNodes", clipboard_payload(label))
    widget.dispatch_command("pasteNodes", clipboard_payload(label))

    clone = widget.graph.nodes[f"{label}_1"]
    assert clone.module_path == original.module_path
    assert get_hash(clone) == get_hash(original)


def test_an_edit_inside_a_pasted_group_is_saved_as_code(widget, tmp_path):
    """The group and its copy are two factories in the file."""
    from aiflow.core import Graph

    # At its default, so that the group doesn't expose it.
    y = widget.graph.nodes["b"].inputs["y"]
    y.value = y.default
    widget.graph.group_nodes(["b"], group_name="G")
    widget.dispatch_command("copyNodes", clipboard_payload("G"))
    widget.dispatch_command("pasteNodes", clipboard_payload("G"))
    inner = widget.graph.nodes["G_1"].subgraph.nodes["b"]
    inner.inputs["y"].value = 10.0

    saved = tmp_path / "pasted.py"
    widget.graph.save_as_code(saved)
    reloaded = Graph.load_from_code(saved)
    values = {
        label: reloaded.nodes[label].subgraph.nodes["b"].inputs["y"].value
        for label in ("G", "G_1")
    }
    assert values == {"G": y.default, "G_1": 10.0}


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
