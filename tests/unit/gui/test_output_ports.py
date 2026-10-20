"""Per-port output in the Output panel.

A node with several output ports used to have its result collapsed into one
tuple, so a node returning ``(structure, table)`` showed neither the viewer
nor the table — only ``repr(tuple)``.  Each port now renders on its own and
the parts are tagged with ``metadata["port"]``, which is what the panel turns
into one tab per port.

These tests pin down the contract the frontend reads: which parts carry a
port, in what order, where the execution time goes, and that a single-output
node still sends exactly what it always sent.
"""

import json

import pandas as pd
import pytest

from aiflow.core import Workflow
from aiflow.core.node import as_function_node

from fixtures.nodes import Add, SplitRange


# --------------------------------------------------------------------------- #
#  Nodes                                                                       #
# --------------------------------------------------------------------------- #


@as_function_node
def NumberAndTable(n: float = 1.0):
    """Two ports whose values want two different renderings."""
    number = n
    table = pd.DataFrame({"a": [1, 2], "b": [3, 4]})
    return number, table


class _Unrepresentable:
    """Renders to nothing at all — its port must still survive."""

    def __repr__(self):
        raise RuntimeError("no repr for you")


# --------------------------------------------------------------------------- #
#  Fixtures / helpers                                                          #
# --------------------------------------------------------------------------- #


def make_widget(wf, tmp_path):
    from aiflow.gui.flow_widget import PyironFlowWidget
    from aiflow.gui.reactflow import ReactFlowWidget

    return PyironFlowWidget(
        workflow_path=str(tmp_path),
        nodes_path="pyiron_nodes",
        wf=wf,
        flow_widget=ReactFlowWidget(),
    )


@pytest.fixture
def two_port_widget(tmp_path):
    wf = Workflow("two_ports")
    wf.span = SplitRange(x=5.0, width=2.0)
    return make_widget(wf, tmp_path)


@pytest.fixture
def one_port_widget(tmp_path):
    wf = Workflow("one_port")
    wf.sum = Add(x=1.0, y=2.0)
    return make_widget(wf, tmp_path)


def run_and_read(widget, label) -> list:
    """Run *label* to completion and return the MIME parts it produced."""
    widget._dispatch_node_command("run", label)
    thread = widget._run_thread
    assert thread is not None, "the run command did not start a worker thread"
    thread.join(30)
    assert not thread.is_alive(), "the run did not finish"
    return json.loads(widget.flow_widget.output_mime or "[]")


def ports_of(parts: list) -> list:
    """Port labels in the order they first appear."""
    seen = []
    for part in parts:
        port = (part.get("metadata") or {}).get("port")
        if port is not None and port not in seen:
            seen.append(port)
    return seen


# --------------------------------------------------------------------------- #
#  Multi-output                                                                #
# --------------------------------------------------------------------------- #


def test_each_output_port_gets_its_own_tagged_group(two_port_widget):
    parts = run_and_read(two_port_widget, "span")

    # Node order, not sorted order — the tabs must read like the node's ports.
    assert ports_of(parts) == ["low", "high"]

    by_port = {}
    for part in parts:
        port = (part.get("metadata") or {}).get("port")
        if port:
            by_port.setdefault(port, []).append(part)
    assert by_port["low"], "the 'low' port produced no part, so it gets no tab"
    assert by_port["high"], "the 'high' port produced no part, so it gets no tab"

    assert "3.0" in by_port["low"][0]["data"]    # 5.0 - 2.0
    assert "7.0" in by_port["high"][0]["data"]   # 5.0 + 2.0


def test_the_execution_time_stays_out_of_the_port_tabs(two_port_widget):
    parts = run_and_read(two_port_widget, "span")

    footer = [p for p in parts if (p.get("metadata") or {}).get("exec_time")]
    assert len(footer) == 1
    assert "Execution time" in footer[0]["data"]
    # No port key — otherwise it would be buried inside the last port's tab
    # instead of sitting under the tab strip.
    assert "port" not in (footer[0].get("metadata") or {})


def test_ports_render_in_their_own_formats(tmp_path):
    wf = Workflow("mixed")
    wf.mixed = NumberAndTable(n=1.5)
    parts = run_and_read(make_widget(wf, tmp_path), "mixed")

    def first_of(port):
        return next(p for p in parts if (p.get("metadata") or {}).get("port") == port)

    assert first_of("number")["mime_type"] == "text/plain"
    assert first_of("table")["mime_type"] == "text/html"
    assert "<table" in first_of("table")["data"].lower()


def test_a_port_that_renders_to_nothing_still_gets_a_part():
    from aiflow.gui.flow_widget import _mime_parts_for_port

    parts = _mime_parts_for_port("broken", _Unrepresentable())

    assert len(parts) == 1
    assert parts[0]["metadata"]["port"] == "broken"
    assert "_Unrepresentable" in parts[0]["data"]


def test_the_port_tag_does_not_clobber_the_rest_of_the_metadata():
    from aiflow.gui.flow_widget import _mime_parts_for_port

    parts = _mime_parts_for_port("table", pd.DataFrame({"a": [1]}))

    assert all(p["metadata"]["port"] == "table" for p in parts)


# --------------------------------------------------------------------------- #
#  Single output — the long-standing path, unchanged                           #
# --------------------------------------------------------------------------- #


def test_a_single_output_node_sends_no_port_tags(one_port_widget):
    parts = run_and_read(one_port_widget, "sum")

    assert parts, "the run produced no output at all"
    assert ports_of(parts) == []
    # Execution time is still spliced onto the trailing text part, as before.
    assert "Execution time" in parts[-1]["data"]
    assert "3.0" in "".join(p["data"] for p in parts)
