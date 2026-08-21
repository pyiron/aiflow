"""
Unit tests for the workflow links in a rendered DataFrame.

The benchmark's results table carries a ``workflow_path`` per row; these tests
cover the two pure functions that turn it into something clickable — the HTML
renderer that emits the anchor, and the AST pre-check that decides whether the
file behind it becomes a canvas tab or is only shown as source.
"""

import io
import json
import pathlib

import numpy as np
import pandas as pd

from pyironflow.flow_widget import _looks_like_workflow_source
from pyironflow.gui_utilities import (
    MAX_LINKED_ROWS,
    _capture_rich_output,
    _dataframe_html_with_links,
)


FIXTURES = pathlib.Path(__file__).resolve().parents[1] / "fixtures" / "bench_workflows"


def _results_frame() -> pd.DataFrame:
    """A two-row stand-in for the benchmark results table, one row per arm."""
    return pd.DataFrame(
        {
            "arm": ["aiflow", "scratch"],
            "final_stage": ["complete", "complete"],
            "workflow_path": [
                "/runs/aiflow/h_barrier/workflow.py",
                "/runs/scratch/h_barrier/solution.py",
            ],
        }
    )


# --------------------------------------------------------------------------- #
#  Link rendering                                                              #
# --------------------------------------------------------------------------- #


def test_every_row_gets_a_link_labelled_with_its_artifact():
    part = _dataframe_html_with_links(_results_frame())

    assert part["mime_type"] == "text/html"
    html = part["data"]
    assert html.count("data-pf-workflow=") == 2
    assert 'data-pf-workflow="/runs/aiflow/h_barrier/workflow.py"' in html
    assert 'data-pf-workflow="/runs/scratch/h_barrier/solution.py"' in html
    # The label names the artifact, which is how the two arms tell themselves
    # apart at a glance.
    assert "↗ workflow.py" in html
    assert "↗ solution.py" in html


def test_link_column_comes_first_so_it_cannot_be_elided():
    html = _dataframe_html_with_links(_results_frame())["data"]

    headers = [h.strip() for h in pd.read_html(io.StringIO(html))[0].columns.tolist()]
    assert headers[1] == "workflow", headers  # [0] is the index column
    # The raw path stays available to copy.
    assert "workflow_path" in headers


def test_a_frame_without_a_path_column_keeps_the_plain_rendering():
    assert _dataframe_html_with_links(pd.DataFrame({"a": [1], "b": [2]})) is None


def test_a_non_dataframe_is_left_alone():
    assert _dataframe_html_with_links(42) is None
    assert _dataframe_html_with_links("/runs/aiflow/workflow.py") is None
    assert _dataframe_html_with_links(None) is None


def test_missing_paths_produce_no_anchor():
    df = pd.DataFrame({"arm": ["a", "b"], "workflow_path": ["", np.nan]})

    # Nothing to link → the caller falls back to the plain HTML table.
    assert _dataframe_html_with_links(df) is None


def test_a_partially_filled_column_links_only_the_rows_that_have_a_path():
    df = pd.DataFrame(
        {
            "arm": ["ok", "crashed"],
            "workflow_path": ["/runs/a/workflow.py", None],
        }
    )

    html = _dataframe_html_with_links(df)["data"]
    assert html.count("data-pf-workflow=") == 1


def test_a_large_frame_is_not_linked():
    df = pd.DataFrame(
        {"workflow_path": [f"/runs/{i}/workflow.py" for i in range(MAX_LINKED_ROWS + 1)]}
    )

    assert _dataframe_html_with_links(df) is None


def test_markup_in_a_cell_cannot_break_out():
    # to_html(escape=False) is needed for the anchors, so every other cell,
    # header and index label has to be escaped by hand.
    df = pd.DataFrame(
        {
            "<b>col</b>": ["<i>value</i>"],
            "workflow_path": ['/runs/a"><script>alert(1)</script>/workflow.py'],
        },
        index=["<em>row</em>"],
    )

    html = _dataframe_html_with_links(df)["data"]
    assert "<script>" not in html
    assert "<i>" not in html
    assert "<b>col</b>" not in html
    assert "<em>row</em>" not in html
    assert "&quot;&gt;&lt;script&gt;" in html
    # The anchor itself survives.
    assert html.count("data-pf-workflow=") == 1


def test_capture_rich_output_serves_the_linked_table():
    parts, result = _capture_rich_output(lambda: _results_frame())

    assert len(parts) == 1
    assert parts[0]["mime_type"] == "text/html"
    assert "data-pf-workflow=" in parts[0]["data"]
    assert isinstance(result, pd.DataFrame)


def test_capture_rich_output_still_uses_repr_html_for_a_plain_frame():
    parts, _ = _capture_rich_output(lambda: pd.DataFrame({"a": [1]}))

    assert len(parts) == 1
    assert parts[0]["mime_type"] == "text/html"
    assert "data-pf-workflow=" not in parts[0]["data"]


# --------------------------------------------------------------------------- #
#  Deciding what a click should do                                             #
# --------------------------------------------------------------------------- #


def test_an_aiflow_workflow_is_recognised_as_a_graph():
    source = (FIXTURES / "implausible.py").read_text()

    assert _looks_like_workflow_source(source) is True


def test_a_from_scratch_solution_is_not_exec_material():
    source = (FIXTURES / "scratch_good.py").read_text()

    # No module-level wf/graph/workflow/g → show the source, never exec it.
    assert _looks_like_workflow_source(source) is False


def test_unparsable_source_is_not_mistaken_for_a_workflow():
    assert _looks_like_workflow_source("wf = Workflow('x'") is False


def test_an_annotated_assignment_still_counts():
    assert _looks_like_workflow_source("wf: object = make()") is True


# --------------------------------------------------------------------------- #
#  The command behind the link                                                 #
# --------------------------------------------------------------------------- #


def _widget(tmp_path):
    """A tab-less widget: with no parent GUI it opens graphs in place."""
    from pyironflow.flow_widget import PyironFlowWidget
    from pyironflow.reactflow import ReactFlowWidget

    return PyironFlowWidget(
        workflow_path=str(tmp_path),
        nodes_path="pyiron_nodes",
        flow_widget=ReactFlowWidget(),
    )


def _log(widget):
    return [
        (e["level"], e["message"])
        for e in json.loads(widget.flow_widget.log_data or "[]")
    ]


def test_clicking_a_workflow_link_opens_the_graph(tmp_path):
    widget = _widget(tmp_path)

    widget.dispatch_command("open_workflow_file", str(FIXTURES / "implausible.py"))

    assert widget.graph.label == "bench_implausible"
    assert "barrier_eV" in widget.graph.nodes


def test_clicking_a_scratch_link_shows_the_source(tmp_path):
    widget = _widget(tmp_path)

    widget.dispatch_command("open_workflow_file", str(FIXTURES / "scratch_good.py"))

    parts = json.loads(widget.flow_widget.output_mime)
    assert [p["mime_type"] for p in parts] == ["text/plain"]
    assert parts[0]["metadata"]["editor_mode"] == "node"
    assert parts[0]["metadata"]["locked_path"] is True
    assert "def main" in parts[0]["data"]
    # The graph is left alone — a solution.py is never exec'd into the canvas.
    assert not widget.graph.nodes


def test_a_missing_file_is_reported_not_raised(tmp_path):
    widget = _widget(tmp_path)

    widget.dispatch_command("open_workflow_file", str(tmp_path / "nope.py"))

    assert any(
        level == "error" and "not a .py file" in message
        for level, message in _log(widget)
    )


def test_a_broken_workflow_falls_back_to_its_source(tmp_path):
    # Looks like a workflow (assigns `wf`) but blows up on exec — the click
    # still has to show something.
    broken = tmp_path / "broken.py"
    broken.write_text("wf = 1 / 0\n")
    widget = _widget(tmp_path)

    widget.dispatch_command("open_workflow_file", str(broken))

    parts = json.loads(widget.flow_widget.output_mime)
    assert parts[0]["data"] == "wf = 1 / 0\n"
    assert any(level == "warning" for level, _ in _log(widget))
