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

from aiflow.gui.flow_widget import _looks_like_workflow_source
from aiflow.gui.gui_utilities import (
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


def test_the_transcript_gets_its_own_link_column():
    df = _results_frame()
    df["reasoning_path"] = [
        "/runs/aiflow/h_barrier/reasoning.md",
        "/runs/scratch/h_barrier/reasoning.md",
    ]

    html = _dataframe_html_with_links(df)["data"]

    headers = [h.strip() for h in pd.read_html(io.StringIO(html))[0].columns.tolist()]
    # The artifact stays leftmost; the reasoning sits next to it.
    assert headers[1:3] == ["workflow", "reasoning"], headers
    assert html.count("data-pf-workflow=") == 4
    assert 'data-pf-workflow="/runs/aiflow/h_barrier/reasoning.md"' in html
    assert "↗ reasoning.md" in html


def test_a_frame_with_only_a_transcript_is_still_linked():
    df = pd.DataFrame(
        {"arm": ["aiflow"], "reasoning_path": ["/runs/aiflow/t/reasoning.md"]}
    )

    html = _dataframe_html_with_links(df)["data"]

    headers = [h.strip() for h in pd.read_html(io.StringIO(html))[0].columns.tolist()]
    assert headers[1] == "reasoning", headers


def test_an_empty_transcript_column_adds_no_column():
    df = _results_frame()
    df["reasoning_path"] = ["", None]  # save_chat was off

    html = _dataframe_html_with_links(df)["data"]

    headers = [h.strip() for h in pd.read_html(io.StringIO(html))[0].columns.tolist()]
    assert "reasoning" not in headers
    assert headers[1] == "workflow"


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
        {
            "workflow_path": [
                f"/runs/{i}/workflow.py" for i in range(MAX_LINKED_ROWS + 1)
            ]
        }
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
    from aiflow.gui.flow_widget import PyironFlowWidget
    from aiflow.gui.reactflow import ReactFlowWidget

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


def test_clicking_a_reasoning_link_shows_the_transcript(tmp_path):
    widget = _widget(tmp_path)
    transcript = tmp_path / "reasoning.md"
    transcript.write_text("Session started on sonnet.\n\nwiring two nodes\n")

    widget.dispatch_command("open_workflow_file", str(transcript))

    parts = json.loads(widget.flow_widget.output_mime)
    assert parts[0]["mime_type"] == "text/markdown"
    assert "wiring two nodes" in parts[0]["data"]
    # A transcript is not code — the canvas is left alone.
    assert not widget.graph.nodes


def test_a_missing_file_is_reported_not_raised(tmp_path):
    widget = _widget(tmp_path)

    widget.dispatch_command("open_workflow_file", str(tmp_path / "nope.py"))

    assert any(
        level == "error" and "not a file" in message for level, message in _log(widget)
    )


# --------------------------------------------------------------------------- #
#  Getting back out of a job file                                              #
# --------------------------------------------------------------------------- #


def _job_cache(tmp_path):
    """A cache directory holding one job with one file in its working dir."""
    node_hash = "a" * 32
    work = tmp_path / "cache" / node_hash
    work.mkdir(parents=True)
    (work / "lmp.in").write_text("units metal\n")
    (tmp_path / "cache" / f"{node_hash}_i.h5").write_bytes(b"x")
    return tmp_path / "cache", node_hash, work


def _output(widget):
    return json.loads(widget.flow_widget.output_mime)[0]["data"]


def test_a_job_file_offers_a_way_back_to_the_report(tmp_path):
    cache, node_hash, work = _job_cache(tmp_path)
    widget = _widget(tmp_path)
    widget._show_job_report(str(cache), node_hash, "Lammps")

    widget.dispatch_command("open_workflow_file", str(work / "lmp.in"))

    shown = _output(widget)
    assert "units metal" in shown
    # The link names the job and targets the working directory, so it needs no
    # state of its own.
    assert f'data-pf-open="{work}"' in shown
    assert "← back to Lammps" in shown


def test_the_way_back_lands_on_the_same_report(tmp_path):
    cache, node_hash, work = _job_cache(tmp_path)
    widget = _widget(tmp_path)
    widget._show_job_report(str(cache), node_hash, "Lammps")
    report = _output(widget)
    widget.dispatch_command("open_workflow_file", str(work / "lmp.in"))

    widget.dispatch_command("open_workflow_file", str(work))

    assert _output(widget) == report


def test_an_unrelated_file_is_never_sold_as_part_of_the_job(tmp_path):
    cache, node_hash, _ = _job_cache(tmp_path)
    elsewhere = tmp_path / "notes.txt"
    elsewhere.write_text("nothing to do with a job\n")
    widget = _widget(tmp_path)
    widget._show_job_report(str(cache), node_hash, "Lammps")

    widget.dispatch_command("open_workflow_file", str(elsewhere))

    shown = _output(widget)
    # A file outside the job must not claim to lead back into it, and the link
    # must not be named after the file being opened either — it names its
    # destination, which is whatever Output held before.
    assert "back to Lammps" not in shown
    assert "back to notes" not in shown
    assert "← back to results" in shown


def test_a_directory_that_is_not_the_job_is_still_an_error(tmp_path):
    plain = tmp_path / "somedir"
    plain.mkdir()
    widget = _widget(tmp_path)

    widget.dispatch_command("open_workflow_file", str(plain))

    assert any(
        level == "error" and "not a file" in message for level, message in _log(widget)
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
