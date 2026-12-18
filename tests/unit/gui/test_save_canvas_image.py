"""The GUI's SVG/PNG buttons draw the workflow as ``wf.draw()`` does, into
``<workflow name>.<format>`` in the kernel's working directory."""

import json
import shutil
import sys
from pathlib import Path

import pytest

needs_graphviz = pytest.mark.skipif(
    not (shutil.which("dot") or (Path(sys.executable).parent / "dot").exists()),
    reason="needs the Graphviz program dot",
)


@pytest.fixture
def widget(chain_widget, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    return chain_widget


def log_messages(widget) -> list[str]:
    return [e["message"] for e in json.loads(widget.flow_widget.log_data or "[]")]


@needs_graphviz
def test_the_png_button_writes_the_workflow_png_here(widget, tmp_path):
    widget._dispatch_command("drawWorkflow", "png")
    assert (tmp_path / "chain.png").read_bytes().startswith(b"\x89PNG")
    assert any(str(tmp_path / "chain.png") in m for m in log_messages(widget))


@needs_graphviz
def test_the_svg_button_writes_what_draw_writes(widget, tmp_path):
    widget._dispatch_command("drawWorkflow", "svg")
    widget.graph.draw(tmp_path / "by_hand.svg")
    assert (tmp_path / "chain.svg").read_text() == (
        tmp_path / "by_hand.svg"
    ).read_text()


def test_an_unknown_format_is_refused_and_logged(widget, tmp_path):
    widget._dispatch_command("drawWorkflow", "gif")
    assert list(tmp_path.iterdir()) == []
    assert any("gif" in m for m in log_messages(widget))
