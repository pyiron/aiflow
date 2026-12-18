"""Drawing a workflow: what the picture shows, and the files it is written to."""

import re
import shutil
import sys
from pathlib import Path

import pytest

from aiflow.core import Workflow
from fixtures.nodes import Add, BroadcastGroup, Greet, MulAddGroup

needs_graphviz = pytest.mark.skipif(
    not (shutil.which("dot") or (Path(sys.executable).parent / "dot").exists()),
    reason="needs the Graphviz program dot",
)


@pytest.fixture(autouse=True)
def in_tmp_path(tmp_path, monkeypatch):
    """draw() writes into the current directory: keep it out of the checkout."""
    monkeypatch.chdir(tmp_path)


def svg(workflow, **options) -> str:
    return workflow.draw("drawn.svg", **options).read_text(encoding="utf-8")


def texts(drawing: str) -> list[str]:
    return re.findall(r"<text[^>]*>([^<]*)</text>", drawing)


def edge_count(drawing: str) -> int:
    return drawing.count('class="edge"')


@pytest.fixture
def wf():
    wf = Workflow("drawn")
    wf.first = Add(x=1.5, y=2.0)
    wf.group = MulAddGroup(x=wf.first, y=wf.first, z=4.0)
    wf.last = Add(x=wf.group.outputs.total, y=1.0)
    return wf


@needs_graphviz
@pytest.mark.parametrize(
    "detail, shown, hidden, edges",
    [
        ("names", {"first", "group", "last"}, {"x", "total", "z = 4.0"}, 2),
        ("connected", {"first", "x", "total"}, {"product", "z = 4.0"}, 3),
        ("full", {"x = 1.5", "x", "product", "total", "z = 4.0"}, {"z"}, 3),
    ],
)
def test_detail_sets_the_ports_a_node_shows(wf, detail, shown, hidden, edges):
    drawing = svg(wf, detail=detail)
    assert shown <= set(texts(drawing))
    assert not hidden & set(texts(drawing))
    assert edge_count(drawing) == edges


@needs_graphviz
@pytest.mark.parametrize("detail", ["names", "connected", "full"])
def test_expanding_a_group_draws_its_nodes(wf, detail):
    children = set(wf.group.subgraph.nodes)
    assert not children & set(texts(svg(wf, detail=detail)))
    assert children <= set(texts(svg(wf, detail=detail, expand_groups=True)))


@needs_graphviz
def test_an_expanded_group_input_reaches_every_child_it_feeds():
    wf = Workflow("fan_out")
    wf.source = Add()
    wf.group = BroadcastGroup(x=wf.source)
    inner = len(wf.group.subgraph.edges)
    # source -> the inputs box, and the box -> each of the two nodes x feeds
    assert edge_count(svg(wf, expand_groups=True)) == 1 + 2 + inner


@needs_graphviz
def test_labels_and_values_may_hold_markup():
    wf = Workflow("markup")
    wf.greet = Greet(name='<b>&"|{}')
    assert "name = &#39;&lt;b&gt;&amp;&quot;|{}&#39;" in texts(svg(wf, detail="full"))


@needs_graphviz
def test_the_path_suffix_sets_the_file_type(wf, tmp_path):
    written = wf.draw(tmp_path / "graph.svg")
    assert written == tmp_path / "graph.svg"
    assert written.read_text(encoding="utf-8").lstrip().startswith("<?xml")
    wf.draw(str(tmp_path / "graph.PNG"))
    assert (tmp_path / "graph.PNG").read_bytes().startswith(b"\x89PNG")


@needs_graphviz
def test_by_default_a_png_named_after_the_workflow_is_written_here(wf, tmp_path):
    written = wf.draw()
    assert written == tmp_path / "drawn.png"
    assert written.read_bytes().startswith(b"\x89PNG")
    # a path, not a picture: nothing is sent to the notebook's display
    assert not hasattr(written, "_repr_svg_")


@needs_graphviz
def test_a_relative_path_is_taken_from_the_current_directory(wf, tmp_path):
    assert wf.draw("pictures.svg") == tmp_path / "pictures.svg"


@needs_graphviz
def test_drawing_does_not_run_or_change_the_workflow(wf):
    before = wf.graph.to_dict()
    wf.draw(detail="full", expand_groups=True)
    assert wf.graph.to_dict() == before


@needs_graphviz
def test_an_empty_workflow_can_be_drawn():
    assert "<svg" in svg(Workflow("empty"))


@pytest.mark.parametrize("arguments", [{"path": "graph.txt"}, {"detail": "all"}])
def test_unknown_file_types_and_details_are_refused(wf, arguments):
    with pytest.raises(ValueError, match="txt|all"):
        wf.draw(**arguments)


def test_a_missing_graphviz_is_explained(wf, monkeypatch, tmp_path):
    monkeypatch.setenv("PATH", str(tmp_path))
    monkeypatch.setattr(sys, "executable", str(tmp_path / "python"))
    with pytest.raises(RuntimeError, match="Graphviz"):
        wf.draw()
