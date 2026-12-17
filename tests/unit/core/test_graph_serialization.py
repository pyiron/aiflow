import copy
import json
import math
import os
import subprocess
import sys
import warnings
from pathlib import Path

import pytest

import aiflow
from aiflow.core import Workflow, as_function_node, get_hash, group_node
from aiflow.core.edge import Edge
from aiflow.core.graph import Graph
from aiflow.core.graph_format import (
    FORMAT_VERSION,
    graph_from_dict,
    graph_to_dict,
    group_to_dict,
    omitted_ports,
    upgrade,
)
from aiflow.core.node import GroupNode, Node
from aiflow.core.values import UnsavableValue
from fixtures.nodes import (
    Add,
    AddGroup,
    CombineGroup,
    Echo,
    EchoGroup,
    JoinValues,
    NestedEchoGroup,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _parent_label(node) -> str | None:
    """
    Return the effective parent label regardless of whether ``node.parent``
    is stored as a string or as a GroupNode object reference.
    """
    p = node.parent
    if p is None:
        return None
    if isinstance(p, str):
        return p
    if hasattr(p, "label"):
        return p.label
    return None


def _all_edges(graph: Graph) -> set[tuple]:
    """
    Recursively collect every edge in the graph and all subgraphs as
    ``(source, sourceHandle, target, targetHandle)`` tuples.
    """
    result = set()
    for e in graph.edges:
        result.add((e.source, e.sourceHandle, e.target, e.targetHandle))
    for node in graph.nodes.values():
        if isinstance(node, GroupNode):
            result |= _all_edges(node.subgraph)
    return result


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


def test_serialization_nested_groups():
    """
    Verify that a graph with a grouped-then-expanded GroupNode is valid
    before serialisation.

    After ``group_nodes(["bulk", "repeat_1"])`` followed by
    ``expand(group1.label)``:
    * ``group1`` is still present in the top-level graph (expand is a
      visual operation that sets ``group1.expanded = True`` without
      dissolving the group).
    * ``bulk`` and ``repeat_1`` are children of ``group1`` — they live
      inside ``group1.subgraph.nodes``, NOT in the top-level dict.
    * Their ``parent`` resolves to ``group1``'s label (or the object
      itself — we use ``_parent_label`` to normalise).
    """
    g = Graph()
    plot = Node("plot")
    plot.add_input("structure")
    bulk = Node("bulk")
    bulk.add_output("output")
    repeat_1 = Node("repeat_1")
    repeat_1.add_input("input")
    repeat_1.add_output("output")
    repeat_2 = Node("repeat_2")
    repeat_2.add_input("input")
    repeat_2.add_output("structure")

    g.add_node(plot)
    g.add_node(bulk)
    g.add_node(repeat_1)
    g.add_node(repeat_2)

    g.add_edge(Edge("repeat_2", "structure", "plot", "structure"))
    g.add_edge(Edge("bulk", "output", "repeat_1", "input"))
    g.add_edge(Edge("repeat_1", "output", "repeat_2", "input"))

    # First level grouping: group bulk and repeat_1.
    group1 = g.group_nodes(["bulk", "repeat_1"])
    # Expand is a visual operation — group1 stays in the top-level dict.
    g.expand(group1.label)

    assert isinstance(group1, GroupNode)

    # Under single-residency bulk and repeat_1 are inside the subgraph.
    # Their parent resolves to group1's label.
    assert _parent_label(bulk) == group1.label
    assert _parent_label(repeat_1) == group1.label

    # Top-level nodes have no parent.
    assert _parent_label(repeat_2) is None
    assert _parent_label(plot) is None

    valid, errors = g.validate()
    assert valid, errors


def test_save_and_load(tmp_path):
    """
    Test that ``Graph.save`` / ``Graph.load`` round-trips the graph
    faithfully under the single-residency model.

    Graph structure after all operations
    -------------------------------------
    Step 1 — initial edges (all top-level):
        bulk.output       → repeat_1.input
        repeat_1.output   → repeat_2.input
        repeat_2.structure → plot.structure

    Step 2 — group_nodes(["bulk", "repeat_1"]) → group1:
        group1.subgraph edges : bulk.output → repeat_1.input
        top-level edges:
            group1.output     → repeat_2.input   (rewired; handle = "output")
            repeat_2.structure → plot.structure   (unchanged)

    Step 3 — g.expand(group1.label):
        Visual-only operation (expanded=True); structure unchanged.

    Step 4 — group_nodes([group1.label, repeat_2.label]) → group2:
        group2.subgraph edges : group1.output → repeat_2.input  (was top-level)
        group1.subgraph edges : bulk.output   → repeat_1.input  (unchanged)
        top-level edges:
            group2.structure → plot.structure   (rewired; handle = "structure")

    Top-level nodes : plot, group2
    group2.subgraph : group1, repeat_2
    group1.subgraph : bulk, repeat_1
    """
    # ------------------------------------------------------------------
    # Build the original graph
    # ------------------------------------------------------------------
    g = Graph()
    plot = Node("plot")
    plot.add_input("structure")
    bulk = Node("bulk")
    bulk.add_output("output")
    repeat_1 = Node("repeat_1")
    repeat_1.add_input("input")
    repeat_1.add_output("output")
    repeat_2 = Node("repeat_2")
    repeat_2.add_input("input")
    repeat_2.add_output("structure")

    g.add_node(plot)
    g.add_node(bulk)
    g.add_node(repeat_1)
    g.add_node(repeat_2)

    g.add_edge(Edge("repeat_2", "structure", "plot", "structure"))
    g.add_edge(Edge("bulk", "output", "repeat_1", "input"))
    g.add_edge(Edge("repeat_1", "output", "repeat_2", "input"))

    group1 = g.group_nodes(["bulk", "repeat_1"])
    # After grouping, record the actual boundary port name used for the
    # repeat_1.output → repeat_2.input cross-boundary edge.
    # The preferred name is "output" (no collision) so handle = "output".
    group1_output_handle = "output"

    g.expand(group1.label)

    group2 = g.group_nodes([group1.label, repeat_2.label])
    # After grouping group1+repeat_2, the repeat_2.structure → plot.structure
    # edge is rewired through group2's boundary.
    # The preferred name is "structure" (no collision) so handle = "structure".
    group2_output_handle = "structure"

    # Capture labels before save (they do not change).
    group1_label = group1.label
    group2_label = group2.label

    # ------------------------------------------------------------------
    # Verify pre-save edge structure
    # ------------------------------------------------------------------
    all_edges_before = _all_edges(g)

    # Internal to group1.subgraph
    assert ("bulk", "output", "repeat_1", "input") in all_edges_before, (
        f"Expected bulk→repeat_1 internal edge. All edges: {all_edges_before}"
    )
    # Internal to group2.subgraph
    assert (
        group1_label,
        group1_output_handle,
        "repeat_2",
        "input",
    ) in all_edges_before, (
        f"Expected group1→repeat_2 internal edge. All edges: {all_edges_before}"
    )
    # Top-level
    assert (
        group2_label,
        group2_output_handle,
        "plot",
        "structure",
    ) in all_edges_before, (
        f"Expected group2→plot top-level edge. All edges: {all_edges_before}"
    )

    # ------------------------------------------------------------------
    # Save and reload
    # ------------------------------------------------------------------
    save_path = tmp_path / "graph.json"
    g.save(str(save_path))
    loaded_g = Graph.load(str(save_path))

    # ------------------------------------------------------------------
    # Top-level node labels (single-residency: only parentless nodes)
    # ------------------------------------------------------------------
    expected_top_level = {plot.label, group2_label}
    assert set(loaded_g.nodes.keys()) == expected_top_level, (
        f"Top-level nodes mismatch.\n"
        f"  expected : {expected_top_level}\n"
        f"  got      : {set(loaded_g.nodes.keys())}"
    )

    # ------------------------------------------------------------------
    # Verify full hierarchy is reachable via subgraphs
    # ------------------------------------------------------------------
    loaded_group2 = loaded_g.nodes[group2_label]
    assert isinstance(loaded_group2, GroupNode), (
        f"Expected GroupNode for '{group2_label}', got {type(loaded_group2)}"
    )

    assert group1_label in loaded_group2.subgraph.nodes, (
        f"'{group1_label}' not found in {group2_label}.subgraph.nodes; "
        f"found: {list(loaded_group2.subgraph.nodes.keys())}"
    )
    assert repeat_2.label in loaded_group2.subgraph.nodes, (
        f"'{repeat_2.label}' not found in {group2_label}.subgraph.nodes; "
        f"found: {list(loaded_group2.subgraph.nodes.keys())}"
    )

    loaded_group1 = loaded_group2.subgraph.nodes[group1_label]
    assert isinstance(loaded_group1, GroupNode), (
        f"Expected GroupNode for '{group1_label}', got {type(loaded_group1)}"
    )

    assert bulk.label in loaded_group1.subgraph.nodes, (
        f"'{bulk.label}' not found in {group1_label}.subgraph.nodes; "
        f"found: {list(loaded_group1.subgraph.nodes.keys())}"
    )
    assert repeat_1.label in loaded_group1.subgraph.nodes, (
        f"'{repeat_1.label}' not found in {group1_label}.subgraph.nodes; "
        f"found: {list(loaded_group1.subgraph.nodes.keys())}"
    )

    # ------------------------------------------------------------------
    # Parent relationships (normalised via _parent_label)
    # ------------------------------------------------------------------
    loaded_bulk = loaded_group1.subgraph.nodes[bulk.label]
    loaded_repeat1 = loaded_group1.subgraph.nodes[repeat_1.label]
    loaded_repeat2 = loaded_group2.subgraph.nodes[repeat_2.label]
    loaded_plot = loaded_g.nodes[plot.label]

    assert _parent_label(loaded_bulk) == group1_label, (
        f"bulk.parent: expected '{group1_label}', got '{_parent_label(loaded_bulk)}'"
    )
    assert _parent_label(loaded_repeat1) == group1_label, (
        f"repeat_1.parent: expected '{group1_label}', "
        f"got '{_parent_label(loaded_repeat1)}'"
    )
    assert _parent_label(loaded_group1) == group2_label, (
        f"group1.parent: expected '{group2_label}', "
        f"got '{_parent_label(loaded_group1)}'"
    )
    assert _parent_label(loaded_repeat2) == group2_label, (
        f"repeat_2.parent: expected '{group2_label}', "
        f"got '{_parent_label(loaded_repeat2)}'"
    )
    assert _parent_label(loaded_plot) is None, (
        f"plot.parent: expected None, got '{_parent_label(loaded_plot)}'"
    )
    assert _parent_label(loaded_group2) is None, (
        f"group2.parent: expected None, got '{_parent_label(loaded_group2)}'"
    )

    # ------------------------------------------------------------------
    # Edge structure after load must match pre-save structure exactly
    # ------------------------------------------------------------------
    all_edges_after = _all_edges(loaded_g)

    # Internal to group1.subgraph
    assert ("bulk", "output", "repeat_1", "input") in all_edges_after, (
        f"Missing bulk→repeat_1 internal edge.\nAll edges after load: {all_edges_after}"
    )
    # Internal to group2.subgraph
    assert (
        group1_label,
        group1_output_handle,
        "repeat_2",
        "input",
    ) in all_edges_after, (
        f"Missing group1→repeat_2 internal edge.\n"
        f"All edges after load: {all_edges_after}"
    )
    # Top-level
    assert (
        group2_label,
        group2_output_handle,
        "plot",
        "structure",
    ) in all_edges_after, (
        f"Missing group2→plot top-level edge.\nAll edges after load: {all_edges_after}"
    )

    # Total edge count must be preserved (3 logical edges at 3 levels).
    assert len(all_edges_after) == 3, (
        f"Expected 3 edges total across all levels, "
        f"got {len(all_edges_after)}:\n{all_edges_after}"
    )

    # ------------------------------------------------------------------
    # Graph validity
    # ------------------------------------------------------------------
    valid, errors = loaded_g.validate()
    assert valid, errors


# ---------------------------------------------------------------------------
# The save format: one writer, one reader, versioned, never silently lossy
# ---------------------------------------------------------------------------


def _plain():
    wf = Workflow("w")
    wf.a = Add(x=1.0, y=2.0)
    wf.b = Add(x=wf.a, y=3.0)
    return wf.graph


def _group():
    # A factory group: boundaries, aliases and factory metadata.
    wf = Workflow("w")
    wf.g = AddGroup(x=1.0, y=2.0)
    return wf.graph


def _nested():
    wf = Workflow("w")
    wf.g = NestedEchoGroup(k=2.0)
    return wf.graph


def _group_nodes():
    graph = Graph()
    node = Add(x=1.0, y=2.0)
    node.label = "N"
    graph.add_node(node)
    graph.group_nodes(["N"], group_name="G")
    return graph


def _port_list_node():
    wf = Workflow("w")
    wf.j = JoinValues(items={"x": 1, "y": 2})
    return wf.graph


def _port_list_group():
    wf = Workflow("w")
    wf.g = CombineGroup()
    return wf.graph


@group_node("echoed")
def UnlimitedEchoGroup(value: object = None, limit: float = float("inf")):
    wf = Workflow("inner")
    wf.echo = Echo(value=value, k=limit)
    return wf.echo


def _group_called_with_tagged_values():
    wf = Workflow("w")
    wf.g = UnlimitedEchoGroup(value=(Path("a"), 1.5))
    return wf.graph


SHAPES = {
    "plain": _plain,
    "group": _group,
    "nested": _nested,
    "group_nodes": _group_nodes,
    "port_list_node": _port_list_node,
    "port_list_group": _port_list_group,
    "tagged_group": _group_called_with_tagged_values,
}
GROUP_SHAPES = ["group", "nested", "group_nodes", "port_list_group", "tagged_group"]


def _hashes(graph):
    return {label: get_hash(node) for label, node in graph.nodes.items()}


def _entries(body):
    """Every node entry of a document, at every depth."""
    for entry in body["nodes"].values():
        yield entry
        if "subgraph" in entry:
            yield from _entries(entry["subgraph"])


@pytest.mark.parametrize("shape", SHAPES)
class TestSaveFormat:
    def test_round_trip_is_stable_and_keeps_hashes(self, shape):
        """Writing, reading and writing again gives the same document, and every
        node keeps its hash."""
        graph = SHAPES[shape]()
        doc = graph.to_dict()
        restored = Graph.from_dict(json.loads(json.dumps(doc)))
        assert restored.to_dict() == doc
        assert _hashes(restored) == _hashes(graph)

    def test_a_restored_graph_exports_the_same_code(self, shape, tmp_path):
        """Boundaries, aliases, factory metadata and port lists survive: the code
        generated from the restored graph is the original's."""
        graph = SHAPES[shape]()
        restored = Graph.from_dict(json.loads(json.dumps(graph.to_dict())))
        assert (
            restored.save_as_code(tmp_path / "r.py").read_text()
            == graph.save_as_code(tmp_path / "o.py").read_text()
        )

    def test_graph_file_round_trip(self, shape, tmp_path):
        """``Graph.save`` then ``Graph.load`` gives the same document."""
        graph = SHAPES[shape]()
        graph.save(tmp_path / "g.json")
        assert Graph.load(str(tmp_path / "g.json")).to_dict() == graph.to_dict()

    def test_document_is_json_native_versioned_and_nested(self, shape):
        """The document dumps with no converter, names its format, and writes a
        group nested: no parent labels, no flat group ports, its own edges."""
        doc = SHAPES[shape]().to_dict()
        assert json.loads(json.dumps(doc)) == doc
        assert doc["format"] == "aiflow.graph"
        assert isinstance(doc["version"], int)
        for entry in _entries(doc):
            assert "parent" not in entry
            assert "group_input_ports" not in entry
            assert "group_output_ports" not in entry
            assert not entry["type"].endswith("WorkflowGroup")
            if "subgraph" in entry:
                assert "edges" in entry["subgraph"]


@pytest.mark.parametrize("shape", GROUP_SHAPES)
class TestGroupSaveFormat:
    """A group is saved by itself too: the database stores it so."""

    def _groups(self, shape):
        return [n for n in SHAPES[shape]().nodes.values() if isinstance(n, GroupNode)]

    def test_round_trip_keeps_the_document_and_the_hash(self, shape):
        for node in self._groups(shape):
            doc = json.loads(json.dumps(node.to_dict(), allow_nan=False))
            restored = GroupNode.from_dict(doc)
            assert restored.to_dict() == doc
            assert get_hash(restored) == get_hash(node)


# One value, set where a user can set it; each placement runs the same graph.
def _set_top(value):
    wf = Workflow("w")
    wf.a = Echo()
    wf.a.inputs["value"].value = value
    return wf.graph


def _set_surface(value):
    wf = Workflow("w")
    wf.g = EchoGroup()
    wf.g.inputs["value"].value = value
    return wf.graph


def _set_inner(value):
    graph = Graph()
    node = Echo()
    node.label = "N"
    graph.add_node(node)
    group = graph.group_nodes(["N"], group_name="G")
    group.subgraph.nodes["N"].inputs["value"].value = value
    return graph


def _set_grouped(value):
    """Set before the node is grouped: grouping saves nothing, so it takes a
    value that saving refuses."""
    wf = Workflow("w")
    wf.n = Echo(value)
    wf.graph.group_nodes(["n"], group_name="G")
    return wf.graph


def _set_nested(value):
    wf = Workflow("w")
    wf.g = NestedEchoGroup()
    wf.g.subgraph.nodes["inner"].inputs["value"].value = value
    return wf.graph


PLACEMENTS = {
    "top": _set_top,
    "surface": _set_surface,
    "inner": _set_inner,
    "grouped": _set_grouped,
    "nested": _set_nested,
}


@pytest.mark.parametrize("place", PLACEMENTS)
@pytest.mark.parametrize("value", [[1, 2, 3], {"a": [1.5, None]}, (1, [2.5, (3,)])])
def test_containers_are_written(place, value):
    """Wherever they sit, the restored graph computes what the original does."""
    graph = PLACEMENTS[place](value)
    restored = Graph.from_dict(json.loads(json.dumps(graph.to_dict())))
    assert restored.run() == graph.run()


_PORT = {
    "top": "a.value",
    "surface": "g.value",
    "inner": "G/N.value",
    "grouped": "G.value",
    "nested": "g/inner.value",
}


@pytest.mark.parametrize("existing", [True, False], ids=["existing", "new"])
@pytest.mark.parametrize("save", ["save", "save_as_code"])
@pytest.mark.parametrize("place", PLACEMENTS)
def test_a_value_the_format_cannot_write_is_not_dropped_silently(
    place, save, existing, tmp_path
):
    """Saving, as JSON or as code, refuses a value that can't be saved, naming
    its port by the path of groups it sits in, before writing any file; a
    caller that asks for the document without it (the database) gets the
    omission listed."""
    graph = PLACEMENTS[place](object())
    target = tmp_path / "g"
    if existing:
        target.write_text("before")
    with pytest.raises(UnsavableValue) as refused:
        getattr(graph, save)(target)
    assert refused.value.where == _PORT[place]
    assert [p.name for p in tmp_path.iterdir()] == (["g"] if existing else [])
    if existing:
        assert target.read_text() == "before"

    doc = graph_to_dict(graph, on_unsavable="omit")
    assert json.loads(json.dumps(doc)) == doc
    assert _PORT[place] in omitted_ports(doc)
    Graph.from_dict(doc)  # still loads, with the input unset


@as_function_node("made")
def MakeObject(x: float = 0.0):
    made = object()
    return made


@group_node("made")
def MakeObjectGroup(x: float = 0.0):
    wf = Workflow("inner")
    wf.make = MakeObject(x=x)
    return wf.make


def test_a_workflow_is_saved_after_a_run_whatever_it_returned(tmp_path):
    """Results are not part of the document."""
    wf = Workflow("w")
    wf.g = MakeObjectGroup()
    wf.run()
    wf.graph.save(tmp_path / "g.json")
    assert type(Graph.load(tmp_path / "g.json").run()["g"]["made"]) is object


def test_a_run_context_value_is_not_part_of_the_document():
    """An executor or store object is neither saved nor a reason to refuse, on a
    node and on a group; a plain switch is saved."""
    wf = Workflow("w")
    wf.a = Add(x=1.0, store=object())
    wf.b = Add(x=1.0, store=True)
    wf.g = AddGroup(x=1.0, y=2.0, executor=object())
    doc = wf.graph.to_dict()
    assert "store" not in doc["nodes"]["a"]["inputs"]
    assert doc["nodes"]["b"]["inputs"]["store"] == {"value": True}
    assert omitted_ports(doc) == []


def test_a_group_fed_by_an_edge_is_saved():
    """The edge restores the argument the group was called with."""
    wf = Workflow("w")
    wf.a = Add(x=1.0, y=2.0)
    wf.g = AddGroup(x=wf.a, y=2.0)
    restored = Graph.from_dict(json.loads(json.dumps(wf.graph.to_dict())))
    assert restored.run() == wf.graph.run()
    assert _hashes(restored) == _hashes(wf.graph)


@as_function_node("y", isolate=True)
def IsolatedByItsAuthor(x: float = 0.0) -> float:
    return x


def test_an_entry_records_what_its_type_does_not_say():
    """``isolate`` only where it differs from the class, ``source`` only for a
    node no import reaches, and the output labels always."""
    wf = Workflow("w")
    wf.plain = Add()
    wf.switched_on = Add()
    wf.switched_on.isolate = True
    wf.author = IsolatedByItsAuthor()
    wf.switched_off = IsolatedByItsAuthor()
    wf.switched_off.isolate = False
    nodes = wf.graph.to_dict()["nodes"]
    assert {k: e["isolate"] for k, e in nodes.items() if "isolate" in e} == {
        "switched_on": True,
        "switched_off": False,
    }
    assert not any("source" in entry for entry in nodes.values())
    assert nodes["plain"]["outputs"] == ["result"]
    assert nodes["author"]["outputs"] == ["y"]


@pytest.mark.parametrize("data", [{"$aiflow": "tuple"}, {"$aiflow": "no such kind"}])
def test_a_malformed_saved_value_is_refused_by_name(data):
    """By the path of groups it sits in, as saving names it."""
    doc = _plain().to_dict()
    doc["nodes"]["a"]["inputs"]["x"]["value"] = data
    with pytest.raises(ValueError, match="a.x"):
        Graph.from_dict(doc)
    doc = _nested().to_dict()
    inner = doc["nodes"]["g"]["subgraph"]["nodes"]["inner"]
    inner["input_ports"]["k"]["value"] = data
    with pytest.raises(ValueError, match="g/inner.k"):
        Graph.from_dict(doc)


def test_a_node_type_that_cannot_be_imported_loads_as_a_placeholder_and_warns():
    """The graph still opens, and says which type it could not import."""
    doc = _plain().to_dict()
    doc["nodes"]["a"]["type"] = "no_such_module.Gone"
    with pytest.warns(UserWarning, match="no_such_module.Gone"):
        restored = Graph.from_dict(doc)
    assert type(restored.nodes["a"]) is Node


# The ways to define a node in a script, whose nodes no import can reach, but
# a dataclass node made by calling its decorator (as_out_dataclass_node(Cls)).
_SCRIPT = """
import sys
from dataclasses import dataclass
from functools import lru_cache
from math import pi, sqrt as root

import numpy as np
from numpy import sum

from aiflow.core import Workflow, as_function_node, as_inp_dataclass_node
from aiflow.core import group_node
from aiflow.core.stdlib.utilities import ListOf


@as_function_node
def Norm(x: np.ndarray):
    norm = root(np.sum(x**2))
    return norm


def _two(x: float = 1.0):
    return x, root(x)


Two = as_function_node(["same", "rooted"])(_two)
Two.__name__ = "_two"


@as_function_node("area")
@lru_cache
def Area(r: float = 1.0):
    return pi * r**2


@as_function_node("total")
def Total(x: np.ndarray):
    return sum(x)  # numpy's, not the builtin


def _local():
    from math import floor as down

    @as_function_node("floor")
    def Floor(x: float = 1.0):
        return down(x)

    return Floor


@as_inp_dataclass_node
@dataclass
class Settings:
    scale: float = np.pi
    name: str = "s"


@group_node("items")
def Collect(a: float = 1.0):
    inner = Workflow("inner")
    inner.norm = Norm(x=np.array([3.0, 4.0]))
    inner.items = ListOf(items={"a": a, "norm": inner.norm})
    return inner.items


wf = Workflow("script")
wf.norm = Norm(x=np.array([6.0, 8.0]))
wf.two = Two(x=4.0)
wf.area = Area(r=2.0)
wf.total = Total(x=np.ones((2, 2)))
wf.floor = _local()(x=2.5)
wf.settings = Settings(scale=2.0)
wf.collect = Collect(a=7.0)
wf.graph.save(sys.argv[1])
"""


@pytest.mark.slow
def test_nodes_defined_in_a_script_load_in_another_process(tmp_path):
    """Their definitions travel with the workflow and stand on their own: they
    load without a warning, run, and save to the same document again."""
    script, saved = tmp_path / "script.py", tmp_path / "graph.json"
    script.write_text(_SCRIPT)
    src = Path(aiflow.__file__).parents[1]
    subprocess.run(
        [sys.executable, str(script), str(saved)],
        check=True,
        env={**os.environ, "PYTHONPATH": str(src)},
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        graph = Graph.load(saved)
    assert graph.to_dict() == json.loads(saved.read_text())
    results = graph.run()
    assert results["norm"] == {"norm": 10.0}
    assert results["two"] == {"same": 4.0, "rooted": 2.0}
    assert results["total"] == {"total": 4.0}
    assert results["floor"] == {"floor": 2}
    assert results["area"] == {"area": 4 * math.pi}
    assert results["settings"]["output"].scale == 2.0
    assert list(results["collect"]["items"]) == [7.0, 5.0]

    # The group's factory stands on its own too, but for the script's own nodes.
    namespace = {"Norm": type(graph.nodes["norm"])}
    exec(graph.to_dict()["nodes"]["collect"]["factory_source"], namespace)
    assert list(namespace["Collect"](a=1.0).run()) == [1.0, 5.0]


def test_a_rebuilt_node_keeps_the_definition_it_was_saved_with(monkeypatch, tmp_path):
    """Also where the running script defines another class of the same name."""
    script = tmp_path / "script.py"
    script.write_text("class Settings:\n    other: int = 0\n")
    monkeypatch.setattr(sys.modules["__main__"], "__file__", str(script), raising=False)
    source = (
        "from dataclasses import dataclass\n"
        "from aiflow.core import as_inp_dataclass_node\n"
        "@as_inp_dataclass_node\n@dataclass\nclass Settings:\n    a: float = 1.0"
    )
    doc = _plain().to_dict()
    entry = {"type": "__main__.Settings", "label": "s", "inputs": {}, "source": source}
    doc.update(nodes={"s": entry}, edges=[])
    assert Graph.from_dict(doc).to_dict()["nodes"]["s"]["source"] == source


_OFFSET = 3


def _shifted(x: float = 0.0):
    return x + _OFFSET


def _shifted_by_local():
    _OFFSET = 3

    def _shifted(x: float = 0.0):
        return x + _OFFSET

    return _shifted


@pytest.mark.parametrize("func", [_shifted, _shifted_by_local()])
def test_saving_warns_about_a_name_the_definition_cannot_take_along(func):
    Shifted = as_function_node("y")(func)
    wf = Workflow("w")
    wf.a = Shifted()
    # As if defined in a script; a test module can be imported, so isn't local.
    wf.a._module_path = "__main__._shifted"
    with pytest.warns(UserWarning, match="'a'.*_OFFSET"):
        wf.graph.to_dict()


def test_a_definition_that_does_not_run_loads_as_a_placeholder_and_warns():
    doc = _plain().to_dict()
    doc["nodes"]["a"].update(type="__main__.Gone", source="import no_such_module")
    with pytest.warns(UserWarning, match="no_such_module"):
        restored = Graph.from_dict(doc)
    assert type(restored.nodes["a"]) is Node


# ---------------------------------------------------------------------------
# Saved files keep loading
# ---------------------------------------------------------------------------

V1_DOCUMENTS = Path(__file__).parent / "data" / "graph_documents_v1"
_LOADERS = {"aiflow.graph": Graph.from_dict, "aiflow.group": GroupNode.from_dict}


def _loaded_nodes(pairs, prefix=""):
    """Every ``(label path, node entry, loaded node)``, recursing into groups,
    from ``(entry, node)`` pairs."""
    for entry, node in pairs:
        yield prefix + entry["label"], entry, node
        if "subgraph" in entry:
            yield from _loaded_nodes(
                [
                    (e, node.subgraph.nodes[k])
                    for k, e in entry["subgraph"]["nodes"].items()
                ],
                f"{prefix}{entry['label']}/",
            )


# What each document computes today; port_lists.json is left out because its
# group has unset inputs and doesn't run.
_V1_RESULTS = {
    "chain": {"add": {"result": 7.0}, "mul": {"result": 14.0}},
    "force_module_reload": {"add": {"result": 3.0}},
    "group_document": 3.0,
    "isolate": {"add": {"result": 3.0}},
    "nested_groups": {
        "muladd": {"product": 6.0, "total": 6.0},
        "nested": {"echoed": None},
        "tail": {"result": 7.0},
    },
    "node_port": {
        "calc": {"result": "NotData"},
        "group": {"results": [1.0, 2.0, 3.0]},
    },
    "omitted": {"echo": {"echoed": None}},
}
_V1_PATHS = pytest.mark.parametrize(
    "path", sorted(V1_DOCUMENTS.glob("*.json")), ids=lambda p: p.stem
)


def _edges(edges):
    return sorted(
        (e["source"], e["sourceHandle"], e["target"], e["targetHandle"]) for e in edges
    )


@_V1_PATHS
def test_a_saved_version_1_document_loads(path):
    """A file saved by an earlier aiflow loads without a warning as the workflow
    it saved: at every depth the same nodes (not placeholders), input values and
    edges, and it computes what it computed then."""
    doc = json.loads(path.read_text(encoding="utf-8"))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        loaded = _LOADERS[doc["format"]](doc)
    if doc["format"] == "aiflow.group":
        pairs = [(doc, loaded)]
    else:
        pairs = [(e, loaded.nodes[k]) for k, e in doc["nodes"].items()]
        assert _edges(e.asdict() for e in loaded.edges) == _edges(doc["edges"])
    for where, entry, node in _loaded_nodes(pairs):
        assert type(node) is not Node, where
        assert node.label == entry["label"], where
        saved = {**entry.get("inputs", {}), **entry.get("input_ports", {})}
        for port, data in saved.items():
            if data.get("type") == "Node":
                assert node.inputs[port].type is Node, (where, port)
            if node.inputs[port].connected:  # the edge, compared above and below
                continue
            value = node.inputs[port].value
            if "portlist" in data:  # a port-list declaration, not a value
                assert value.to_dict() == data["portlist"], (where, port)
                continue
            assert type(value) is type(data["value"]), (where, port)
            assert value == data["value"], (where, port)
        if "subgraph" in entry:
            loaded_edges = _edges(e.asdict() for e in node.subgraph.edges)
            assert loaded_edges == _edges(entry["subgraph"]["edges"]), where
    if path.stem in _V1_RESULTS:
        assert loaded.run() == _V1_RESULTS[path.stem]


def _without_what_version_1_lacks(doc):
    """*doc* without the fields version 1 doesn't record, and without the list of
    omitted values: the loaded graph no longer has those."""
    if isinstance(doc, dict):
        is_node = "type" in doc and "label" in doc
        lacks = {"outputs", "isolate", "source", "omitted"} if is_node else set()
        return {
            k: _without_what_version_1_lacks(v)
            for k, v in doc.items()
            if k not in lacks
        }
    return doc


# What loading fills in where a document leaves it open: the default of a value
# that was omitted, the state of a port beside an edge, and the class behind a
# type that version 1 wrote as its annotation's text.
_CALCULATOR = ("nodes", "group", "input_ports", "calculator")
_FILLED_IN_ON_LOAD = {
    "omitted": [("nodes", "echo", "inputs", "value")],
    "node_port": [
        (*_CALCULATOR, "ready"),
        (*_CALCULATOR, "value"),
        ("nodes", "group", "input_ports", "x_values", "type"),
    ],
}


def _without(doc, paths):
    doc = copy.deepcopy(doc)
    for *parents, key in paths:
        place = doc
        for parent in parents:
            place = place[parent]
        place.pop(key, None)
    return doc


@_V1_PATHS
def test_an_upgraded_document_is_the_one_the_loaded_graph_writes(path):
    doc = json.loads(path.read_text(encoding="utf-8"))
    before = copy.deepcopy(doc)
    upgraded = upgrade(doc)
    assert doc == before
    assert upgraded["version"] == FORMAT_VERSION
    write = group_to_dict if doc["format"] == "aiflow.group" else graph_to_dict
    written = write(_LOADERS[doc["format"]](doc))
    filled_in = _FILLED_IN_ON_LOAD.get(path.stem, [])
    assert _without(_without_what_version_1_lacks(written), filled_in) == _without(
        _without_what_version_1_lacks(upgraded), filled_in
    )


def test_upgrade_keeps_version_1_values_and_imports_no_node():
    """Version 1 wrote values as plain JSON, so nothing in them is a tag, and
    ``inf`` as a number: on a node, in every field of a group that holds values,
    and on a node inside the group."""
    values = {"x": {"$aiflow": "tuple", "items": []}, "y": [float("inf")]}
    leaf = {
        "type": "no_such_module.Gone",
        "label": "n",
        "inputs": {k: {"value": v} for k, v in values.items()},
    }
    group = _group().to_dict()["nodes"]["g"]
    template = next(iter(group["input_ports"].values()))
    group["input_ports"] = {
        k: {**template, "label": k, "value": v, "default": v} for k, v in values.items()
    }
    group["output_ports"] = copy.deepcopy(group["input_ports"])
    group["factory_inputs"] = group["factory_defaults"] = values
    group["subgraph"] = {**group["subgraph"], "nodes": {"n": leaf}, "edges": []}
    doc = {
        "format": "aiflow.graph",
        "version": 1,
        "label": "w",
        "nodes": {"n": leaf, "g": group},
        "edges": [],
    }
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        upgraded = upgrade(doc)
    json.dumps(upgraded, allow_nan=False)
    with pytest.warns(UserWarning, match="no_such_module"):
        nodes = graph_from_dict(upgraded).nodes
    g = nodes["g"]
    for node in (nodes["n"], g, g.subgraph.nodes["n"]):
        assert {k: node.inputs[k].value for k in values} == values
    assert {k: g.inputs[k].default for k in values} == values
    assert {k: g.outputs[k].value for k in values} == values
    assert g._factory_inputs == g._factory_defaults == values


def test_upgrade_returns_a_current_document_as_it_is():
    doc = _nested().to_dict()
    assert upgrade(doc) == doc


@pytest.mark.parametrize("read", [upgrade, Graph.from_dict, GroupNode.from_dict])
@pytest.mark.parametrize(
    "version, message",
    [
        (FORMAT_VERSION + 1, "newer aiflow"),
        (0, "version is 0.*\\.py"),
        ("2", "version is '2'"),
        (None, "version is None"),
        (..., "version is None"),  # no version at all
        (True, "version is True"),
        (1.0, "version is 1.0"),
        ([1], "version is \\[1\\]"),
    ],
)
def test_a_document_of_an_unknown_version_is_refused(read, version, message):
    graph = _group()
    saved = graph.nodes["g"] if read == GroupNode.from_dict else graph
    doc = {**saved.to_dict(), "version": version}
    if version is ...:
        del doc["version"]
    with pytest.raises(ValueError, match=message):
        read(doc)


@pytest.mark.parametrize("read", [Graph.from_dict, GroupNode.from_dict])
def test_a_document_of_another_format_is_refused(read):
    graph = _group()
    other = graph if read == GroupNode.from_dict else graph.nodes["g"]
    for doc in (other.to_dict(), {}, []):
        with pytest.raises(ValueError, match="not an aiflow"):
            read(doc)
