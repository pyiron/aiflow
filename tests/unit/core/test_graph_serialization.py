import json

import numpy as np
import pytest

from aiflow.core import Workflow, get_hash
from aiflow.core.edge import Edge
from aiflow.core.graph import Graph
from aiflow.core.node import GroupNode, Node
from fixtures.nodes import Add, AddGroup, Echo, NestedEchoGroup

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


SHAPES = {
    "plain": _plain,
    "group": _group,
    "nested": _nested,
    "group_nodes": _group_nodes,
}


def _hashes(graph):
    return {label: get_hash(node) for label, node in graph.nodes.items()}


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

    def test_document_is_json_native_and_versioned(self, shape):
        """The document dumps with no converter and says which format it is."""
        doc = SHAPES[shape]().to_dict()
        assert json.loads(json.dumps(doc)) == doc
        assert doc["format"] == "aiflow.graph"
        assert isinstance(doc["version"], int)

    def test_a_document_of_another_version_is_refused(self, shape):
        """An unsupported or missing version raises and names it, never loads."""
        doc = SHAPES[shape]().to_dict()
        for bad in (
            {**doc, "version": doc["version"] + 1},
            {k: v for k, v in doc.items() if k != "version"},
        ):
            with pytest.raises(ValueError, match="version"):
                Graph.from_dict(bad)

    def test_a_group_round_trips_on_its_own(self, shape):
        """A group is saved by itself too (the database stores it so)."""
        for node in SHAPES[shape]().nodes.values():
            if isinstance(node, GroupNode):
                doc = json.loads(json.dumps(node.to_dict()))
                restored = GroupNode.from_dict(doc)
                assert restored.to_dict() == doc
                assert get_hash(restored) == get_hash(node)


def test_a_value_the_format_cannot_write_is_not_dropped_silently():
    """An array input is listed as omitted, restored as the default; ``Graph.save`` refuses
    rather than write a file that lacks it."""
    wf = Workflow("w")
    wf.a = Echo()
    wf.graph.nodes["a"].inputs["value"].value = np.arange(3)
    doc = wf.graph.to_dict()
    assert doc["nodes"]["a"]["omitted"] == ["value"]
    assert Graph.from_dict(doc).nodes["a"].inputs["value"].value is None
    with pytest.raises(ValueError, match="a.value"):
        wf.graph.save("never-written.json")


@pytest.mark.parametrize("value", [[1, 2, 3], {"a": [1.5, None]}])
def test_lists_and_dicts_of_primitives_are_written(value):
    """JSON can hold them, so the format must (they used to vanish silently)."""
    wf = Workflow("w")
    wf.a = Echo()
    wf.graph.nodes["a"].inputs["value"].value = value
    restored = Graph.from_dict(json.loads(json.dumps(wf.graph.to_dict())))
    assert restored.nodes["a"].inputs["value"].value == value


def test_a_node_type_that_cannot_be_imported_loads_as_a_placeholder_and_warns():
    """The graph still opens, and says which type it could not import."""
    doc = _plain().to_dict()
    doc["nodes"]["a"]["type"] = "no_such_module.Gone"
    with pytest.warns(UserWarning, match="no_such_module.Gone"):
        restored = Graph.from_dict(doc)
    assert type(restored.nodes["a"]) is Node
