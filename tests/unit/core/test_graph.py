"""
Unit tests for the graph module.

These tests verify the core functionality of node grouping and ungrouping,
including port mapping, edge rewiring, and recursive grouping behavior.
"""

import unittest

import pytest

from aiflow.core import Edge, Graph, GroupNode, Node, Workflow, group_node


@group_node("out")
def a_group(x=1):
    wf = Workflow("a_group")
    wf.n = Node("n")
    return wf.n


@pytest.mark.parametrize("make", [Graph, Workflow])
@pytest.mark.parametrize("label", [a_group, None, 1, b"name"], ids=repr)
def test_a_graph_label_must_be_a_string(make, label):
    with pytest.raises(TypeError, match=f"label.*{type(label).__name__}"):
        make(label)


class TestGraphGrouping(unittest.TestCase):
    def setUp(self):
        """Create a simple graph for testing."""
        self.graph = Graph()
        self.a = Node("A")
        self.a.add_output("out1")
        self.a.add_output("out2")
        self.b = Node("B")
        self.b.add_input("in1")
        self.b.add_input("in2")
        self.b.add_output("out")
        self.c = Node("C")
        self.c.add_input("in")
        self.c.add_output("out")

        self.graph.add_node(self.a)
        self.graph.add_node(self.b)
        self.graph.add_node(self.c)
        self.graph.add_edge(Edge("A", "out1", "B", "in1"))
        self.graph.add_edge(Edge("A", "out2", "B", "in2"))
        self.graph.add_edge(Edge("B", "out", "C", "in"))

    # ------------------------------------------------------------------
    # Basic structure
    # ------------------------------------------------------------------

    def test_node_creation(self):
        """Verify basic node and edge creation."""
        self.assertIn("A", self.graph.nodes)
        self.assertIn("B", self.graph.nodes)
        self.assertIn("C", self.graph.nodes)
        self.assertEqual(len(self.graph.edges), 3)

    def test_invalid_edge_creation(self):
        """Test error handling for invalid edge creation."""
        with self.assertRaises(ValueError):
            self.graph.add_edge(Edge("B", "invalid_out", "C", "in"))

        with self.assertRaises(ValueError):
            self.graph.add_edge(Edge("C", "out", "B", "invalid_in"))

        with self.assertRaises(ValueError):
            self.graph.add_edge(Edge("X", "out", "Y", "in"))

    # ------------------------------------------------------------------
    # Grouping
    # ------------------------------------------------------------------

    def test_group_creation(self):
        """Test grouping two nodes and verifying port mappings.

        Port-naming rules (new behaviour):
        - The preferred group port name is the child port's own label.
        - The fallback is ``"<node>__<port>"``.
        - ``B.out`` is the only external output and has no collision, so
          it is exposed as ``"out"`` (not ``"B__out"``).
        - There are no external inputs, so ``group.inputs`` is empty.
        - Step 6b always exposes the output ports of the topologically
          last child (B), so ``"out"`` also appears via that path —
          but deduplication ensures only one port named ``"out"`` exists.
        """
        group = self.graph.group_nodes(["A", "B"])

        self.assertIsInstance(group, GroupNode)
        self.assertEqual(group.label, "group_A_B")

        # Under single-residency A and B are inside the subgraph, NOT
        # at the top level.
        self.assertNotIn("A", self.graph.nodes)
        self.assertNotIn("B", self.graph.nodes)
        self.assertIn("group_A_B", self.graph.nodes)

        # The external B.out → C.in connection is rewired through the
        # group boundary.  Preferred name "out" wins (no collision).
        self.assertIn("out", group.outputs.ports)
        # The old "B__out" fallback name must NOT be present.
        self.assertNotIn("B__out", group.outputs.ports)

        # No external inputs exist for A or B.
        self.assertEqual(len(group.inputs.ports), 0)

        # Exactly one top-level edge: group_A_B.out → C.in
        self.assertEqual(len(self.graph.edges), 1)
        edge = self.graph.edges[0]
        self.assertEqual(edge.source, "group_A_B")
        self.assertEqual(edge.sourceHandle, "out")
        self.assertEqual(edge.target, "C")
        self.assertEqual(edge.targetHandle, "in")

        # Internal ports are not exposed at the group boundary.
        self.assertNotIn("out1", group.outputs.ports)
        self.assertNotIn("out2", group.outputs.ports)
        self.assertNotIn("in1", group.inputs.ports)
        self.assertNotIn("in2", group.inputs.ports)

    def test_ungrouping(self):
        """Test ungrouping restores original structure."""
        group = self.graph.group_nodes(["A", "B"])
        self.graph.ungroup_node(group.label)

        self.assertIn("A", self.graph.nodes)
        self.assertIn("B", self.graph.nodes)
        self.assertNotIn("group_A_B", self.graph.nodes)
        self.assertEqual(len(self.graph.edges), 3)

        edge1 = next(
            e
            for e in self.graph.edges
            if e.source == "A" and e.target == "B" and e.sourceHandle == "out1"
        )
        self.assertEqual(edge1.targetHandle, "in1")

        edge2 = next(
            e
            for e in self.graph.edges
            if e.source == "A" and e.target == "B" and e.sourceHandle == "out2"
        )
        self.assertEqual(edge2.targetHandle, "in2")

        edge3 = next(e for e in self.graph.edges if e.source == "B" and e.target == "C")
        self.assertEqual(edge3.sourceHandle, "out")
        self.assertEqual(edge3.targetHandle, "in")

    def test_recursive_grouping(self):
        """Test grouping a group with another node.

        After ``group_nodes(["A","B"])``:
        - Top level: ``group_A_B``, ``C``
        - Top-level edges: ``group_A_B.out → C.in``

        After ``group_nodes(["group_A_B","C"])``:
        - The edge ``group_A_B.out → C.in`` becomes an *internal* edge
          of ``group_abc``.
        - C is topologically last inside ``group_abc`` → its output port
          ``"out"`` is exposed on ``group_abc`` via step 6b.
        - There are no external inputs, so ``group_abc.inputs`` is empty.
        """
        self.graph.group_nodes(["A", "B"])

        group_abc = self.graph.group_nodes(["group_A_B", "C"])
        self.assertEqual(group_abc.label, "group_C_group_A_B")

        # No external inputs for the outer group.
        self.assertEqual(len(group_abc.inputs.ports), 0)

        # C is the last node → its "out" port is exposed on group_abc.
        self.assertIn("out", group_abc.outputs.ports)

        # Legacy / internal port names must not leak to the boundary.
        self.assertNotIn("C.in", group_abc.inputs.ports)
        self.assertNotIn("group_A_B.B.out", group_abc.inputs.ports)
        self.assertNotIn("group_A_B.A.out1", group_abc.outputs.ports)

        # Ungroup outer group.
        self.graph.ungroup_node(group_abc.label)
        self.assertIn("group_A_B", self.graph.nodes)
        self.assertIn("C", self.graph.nodes)

        # Ungroup inner group.
        self.graph.ungroup_node("group_A_B")
        self.assertIn("A", self.graph.nodes)
        self.assertIn("B", self.graph.nodes)

        # Full restoration: 3 nodes, 3 edges.
        self.assertEqual(len(self.graph.edges), 3)
        self.assertEqual(len(self.graph.nodes), 3)
        self.assertIn("out", self.graph.nodes["C"].outputs.ports)

    def test_recursive_grouping_edges(self):
        """Grouping a group with another node produces one internal edge.

        The edge ``group_A_B.out → C.in`` is internal to ``group_abc``,
        so ``group_abc.subgraph.edges`` must contain exactly that one edge.
        """
        graph = Graph()
        a = Node("A")
        a.add_input("in1")
        a.add_output("out1")
        a.add_output("out2")
        b = Node("B")
        b.add_input("in1")
        b.add_input("in2")
        b.add_output("out")
        c = Node("C")
        c.add_input("in")
        c.add_output("out")
        graph.add_node(a)
        graph.add_node(b)
        graph.add_node(c)
        graph.add_edge(Edge("A", "out1", "B", "in1"))
        graph.add_edge(Edge("A", "out2", "B", "in2"))
        graph.add_edge(Edge("B", "out", "C", "in"))

        graph.group_nodes(["A", "B"])
        # After grouping A+B the top-level edge is group_A_B.out → C.in
        self.assertEqual(len(graph.edges), 1)
        self.assertEqual(graph.edges[0].source, "group_A_B")
        self.assertEqual(graph.edges[0].sourceHandle, "out")

        group_abc = graph.group_nodes(["group_A_B", "C"])
        # That edge is now internal to group_abc.
        self.assertEqual(len(group_abc.subgraph.edges), 1)
        internal_edge = group_abc.subgraph.edges[0]
        self.assertEqual(internal_edge.source, "group_A_B")
        self.assertEqual(internal_edge.sourceHandle, "out")
        self.assertEqual(internal_edge.target, "C")
        self.assertEqual(internal_edge.targetHandle, "in")

    # ------------------------------------------------------------------
    # Invalid operations
    # ------------------------------------------------------------------

    def test_invalid_grouping(self):
        """Test error cases for grouping operations."""
        with self.assertRaises(ValueError):
            self.graph.group_nodes(["X", "Y"])

        with self.assertRaises(ValueError):
            self.graph.ungroup_node("nonexistent")

    # ------------------------------------------------------------------
    # Port access
    # ------------------------------------------------------------------

    def test_port_access(self):
        """Verify both port access methods work."""
        node = Node("Test")
        node.add_input("data", port_type=int, default=0)
        node.add_output("result", port_type=str, default="default")

        self.assertEqual(node.inputs.data.label, "data")
        self.assertEqual(node.inputs.data.type, int)
        self.assertEqual(node.inputs.data.default, 0)
        self.assertFalse(node.inputs.data.ready)

        self.assertEqual(node.outputs.result.label, "result")
        self.assertEqual(node.outputs.result.type, str)
        self.assertEqual(node.outputs.result.default, "default")

        self.assertEqual(node.inputs["data"].label, "data")
        self.assertEqual(node.outputs["result"].label, "result")

        node.outputs.result.set_value("computed")
        self.assertEqual(node.outputs.result.value, "computed")
        self.assertTrue(node.outputs.result.ready)

        node.outputs.result.reset()
        self.assertEqual(node.outputs.result.value, "default")
        self.assertFalse(node.outputs.result.ready)

        with self.assertRaises(AttributeError):
            _ = node.inputs.invalid
        with self.assertRaises(KeyError):
            _ = node.outputs["invalid"]

    # ------------------------------------------------------------------
    # Edge deletion
    # ------------------------------------------------------------------

    def test_delete_edge(self):
        """Test edge deletion functionality."""
        self.graph.add_edge(Edge("A", "out1", "C", "in"))
        self.assertEqual(len(self.graph.edges), 4)

        self.graph.delete_edge("A", "out1", "C", "in")
        self.assertEqual(len(self.graph.edges), 3)

        with self.assertRaises(ValueError):
            self.graph.delete_edge("A", "out1", "C", "in")

    def test_delete_edge_with_group(self):
        """Test edge deletion when edges are part of grouped nodes.

        After grouping A+B the external edge uses handle ``"out"``
        (preferred name, no collision).  The internal edge A→B cannot
        be reached from the top-level graph.
        """
        group = self.graph.group_nodes(["A", "B"])

        # Internal edges are inside the subgraph — invisible at top level.
        with self.assertRaises(ValueError):
            self.graph.delete_edge("A", "out1", "B", "in1")

        # Delete the single top-level edge (handle is now "out").
        self.graph.delete_edge("group_A_B", "out", "C", "in")
        self.assertEqual(len(self.graph.edges), 0)

        self.assertIn("group_A_B", self.graph.nodes)
        # After edge deletion, the "out" boundary port must survive:
        # GroupNode ports define the group's interface and are not removed
        # just because no downstream consumer is currently connected.
        self.assertEqual(len(group.outputs.ports), 1)
        self.assertIn("out", group.outputs.ports)

    # ------------------------------------------------------------------
    # Node deletion
    # ------------------------------------------------------------------

    def test_delete_node(self):
        """Test node deletion removes node and all connected edges."""
        self.graph.delete_node("B")

        self.assertNotIn("B", self.graph.nodes)
        self.assertEqual(len(self.graph.edges), 0)
        self.assertIn("A", self.graph.nodes)
        self.assertIn("C", self.graph.nodes)

        self.assertEqual(len(self.graph.nodes["A"].outputs.ports), 2)
        self.assertIn("out1", self.graph.nodes["A"].outputs.ports)
        self.assertIn("out2", self.graph.nodes["A"].outputs.ports)

        self.assertEqual(len(self.graph.nodes["C"].inputs.ports), 1)
        self.assertIn("in", self.graph.nodes["C"].inputs.ports)

    def test_delete_node_with_group(self):
        """Test node deletion when node is part of a group.

        Under single-residency, child nodes (A, B) are NOT present in
        the top-level ``self.graph.nodes`` after grouping — they live
        exclusively in the subgraph.  Attempting to delete ``"A"`` from
        the top-level graph therefore raises ``ValueError`` with a
        "not found" message (not a "part of a group" message), which is
        still the correct error type.
        """
        self.graph.group_nodes(["A", "B"])

        # A is not reachable at the top level → ValueError.
        with self.assertRaises(ValueError):
            self.graph.delete_node("A")

        # Delete the group node itself.
        self.graph.delete_node("group_A_B")

        self.assertNotIn("group_A_B", self.graph.nodes)
        # Children were inside the group and are now gone with it.
        self.assertNotIn("A", self.graph.nodes)
        self.assertNotIn("B", self.graph.nodes)
        self.assertIn("C", self.graph.nodes)
        self.assertEqual(len(self.graph.edges), 0)

    def test_delete_nonexistent_node(self):
        """Test error handling for deleting nonexistent node."""
        with self.assertRaises(ValueError):
            self.graph.delete_node("X")

    # ------------------------------------------------------------------
    # Port deletion
    # ------------------------------------------------------------------

    def test_delete_output_port(self):
        """Test output port deletion removes port and connected edges."""
        self.graph.delete_port("A", "out1", is_input=False)

        self.assertNotIn("out1", self.graph.nodes["A"].outputs.ports)
        self.assertEqual(len(self.graph.edges), 2)

        edge = next(
            e for e in self.graph.edges if e.source == "A" and e.sourceHandle == "out2"
        )
        self.assertEqual(edge.target, "B")
        self.assertEqual(edge.targetHandle, "in2")

    def test_delete_input_port(self):
        """Test input port deletion removes port and connected edges."""
        self.graph.delete_port("B", "in1", is_input=True)

        self.assertNotIn("in1", self.graph.nodes["B"].inputs.ports)
        self.assertEqual(len(self.graph.edges), 2)

        edge = next(
            e for e in self.graph.edges if e.source == "A" and e.sourceHandle == "out2"
        )
        self.assertEqual(edge.target, "B")
        self.assertEqual(edge.targetHandle, "in2")

    def test_delete_nonexistent_port(self):
        """Test error handling for deleting nonexistent port."""
        with self.assertRaises(ValueError):
            self.graph.delete_port("A", "invalid", is_input=False)

        with self.assertRaises(ValueError):
            self.graph.delete_port("B", "invalid", is_input=True)

    # ------------------------------------------------------------------
    # Duplicate handling
    # ------------------------------------------------------------------

    def test_add_duplicate_node(self):
        """Test adding a node with duplicate name assigns a new unique name."""
        new_node = Node("A")
        self.graph.add_node(new_node)

        self.assertIn("A", self.graph.nodes)
        self.assertIn("A_1", self.graph.nodes)
        self.assertEqual(new_node.label, "A_1")

        another_node = Node("A")
        self.graph.add_node(another_node)
        self.assertIn("A_2", self.graph.nodes)
        self.assertEqual(another_node.label, "A_2")

    def test_add_duplicate_input_port(self):
        """Test adding duplicate input port raises error."""
        node = Node("Test")
        node.add_input("data")
        with self.assertRaises(ValueError):
            node.add_input("data")

    def test_add_duplicate_output_port(self):
        """Test adding duplicate output port raises error."""
        node = Node("Test")
        node.add_output("result")
        with self.assertRaises(ValueError):
            node.add_output("result")

    def test_add_duplicate_edge(self):
        """Test adding duplicate edge raises error."""
        edge = Edge("A", "out1", "B", "in1")
        with self.assertRaises(ValueError):
            self.graph.add_edge(edge)


class TestEnsureSingleResidency(unittest.TestCase):
    """Regression tests for _ensure_single_residency."""

    def test_does_not_remove_group_node_whose_child_shares_its_name(self):
        """A top-level GroupNode must NOT be removed by _ensure_single_residency
        just because one of its internal children shares the same label.

        Regression for the bug where ungrouping an unrelated GroupNode called
        _ensure_single_residency, which swept child_labels across all subgraphs
        and removed the outer GroupNode if an inner child had the same name.
        """
        from aiflow.core import Workflow, group_node

        # Build a workflow where the GroupNode "container" has an internal child
        # also named "container" — the naming collision that triggered the bug.
        @group_node("out")
        def container(x=1.0):
            inner = Workflow("container")
            inner.container = Node("container")
            inner.container.add_input("x")
            inner.container.add_output("out")
            inner.container.inputs["x"]._value = x
            inner.container.inputs["x"].ready = True
            return inner.container

        wf = Workflow("test_residency")
        wf.source = Node("source")
        wf.source.add_output("out")
        wf._graph.add_node(wf.source)
        wf.grp = container(x=1.0)

        # Verify the outer GroupNode is present before any operation.
        self.assertIn("grp", wf._graph.nodes)
        self.assertIsInstance(wf._graph.nodes["grp"], GroupNode)

        # _ensure_single_residency must not delete the outer GroupNode.
        wf._graph._ensure_single_residency()

        self.assertIn(
            "grp",
            wf._graph.nodes,
            (
                "_ensure_single_residency removed the outer GroupNode 'grp' because "
                "its internal child also had the name 'container' — should only remove "
                "nodes that are the *same object* as the subgraph child, not just "
                "label matches."
            ),
        )
        self.assertIsInstance(wf._graph.nodes["grp"], GroupNode)

    def test_still_removes_genuinely_leaked_child(self):
        """Nodes that genuinely leaked from a subgraph into the top-level dict
        (the old dual-residency bug) must still be removed."""
        from aiflow.core import Workflow

        wf = Workflow("test_leak")
        a = Node("alpha")
        a.add_output("out")
        b = Node("beta")
        b.add_input("in")
        b.add_output("out")
        wf._graph.add_node(a)
        wf._graph.add_node(b)
        wf._graph.add_edge(Edge("alpha", "out", "beta", "in"))

        grp = wf._graph.group_nodes(["alpha", "beta"])

        # Simulate the old dual-residency bug by manually inserting a child
        # node directly into the top-level dict (same object).
        leaked_child = grp.subgraph.nodes["alpha"]
        wf._graph.nodes["alpha"] = leaked_child  # same object → should be removed

        wf._graph._ensure_single_residency()

        self.assertNotIn(
            "alpha",
            wf._graph.nodes,
            (
                "Genuinely leaked child node should have been removed by "
                "_ensure_single_residency"
            ),
        )
        self.assertIn(grp.label, wf._graph.nodes, "GroupNode itself must remain")


class TestTopologicalSortDiagnostics(unittest.TestCase):
    """What the sort says when it cannot order the graph."""

    def _chain(self):
        g = Graph()
        a = Node("A")
        a.add_output("out")
        b = Node("B")
        b.add_input("inp")
        g.add_node(a)
        g.add_node(b)
        g.add_edge(Edge("A", "out", "B", "inp"))
        return g

    def test_an_edge_with_no_source_node_is_not_called_a_cycle(self):
        # Such an edge holds its target's in-degree above zero forever, which
        # is indistinguishable from a cycle to Kahn's algorithm but has a
        # different cause: a node that was deleted or renamed under the edge.
        g = self._chain()
        del g.nodes["A"]

        with self.assertRaises(ValueError) as caught:
            g.topological_sort()

        message = str(caught.exception)
        self.assertIn("A → B", message)
        self.assertIn("not in the graph", message)
        self.assertNotIn("cycle", message)

    def test_a_real_cycle_is_still_reported_as_one(self):
        g = Graph()
        for label in ("X", "Y"):
            n = Node(label)
            n.add_input("inp")
            n.add_output("out")
            g.add_node(n)
        g.add_edge(Edge("X", "out", "Y", "inp"))
        g.add_edge(Edge("Y", "out", "X", "inp"))

        with self.assertRaises(ValueError) as caught:
            g.topological_sort()

        self.assertIn("cycle", str(caught.exception))

    def test_an_intact_graph_still_sorts(self):
        self.assertEqual(
            [n.label for n in self._chain().topological_sort()], ["A", "B"]
        )


if __name__ == "__main__":
    unittest.main()
