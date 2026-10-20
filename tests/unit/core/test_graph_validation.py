import unittest
from aiflow.core import Graph, Node, Edge, GroupNode


class TestGraphValidation(unittest.TestCase):
    def setUp(self):
        """Create a simple valid graph for testing."""
        self.graph = Graph()

        a = Node("A")
        a.add_output("out1")
        a.add_output("out2")

        b = Node("B")
        b.add_input("in1")
        b.add_input("in2")
        b.add_output("out")

        c = Node("C")
        c.add_input("in")

        self.graph.add_node(a)
        self.graph.add_node(b)
        self.graph.add_node(c)

        self.graph.add_edge(Edge("A", "out1", "B", "in1"))
        self.graph.add_edge(Edge("A", "out2", "B", "in2"))
        self.graph.add_edge(Edge("B", "out", "C", "in"))

    # ------------------------------------------------------------------

    def test_validate_success(self):
        """A correct graph should validate without errors."""
        is_valid, errors = self.graph.validate()
        self.assertTrue(is_valid)
        self.assertEqual(errors, [])

    def test_validate_missing_node(self):
        """Validation should catch edges referencing a non-existent node."""
        self.graph.edges.append(Edge("X", "out", "C", "in"))
        is_valid, errors = self.graph.validate()
        self.assertFalse(is_valid)
        self.assertIn("Edge source node 'X' does not exist", errors[0])

    def test_validate_missing_port(self):
        """Validation should catch edges referencing undefined ports."""
        self.graph.edges.append(Edge("A", "missing_out", "B", "in1"))
        self.graph.edges.append(Edge("B", "out", "C", "missing_in"))
        is_valid, errors = self.graph.validate()
        self.assertFalse(is_valid)
        self.assertTrue(
            any("source handle 'missing_out' not found" in e for e in errors)
        )
        self.assertTrue(
            any("target handle 'missing_in' not found" in e for e in errors)
        )

    def test_validate_after_grouping(self):
        """Validation should still work correctly after grouping nodes.

        Port-naming rule: the preferred group port name is the child
        port's own label.  ``B.out`` is the only external output and
        has no collision, so it is exposed as ``"out"`` — NOT
        ``"B__out"``.  The ``delete_edge`` call must use that actual
        handle name.

        We read the handle from the live edge rather than hard-coding
        it, so the test remains correct even if the naming rule changes.
        """
        group = self.graph.group_nodes(["A", "B"])

        # Graph must be valid immediately after grouping.
        is_valid, errors = self.graph.validate()
        self.assertTrue(is_valid, errors)
        self.assertEqual(errors, [])

        # Find the actual handle name used on the boundary edge so we
        # are not coupled to a specific naming convention.
        boundary_edges = [
            e for e in self.graph.edges if e.source == group.label and e.target == "C"
        ]
        self.assertEqual(
            len(boundary_edges),
            1,
            f"Expected exactly one boundary edge from '{group.label}' to 'C', "
            f"found: {[(e.source, e.sourceHandle, e.target, e.targetHandle) for e in self.graph.edges]}",
        )
        boundary_handle = boundary_edges[0].sourceHandle

        # The preferred name for B.out is "out" (no collision).
        self.assertEqual(
            boundary_handle,
            "out",
            f"Expected boundary handle 'out', got '{boundary_handle}'",
        )

        # Remove the external edge → graph has no edges → still valid.
        self.graph.delete_edge(group.label, boundary_handle, "C", "in")

        is_valid, errors = self.graph.validate()
        self.assertTrue(is_valid, errors)


if __name__ == "__main__":
    unittest.main()
