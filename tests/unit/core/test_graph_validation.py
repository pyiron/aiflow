import unittest
from project_directory.core import Graph, Node, Edge, GroupNode

class TestGraphValidation(unittest.TestCase):
    def setUp(self):
        """Create a simple valid graph for testing."""
        self.graph = Graph()
        # Node A with output ports
        a = Node("A")
        a.add_output("out1")
        a.add_output("out2")
        # Node B with input and output ports
        b = Node("B")
        b.add_input("in1")
        b.add_input("in2")
        b.add_output("out")
        # Node C with input port
        c = Node("C")
        c.add_input("in")
        # Add nodes to graph
        self.graph.add_node(a)
        self.graph.add_node(b)
        self.graph.add_node(c)
        # Valid edges
        self.graph.add_edge(Edge("A", "out1", "B", "in1"))
        self.graph.add_edge(Edge("A", "out2", "B", "in2"))
        self.graph.add_edge(Edge("B", "out", "C", "in"))

    def test_validate_success(self):
        """A correct graph should validate without errors."""
        is_valid, errors = self.graph.validate()
        self.assertTrue(is_valid)
        self.assertEqual(errors, [])

    def test_validate_missing_node(self):
        """Validation should catch edges referencing a non‑existent node."""
        # Add an edge with a missing source node
        self.graph.edges.append(Edge("X", "out", "C", "in"))
        is_valid, errors = self.graph.validate()
        self.assertFalse(is_valid)
        self.assertIn("Edge source node 'X' does not exist", errors[0])

    def test_validate_missing_port(self):
        """Validation should catch edges referencing undefined ports."""
        # Add an edge with a non‑existent source port
        self.graph.edges.append(Edge("A", "missing_out", "B", "in1"))
        # Add an edge with a non‑existent target port
        self.graph.edges.append(Edge("B", "out", "C", "missing_in"))
        is_valid, errors = self.graph.validate()
        self.assertFalse(is_valid)
        # Check that both port errors are reported
        self.assertTrue(any("source handle 'missing_out' not found" in e for e in errors))
        self.assertTrue(any("target handle 'missing_in' not found" in e for e in errors))

    def test_validate_after_grouping(self):
        """Validation should still work correctly after grouping nodes."""
        # Group nodes A and B
        group = self.graph.group_nodes(["A", "B"])
        # The graph now has a group node and an edge from the group to C
        is_valid, errors = self.graph.validate()
        self.assertTrue(is_valid)
        self.assertEqual(errors, [])
        # Remove the external edge to create an invalid state
        self.graph.delete_edge(group.label, "B__out", "C", "in")
        is_valid, errors = self.graph.validate()
        self.assertTrue(is_valid)  # No edges => still valid

if __name__ == "__main__":
    unittest.main()
