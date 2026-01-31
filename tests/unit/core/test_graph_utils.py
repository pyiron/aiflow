"""
Unit tests for the ``expand_node`` and ``collapse_node`` utilities.
"""

import unittest

from core.graph import Graph
from core.node import Node, GroupNode
from core.edge import Edge
from core.graph_utils import expand_node, collapse_node

class TestExpandCollapseNode(unittest.TestCase):
    def setUp(self):
        # Create a simple graph with two nodes and an edge
        self.graph = Graph()
        self.node_a = Node("A")
        self.node_a.add_output("out")
        self.node_b = Node("B")
        self.node_b.add_input("inp")
        self.graph.add_node(self.node_a)
        self.graph.add_node(self.node_b)
        self.graph.add_edge(Edge("A", "out", "B", "inp"))

        # Group the two nodes into a group
        self.group = self.graph.group_nodes(["A", "B"])

    def test_expand_node(self):
        # Initially, child nodes are present in the main graph (due to grouping behavior)
        self.assertIn("A", self.graph.nodes)
        self.assertIn("B", self.graph.nodes)
        self.assertIn(self.group.label, self.graph.nodes)

        # Expand the group
        expand_node(self.graph, self.group.label)

        # Verify expanded flag is set
        self.assertTrue(self.group.expanded)

        # Child nodes should now be present and have correct parent reference
        self.assertIn("A", self.graph.nodes)
        self.assertIn("B", self.graph.nodes)
        self.assertIs(self.graph.nodes["A"].parent, self.group)
        self.assertIs(self.graph.nodes["B"].parent, self.group)

        # Edge should be rewired to connect the child nodes directly
        self.assertEqual(len(self.graph.edges), 1)
        edge = self.graph.edges[0]
        self.assertEqual(edge.source, "A")
        self.assertEqual(edge.sourceHandle, "out")
        self.assertEqual(edge.target, "B")
        self.assertEqual(edge.targetHandle, "inp")

    def test_collapse_node(self):
        # Expand first
        expand_node(self.graph, self.group.label)

        # Then collapse back
        collapse_node(self.graph, self.group.label)

        # Verify expanded flag is cleared
        self.assertFalse(self.group.expanded)

        # After collapse, child nodes should be removed from main graph
        self.assertNotIn("A", self.graph.nodes)
        self.assertNotIn("B", self.graph.nodes)
        self.assertIn(self.group.label, self.graph.nodes)

        # No edges should remain after collapsing a group that only contained internal edges
        self.assertEqual(len(self.graph.edges), 0)

    def test_collapse_removes_inner_edges(self):
        # Create a graph with three nodes and two internal edges
        g = Graph()
        n1 = Node("A")
        n1.add_output("out")
        n2 = Node("B")
        n2.add_input("inp")
        n2.add_output("out")
        n3 = Node("C")
        n3.add_input("inp")
        g.add_node(n1)
        g.add_node(n2)
        g.add_node(n3)
        g.add_edge(Edge("A", "out", "B", "inp"))
        g.add_edge(Edge("B", "out", "C", "inp"))
        grp = g.group_nodes(["A", "B", "C"])
        expand_node(g, grp.label)
        # Ensure internal edges exist before collapse
        self.assertEqual(len(g.edges), 2)
        collapse_node(g, grp.label)
        # After collapse, there should be no edges remaining
        self.assertEqual(len(g.edges), 0)

if __name__ == "__main__":
    unittest.main()
