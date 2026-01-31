"""
Unit tests for the `rename_node` method added to the Graph class.

These tests verify that:
- A node can be renamed and all references (node dictionary, edges) are updated.
- Parent references for child nodes are correctly updated when a GroupNode is renamed.
"""

import unittest
from project_directory.core import Graph, Node, Edge, GroupNode

class TestGraphRenameNode(unittest.TestCase):
    def setUp(self):
        """Create a simple graph with two nodes and an edge."""
        self.graph = Graph()
        self.node_a = Node("A")
        self.node_a.add_output("out")
        self.node_b = Node("B")
        self.node_b.add_input("in")
        self.graph.add_node(self.node_a)
        self.graph.add_node(self.node_b)
        self.graph.add_edge(Edge("A", "out", "B", "in"))

    def test_simple_rename(self):
        """Renaming a node updates the node dict and edge references."""
        self.graph.rename_node("A", "X")
        # New label should exist, old one should not
        self.assertIn("X", self.graph.nodes)
        self.assertNotIn("A", self.graph.nodes)

        # Edge source should be updated
        edge = self.graph.edges[0]
        self.assertEqual(edge.source, "X")
        self.assertEqual(edge.sourceHandle, "out")
        self.assertEqual(edge.target, "B")
        self.assertEqual(edge.targetHandle, "in")

        # The node object should have its label updated
        self.assertEqual(self.graph.nodes["X"].label, "X")

    def test_rename_group_updates_children_parent(self):
        """Renaming a GroupNode updates the parent reference of its child nodes."""
        # Group nodes A and B into a new GroupNode
        group = self.graph.group_nodes(["A", "B"])
        self.assertIsInstance(group, GroupNode)
        original_label = group.label

        # Verify child nodes have a parent reference to the group object
        child_a = self.graph.nodes["A"]
        child_b = self.graph.nodes["B"]
        self.assertIs(child_a.parent, group)
        self.assertIs(child_b.parent, group)

        # Rename the group node
        new_label = "G"
        self.graph.rename_node(original_label, new_label)

        # The group should now be accessible via the new label
        self.assertIn(new_label, self.graph.nodes)
        self.assertNotIn(original_label, self.graph.nodes)

        # The group object's label should be updated
        renamed_group = self.graph.nodes[new_label]
        self.assertIsInstance(renamed_group, GroupNode)
        self.assertEqual(renamed_group.label, new_label)

        # Child nodes should still reference the same group object,
        # and the group's label should reflect the new name.
        child_a = self.graph.nodes["A"]
        child_b = self.graph.nodes["B"]
        self.assertIs(child_a.parent, renamed_group)
        self.assertIs(child_b.parent, renamed_group)
        self.assertEqual(child_a.parent.label, new_label)
        self.assertEqual(child_b.parent.label, new_label)

    def test_rename_to_existing_label_raises(self):
        """Attempting to rename to an already existing label should raise."""
        # Add a third node with label 'C'
        node_c = Node("C")
        node_c.add_output("out")
        self.graph.add_node(node_c)

        # Trying to rename 'A' to 'C' should raise a ValueError
        with self.assertRaises(ValueError):
            self.graph.rename_node("A", "C")

    def test_rename_nonexistent_node_raises(self):
        """Renaming a node that does not exist should raise."""
        with self.assertRaises(ValueError):
            self.graph.rename_node("NonExistent", "NewLabel")

if __name__ == "__main__":
    unittest.main()
