"""
Unit tests for the `rename_node` method added to the Graph class.

These tests verify that:
- A node can be renamed and all references (node dictionary, edges) are updated.
- Parent references for child nodes are correctly updated when a GroupNode is
  renamed.

Design notes (single-residency model)
--------------------------------------
Under the single-residency invariant introduced in the current Graph
implementation, child nodes of a GroupNode live *exclusively* inside
``GroupNode.subgraph.nodes`` and are **not** present in the top-level
``Graph.nodes`` dict.  Accordingly:

* Children must be accessed via ``group_node.subgraph.nodes[label]``.
* ``node.parent`` is stored as a *string* (the group's label), never as
  an object reference.  Tests must therefore use string equality rather
  than ``assertIs``.
"""

import unittest

from aiflow.core import Edge, Graph, GroupNode, Node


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

    # ------------------------------------------------------------------
    # Simple rename
    # ------------------------------------------------------------------

    def test_simple_rename(self):
        """Renaming a node updates the node dict and edge references."""
        self.graph.rename_node("A", "X")

        # New label present, old label gone.
        self.assertIn("X", self.graph.nodes)
        self.assertNotIn("A", self.graph.nodes)

        # Edge endpoint updated.
        edge = self.graph.edges[0]
        self.assertEqual(edge.source, "X")
        self.assertEqual(edge.sourceHandle, "out")
        self.assertEqual(edge.target, "B")
        self.assertEqual(edge.targetHandle, "in")

        # Node object label updated.
        self.assertEqual(self.graph.nodes["X"].label, "X")

    # ------------------------------------------------------------------
    # Rename GroupNode — child parent-string update
    # ------------------------------------------------------------------

    def test_rename_group_updates_children_parent(self):
        """Renaming a GroupNode updates the parent reference of its children.

        Under single-residency:
        * A and B are removed from the top-level dict and placed inside
        ``group.subgraph.nodes`` when ``group_nodes`` is called.
        * Each child's ``parent`` attribute may be stored as the GroupNode
        object itself (if Node.parent is a property that resolves strings
        to objects) or as a string label — both are valid representations.

        After renaming the group from its original label to ``"G"``:
        * The group is accessible at ``self.graph.nodes["G"]``.
        * Each child's ``parent`` resolves to the renamed group whose
        ``label`` attribute equals the new label ``"G"``.
        """
        group = self.graph.group_nodes(["A", "B"])
        self.assertIsInstance(group, GroupNode)
        original_label = group.label  # e.g. "group_A_B"

        # Under single-residency, children are inside the subgraph —
        # not in the top-level graph.nodes dict.
        self.assertNotIn("A", self.graph.nodes)
        self.assertNotIn("B", self.graph.nodes)

        child_a = group.subgraph.nodes["A"]
        child_b = group.subgraph.nodes["B"]

        # Before rename: parent resolves to the group with the original label.
        # parent may be stored as a string or as the GroupNode object itself.
        def _parent_label(node):
            """Return the parent label regardless of storage type."""
            p = node.parent
            if isinstance(p, str):
                return p
            if hasattr(p, "label"):
                return p.label
            return None

        self.assertEqual(_parent_label(child_a), original_label)
        self.assertEqual(_parent_label(child_b), original_label)

        # Rename the group.
        new_label = "G"
        self.graph.rename_node(original_label, new_label)

        # Group accessible under new label; old label gone.
        self.assertIn(new_label, self.graph.nodes)
        self.assertNotIn(original_label, self.graph.nodes)

        renamed_group = self.graph.nodes[new_label]
        self.assertIsInstance(renamed_group, GroupNode)
        self.assertEqual(renamed_group.label, new_label)

        # Children still live in the subgraph and their parent resolves to
        # the renamed group — confirmed via the label regardless of whether
        # parent is stored as a string or object reference.
        child_a = renamed_group.subgraph.nodes["A"]
        child_b = renamed_group.subgraph.nodes["B"]
        self.assertEqual(_parent_label(child_a), new_label)
        self.assertEqual(_parent_label(child_b), new_label)

    # ------------------------------------------------------------------
    # Error cases
    # ------------------------------------------------------------------

    def test_rename_to_existing_label_raises(self):
        """Attempting to rename to an already-existing label should raise."""
        node_c = Node("C")
        node_c.add_output("out")
        self.graph.add_node(node_c)

        with self.assertRaises(ValueError):
            self.graph.rename_node("A", "C")

    def test_rename_nonexistent_node_raises(self):
        """Renaming a node that does not exist should raise."""
        with self.assertRaises(ValueError):
            self.graph.rename_node("NonExistent", "NewLabel")


if __name__ == "__main__":
    unittest.main()
