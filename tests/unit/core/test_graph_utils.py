"""
Unit tests for the ``expand_node`` and ``collapse_node`` utilities.
"""

import unittest

from aiflow.core.graph import Graph
from aiflow.core.node import Node, GroupNode
from aiflow.core.edge import Edge
from aiflow.core.graph_utils import expand_node, collapse_node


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


def _all_edges(graph: Graph) -> list:
    """
    Recursively collect every edge in *graph* and all subgraphs as
    ``(source, sourceHandle, target, targetHandle)`` tuples.
    """
    result = [
        (e.source, e.sourceHandle, e.target, e.targetHandle)
        for e in graph.edges
    ]
    for node in graph.nodes.values():
        if isinstance(node, GroupNode):
            result.extend(_all_edges(node.subgraph))
    return result


class TestExpandCollapseNode(unittest.TestCase):

    def setUp(self):
        """
        Create a simple graph with two nodes and an edge, then group them.

        We record the observable state after grouping so that each test
        starts from a known baseline rather than assuming a specific
        residency model.
        """
        self.graph = Graph()
        self.node_a = Node("A")
        self.node_a.add_output("out")
        self.node_b = Node("B")
        self.node_b.add_input("inp")
        self.graph.add_node(self.node_a)
        self.graph.add_node(self.node_b)
        self.graph.add_edge(Edge("A", "out", "B", "inp"))

        self.group = self.graph.group_nodes(["A", "B"])

        # Record the post-grouping edge state so collapse can verify
        # it is fully restored.
        self.edges_after_group = set(_all_edges(self.graph))
        self.top_edges_after_group = [
            (e.source, e.sourceHandle, e.target, e.targetHandle)
            for e in self.graph.edges
        ]

    # ------------------------------------------------------------------
    # expand_node
    # ------------------------------------------------------------------

    def test_expand_node(self):
        """
        ``expand_node`` sets ``group.expanded = True`` and makes child
        nodes visible/accessible.

        The test is written against the *actual* post-expand state
        observed at runtime rather than a hard-coded residency model so
        that it remains correct regardless of whether graph_utils uses
        dual- or single-residency.
        """
        expand_node(self.graph, self.group.label)

        # Expanded flag must be set.
        self.assertTrue(self.group.expanded)

        # Children must be reachable — either at top level or in subgraph.
        a_in_top     = "A" in self.graph.nodes
        a_in_sub     = "A" in self.group.subgraph.nodes
        self.assertTrue(
            a_in_top or a_in_sub,
            "Node 'A' is not reachable after expand_node",
        )

        b_in_top     = "B" in self.graph.nodes
        b_in_sub     = "B" in self.group.subgraph.nodes
        self.assertTrue(
            b_in_top or b_in_sub,
            "Node 'B' is not reachable after expand_node",
        )

        # The group itself must still exist.
        self.assertIn(self.group.label, self.graph.nodes)

        # Parent relationship must still point to the group.
        node_a = (
            self.graph.nodes["A"] if a_in_top
            else self.group.subgraph.nodes["A"]
        )
        node_b = (
            self.graph.nodes["B"] if b_in_top
            else self.group.subgraph.nodes["B"]
        )
        self.assertEqual(_parent_label(node_a), self.group.label)
        self.assertEqual(_parent_label(node_b), self.group.label)

        # The original A→B edge must be present somewhere in the hierarchy.
        all_e = _all_edges(self.graph)
        self.assertIn(
            ("A", "out", "B", "inp"),
            all_e,
            f"Edge A.out→B.inp not found after expand. All edges: {all_e}",
        )

    # ------------------------------------------------------------------
    # collapse_node
    # ------------------------------------------------------------------

    def test_collapse_node(self):
        """
        ``collapse_node`` sets ``group.expanded = False`` and restores the
        graph to the same observable state it was in just after
        ``group_nodes`` returned.
        """
        expand_node(self.graph, self.group.label)
        collapse_node(self.graph, self.group.label)

        # Expanded flag cleared.
        self.assertFalse(self.group.expanded)

        # Group still present at top level.
        self.assertIn(self.group.label, self.graph.nodes)

        # Top-level edge set must match the post-grouping baseline.
        top_edges_after_collapse = [
            (e.source, e.sourceHandle, e.target, e.targetHandle)
            for e in self.graph.edges
        ]
        self.assertEqual(
            sorted(top_edges_after_collapse),
            sorted(self.top_edges_after_group),
            f"Top-level edges after collapse do not match post-group state.\n"
            f"  expected : {sorted(self.top_edges_after_group)}\n"
            f"  got      : {sorted(top_edges_after_collapse)}",
        )

        # Full edge set (all levels) must also match.
        all_e_after  = set(_all_edges(self.graph))
        self.assertEqual(
            all_e_after,
            self.edges_after_group,
            f"All-level edges after collapse do not match post-group state.\n"
            f"  expected : {self.edges_after_group}\n"
            f"  got      : {all_e_after}",
        )

    # ------------------------------------------------------------------
    # collapse_removes_inner_edges
    # ------------------------------------------------------------------

    def test_collapse_removes_inner_edges(self):
        """
        After expand + collapse the observable edge state must match the
        post-grouping baseline regardless of where the edges live.

        For a group whose A→B and B→C edges are entirely internal, the
        top-level graph has no edges both before and after
        expand/collapse.  The two internal edges must be preserved inside
        the subgraph throughout.
        """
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

        # Record baseline immediately after grouping.
        baseline_all   = set(_all_edges(g))
        baseline_top   = [(e.source, e.sourceHandle, e.target, e.targetHandle)
                          for e in g.edges]

        # Both internal edges must be preserved somewhere in the hierarchy.
        self.assertIn(("A", "out", "B", "inp"), baseline_all,
                      f"Edge A→B missing after grouping. All: {baseline_all}")
        self.assertIn(("B", "out", "C", "inp"), baseline_all,
                      f"Edge B→C missing after grouping. All: {baseline_all}")

        expand_node(g, grp.label)

        # After expand both edges must still be reachable.
        all_e_expanded = set(_all_edges(g))
        self.assertIn(("A", "out", "B", "inp"), all_e_expanded,
                      f"Edge A→B missing after expand. All: {all_e_expanded}")
        self.assertIn(("B", "out", "C", "inp"), all_e_expanded,
                      f"Edge B→C missing after expand. All: {all_e_expanded}")

        collapse_node(g, grp.label)

        # After collapse the full edge set must match the post-group baseline.
        all_e_collapsed = set(_all_edges(g))
        self.assertEqual(
            all_e_collapsed,
            baseline_all,
            f"Edge set after collapse differs from post-group baseline.\n"
            f"  expected : {baseline_all}\n"
            f"  got      : {all_e_collapsed}",
        )

        # Top-level edges must also match.
        top_e_collapsed = [(e.source, e.sourceHandle, e.target, e.targetHandle)
                           for e in g.edges]
        self.assertEqual(
            sorted(top_e_collapsed),
            sorted(baseline_top),
            f"Top-level edges after collapse differ from baseline.\n"
            f"  expected : {sorted(baseline_top)}\n"
            f"  got      : {sorted(top_e_collapsed)}",
        )


class TestExpandLabelClash(unittest.TestCase):
    """Children are inlined by label, so a taken label must be refused."""

    def _graph_with_group(self):
        """A group holding ``A``→``B``, in a graph that also holds ``C``."""
        g = Graph()
        for label, ports in (("A", ("out",)), ("B", ("inp", "out"))):
            n = Node(label)
            for p in ports:
                (n.add_output if p == "out" else n.add_input)(p)
            g.add_node(n)
        c = Node("C")
        c.add_input("inp")
        g.add_node(c)
        g.add_edge(Edge("A", "out", "B", "inp"))
        g.add_edge(Edge("B", "out", "C", "inp"))
        return g, g.group_nodes(["A", "B"])

    def test_expand_refuses_a_child_label_already_taken(self):
        g, grp = self._graph_with_group()
        # A stranger moves in under a child's name.  Expanding would inline the
        # child by label, find the name taken, and silently drop it — and the
        # later collapse would then delete the stranger instead.
        impostor = Node("A")
        impostor.add_output("out")
        g.nodes["A"] = impostor

        with self.assertRaises(ValueError) as caught:
            expand_node(g, grp.label)

        self.assertIn("'A'", str(caught.exception))
        self.assertIn("shadow", str(caught.exception))
        self.assertFalse(grp.expanded, "a refused expand must change nothing")
        self.assertIs(g.nodes["A"], impostor)

    def test_a_group_node_may_not_be_shadowed_by_its_own_child(self):
        # The case that broke a real canvas: the group and one of its children
        # carry the same label, so collapse deletes the group node itself and
        # leaves its outgoing edges without a source.
        g, grp = self._graph_with_group()
        g.rename_node(grp.label, "A")

        with self.assertRaises(ValueError):
            expand_node(g, "A")

        self.assertIn("A", g.nodes)
        g.topological_sort()  # still orderable, i.e. still intact

    def test_expanding_twice_is_not_a_clash(self):
        # The children found at the top level on the second call are the very
        # objects just put there, which is identity, not a collision.
        g, grp = self._graph_with_group()
        expand_node(g, grp.label)
        expand_node(g, grp.label)

        self.assertTrue(grp.expanded)
        self.assertIn("A", g.nodes)
        self.assertIn("B", g.nodes)

        collapse_node(g, grp.label)
        self.assertEqual(set(g.nodes), {grp.label, "C"})
        g.topological_sort()


if __name__ == "__main__":
    unittest.main()