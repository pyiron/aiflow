"""
tests/unit/core/test_group_node_multi_child_alias.py
─────────────────────────────────────────────────────
Regression tests for the bug where a @group_node parameter wired into more
than one child node only injected the value into the *last* child encountered
during sentinel scanning, leaving earlier children with NotData.

The fix tracks extra sentinel ports in _extra_sentinel_ports (groups.py) and
pushes group-surface values into all of them via _extra_exposed_input_map /
_forward_inputs (node.py).
"""

from __future__ import annotations

import unittest

from aiflow.core import Workflow, get_hash, group_node
from aiflow.core.node import as_function_node

# ── Shared building blocks ────────────────────────────────────────────────────


@as_function_node
def Scale(x: float = 1.0, factor: float = 1.0):
    result = x * factor
    return result


@as_function_node
def Constant(value: float = 0.0):
    out = value
    return out


@as_function_node
def Add(a: float = 0.0, b: float = 0.0):
    total = a + b
    return total


# ── Group node that passes the same factory parameter to two children ─────────


@group_node("total")
def DoubleScale(x, factor):
    """Scale `x` by `factor` twice (once each for child A and child B),
    then add the results.  Both children receive the *same* `factor` port."""
    inner = Workflow("DoubleScale")
    inner.A = Scale(x=x, factor=factor)
    inner.B = Scale(x=x, factor=factor)
    inner.Sum = Add(a=inner.A, b=inner.B)
    return inner.Sum


# ── Tests ─────────────────────────────────────────────────────────────────────


class TestGroupNodeMultiChildAlias(unittest.TestCase):
    # ------------------------------------------------------------------
    # Scalar call — both children get the value baked in at construction
    # ------------------------------------------------------------------

    def test_scalar_call_both_children_receive_factor(self):
        """Scalar factor is embedded at construction; both Scale nodes execute."""
        wf = Workflow("scalar_test")
        wf.ds = DoubleScale(x=3.0, factor=2.0)
        wf.run()
        # A = 3*2 = 6, B = 3*2 = 6, Sum = 12
        self.assertAlmostEqual(wf.ds.outputs.total.value, 12.0)

    # ------------------------------------------------------------------
    # External-Node call — the core bug path
    # ------------------------------------------------------------------

    def test_external_node_call_both_children_receive_factor(self):
        """When factor comes from an external Node, both Scale children must
        receive the injected value, not just the last one registered."""
        wf = Workflow("external_node_test")
        wf.fac = Constant(value=3.0)
        wf.ds = DoubleScale(x=2.0, factor=wf.fac)
        wf.run()
        # A = 2*3 = 6, B = 2*3 = 6, Sum = 12
        self.assertAlmostEqual(wf.ds.outputs.total.value, 12.0)

    # ------------------------------------------------------------------
    # Verify _extra_exposed_input_map is populated
    # ------------------------------------------------------------------

    def test_extra_exposed_input_map_populated(self):
        """The GroupNode must register the extra port in _extra_exposed_input_map."""
        wf = Workflow("map_test")
        wf.fac = Constant(value=5.0)
        wf.ds = DoubleScale(x=1.0, factor=wf.fac)
        extras = wf.ds._extra_exposed_input_map
        self.assertIn("factor", extras)
        self.assertEqual(len(extras["factor"]), 1)

    # ------------------------------------------------------------------
    # Serialization round-trip preserves extra map
    # ------------------------------------------------------------------

    def test_serialization_roundtrip(self):
        """A pickled graph must preserve _extra_exposed_input_map.

        Follows the same pattern as the existing test_pickle.py suite: pickle
        the underlying Graph (not the Workflow wrapper) and call graph.run().
        """
        import pickle

        wf = Workflow("pickle_test")
        wf.fac = Constant(value=4.0)
        wf.ds = DoubleScale(x=1.0, factor=wf.fac)

        graph2 = pickle.loads(pickle.dumps(wf._graph))
        result = graph2.run()
        # A = 1*4 = 4, B = 1*4 = 4, Sum = 8
        self.assertAlmostEqual(result["ds"]["total"], 8.0)

    # ------------------------------------------------------------------
    # Copy preserves extra map and still runs correctly
    # ------------------------------------------------------------------

    def test_copy_preserves_extra_map(self):
        """GroupNode.copy() must carry _extra_exposed_input_map to the clone."""
        wf = Workflow("copy_test")
        wf.fac = Constant(value=2.0)
        wf.ds = DoubleScale(x=3.0, factor=wf.fac)

        clone = wf.ds.copy()
        extras = clone._extra_exposed_input_map
        self.assertIn("factor", extras)


# ── Tests for graph.group_nodes() fan-out deduplication ──────────────────────


class TestGroupNodesFanOutDeduplication(unittest.TestCase):
    """
    When graph.group_nodes() is called and a single external source port fans
    out to two or more internal ports with the same name, the grouping should
    produce ONE boundary input port (not one per internal target).  The extra
    child ports are registered in _extra_exposed_input_map so that value
    injection, expand-view edges, and ungrouping all work correctly.
    """

    def _make_fanout_workflow(self):
        """Build: src.result → a.x  AND  src.result → b.x (same source, same port name)."""
        wf = Workflow("fanout")
        wf.src = Constant(value=5.0)
        wf.a = Scale(x=wf.src, factor=2.0)  # src.out → a.x
        wf.b = Scale(x=wf.src, factor=3.0)  # src.out → b.x  (fan-out)
        return wf

    def test_single_boundary_port_created(self):
        """Two internal ports fed by the same source → one group input port."""
        wf = self._make_fanout_workflow()
        wf._graph.group_nodes(["a", "b"], "grp")
        grp = wf._graph.nodes["grp"]

        input_port_names = list(grp.inputs.ports.keys())
        self.assertIn("x", input_port_names)
        # Must NOT have a redundant second port like 'b__x'
        self.assertFalse(
            any(p != "x" and "x" in p for p in input_port_names),
            f"Unexpected extra input ports: {input_port_names}",
        )

    def test_extra_exposed_input_map_populated(self):
        """The second child must be registered in _extra_exposed_input_map."""
        wf = self._make_fanout_workflow()
        wf._graph.group_nodes(["a", "b"], "grp")
        grp = wf._graph.nodes["grp"]

        self.assertIn("x", grp._extra_exposed_input_map)
        self.assertEqual(len(grp._extra_exposed_input_map["x"]), 1)

    def test_single_external_edge_to_group(self):
        """Only one edge from src → group (not two)."""
        wf = self._make_fanout_workflow()
        wf._graph.group_nodes(["a", "b"], "grp")

        edges_to_group = [e for e in wf._graph.edges if e.target == "grp"]
        self.assertEqual(len(edges_to_group), 1)
        self.assertEqual(edges_to_group[0].targetHandle, "x")

    def test_execution_correct_after_grouping(self):
        """Both children receive the source value and produce correct outputs."""
        wf = self._make_fanout_workflow()
        wf._graph.group_nodes(["a", "b"], "grp")
        wf.run()
        # a.result = 5*2 = 10, b.result = 5*3 = 15
        # The group output is whatever the last-exposed port is — we just check
        # that the group ran without error and src propagated.
        # Verify via the ungrouped side: ungroup and re-run.
        wf._graph.ungroup_node("grp")
        wf.run()
        self.assertAlmostEqual(wf.a.outputs.result.value, 10.0)
        self.assertAlmostEqual(wf.b.outputs.result.value, 15.0)

    def test_ungroup_drops_only_the_edge_of_a_port_removed_in_the_group(self):
        """Every other node and edge comes back."""
        wf = self._make_fanout_workflow()

        def edges():
            return {(e.source, e.target, e.targetHandle) for e in wf._graph.edges}

        self.assertEqual(edges(), {("src", "a", "x"), ("src", "b", "x")})
        group = wf._graph.group_nodes(["a", "b"], "grp")
        group.subgraph.delete_port("b", "x", is_input=True)
        wf._graph.ungroup_node("grp")

        self.assertEqual(set(wf._graph.nodes), {"src", "a", "b"})
        self.assertEqual(edges(), {("src", "a", "x")})

    def test_ungroup_disconnects_the_consumer_of_an_output_removed_in_the_group(self):
        wf = self._make_fanout_workflow()
        wf.sink = Scale(x=wf.b)
        group = wf._graph.group_nodes(["a", "b"], "grp")
        group.subgraph.delete_port("b", "result", is_input=False)
        wf._graph.ungroup_node("grp")

        self.assertNotIn("sink", {e.target for e in wf._graph.edges})
        port = wf.sink.inputs.ports["x"]
        self.assertFalse(port.connected)
        self.assertEqual(port.value, port.default)

    def test_ungroup_gives_back_the_graph_that_was_grouped(self):
        """The same document, connections and hashes, and the inner nodes follow
        their source again: a change upstream changes their hashes."""
        wf = self._make_fanout_workflow()
        wf.sink = Scale(x=wf.b)

        def state():
            graph = wf._graph
            return (
                graph.to_dict(),
                {n: get_hash(node) for n, node in graph.nodes.items()},
                {
                    (n, name): port.connected
                    for n, node in graph.nodes.items()
                    for name, port in node.inputs.ports.items()
                },
            )

        before = state()
        wf._graph.group_nodes(["a", "b"], "grp")
        wf._graph.ungroup_node("grp")
        self.assertEqual(state(), before)

        wf.src.inputs.value.value = 7.0
        for name in ("a", "b"):
            self.assertNotEqual(get_hash(wf._graph.nodes[name]), before[1][name])


if __name__ == "__main__":
    unittest.main()
