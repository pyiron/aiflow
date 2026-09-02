"""
tests/unit/core/test_roundtrip_corpus.py
────────────────────────────────────────
Empirical backing for **Proposition 2** (code–graph round-trip soundness) from
``docs/publication_concept.md``:

    For every workflow *w* in a representative corpus,
        load(save(w))  is graph-isomorphic to  w      (structural soundness)
        run(load(save(w))) == run(w)                  (semantic soundness)

This is the corpus-level check the concept doc recommends running in CI, as
opposed to validating on *every* ``save()`` call (which would re-execute the
emitted source on each save — see the "Round-trip test" section of the doc).

The reusable helper ``graph_iso`` compares two graphs up to the deterministic
label-renaming allowed by assumption (A3): node set, node class, per-node
unconnected input-port values, and the full edge-tuple set — recursing into
``GroupNode`` subgraphs.

NOTE: this module deliberately does NOT use ``from __future__ import
annotations``. Stringizing annotations turns a ``: Node`` higher-order port into
the string ``"Node"``, which the self-edge injection in
``graph._execute_nodes`` can fail to resolve — breaking execution of the
"higher-order" corpus member.
"""

import tempfile
import unittest

from core import Workflow
from core.node import Node, as_function_node
from core.groups import GroupNode

from fixtures.nodes import Add, Mul, AddGroup, MulAddGroup


# =========================================================================== #
#  Reusable structural-isomorphism helper                                       #
# =========================================================================== #


def _node_class_path(node) -> str:
    """Fully-qualified class identity of a node (module + qualname)."""
    cls = type(node)
    return f"{cls.__module__}.{cls.__qualname__}"


def _input_values(node) -> dict:
    """Map of unconnected input-port label -> value.

    Connected ports get their value from an edge at run time, so only
    unconnected ports carry standalone state that must survive a round-trip.
    """
    ports = node.inputs.ports
    items = ports.items() if hasattr(ports, "items") else ports
    return {
        label: port.value
        for label, port in items
        if not getattr(port, "connected", False)
    }


def _edge_tuples(graph) -> set:
    """Every edge (recursively, including subgraphs) as a hashable 4-tuple."""
    result = set()
    for e in graph.edges:
        result.add((e.source, e.sourceHandle, e.target, e.targetHandle))
    for node in graph.nodes.values():
        if isinstance(node, GroupNode):
            result |= _edge_tuples(node.subgraph)
    return result


def graph_iso(g1, g2) -> tuple[bool, list[str]]:
    """Return ``(is_isomorphic, differences)`` for two graphs.

    Structural isomorphism up to assumption (A3): identical node labels, node
    classes, unconnected input-port values, and edge tuples, recursing into
    ``GroupNode`` subgraphs.
    """
    diffs: list[str] = []

    n1, n2 = set(g1.nodes.keys()), set(g2.nodes.keys())
    if n1 != n2:
        diffs.append(f"node labels differ: {n1 ^ n2}")
        return False, diffs

    for label in n1:
        a, b = g1.nodes[label], g2.nodes[label]
        if _node_class_path(a) != _node_class_path(b):
            diffs.append(
                f"{label}: class {_node_class_path(a)} != {_node_class_path(b)}"
            )
        va, vb = _input_values(a), _input_values(b)
        if va != vb:
            diffs.append(f"{label}: input values {va} != {vb}")
        if isinstance(a, GroupNode) and isinstance(b, GroupNode):
            ok, sub = graph_iso(a.subgraph, b.subgraph)
            if not ok:
                diffs += [f"{label}/{d}" for d in sub]

    e1, e2 = _edge_tuples(g1), _edge_tuples(g2)
    if e1 != e2:
        diffs.append(f"edges differ: {e1 ^ e2}")

    return (not diffs), diffs


# =========================================================================== #
#  Higher-order (self-edge) corpus member — must be module-level to serialize   #
# =========================================================================== #


@as_function_node("y")
def Linear(x: float = 0.0, slope: float = 1.0, intercept: float = 0.0):
    y = slope * x + intercept
    return y


@as_function_node("results")
def Evaluate(calculator: Node, x_values: list):
    """Higher-order node: pull *calculator* for every value in *x_values*."""
    results = []
    for x in x_values:
        calculator.inputs.x.value = x
        results.append(calculator.pull())
    return results


# =========================================================================== #
#  The corpus                                                                   #
# =========================================================================== #


def _wf_chain():
    wf = Workflow("chain")
    wf.add = Add(x=3.0, y=4.0)
    wf.mul = Mul(x=wf.add, y=2.0)
    return wf


def _wf_group():
    wf = Workflow("with_group")
    wf.grp = AddGroup(x=3.0, y=4.0)
    wf.tail = Mul(x=wf.grp.outputs.sum, y=10.0)
    return wf


def _wf_multi_output_group():
    wf = Workflow("multi_out_group")
    wf.grp = MulAddGroup(x=2.0, y=3.0, z=1.0)
    return wf


def _wf_higher_order():
    wf = Workflow("higher_order")
    wf.calc = Linear(slope=2.0, intercept=1.0)
    wf.eval = Evaluate(calculator=wf.calc, x_values=[0.0, 1.0, 2.0])
    return wf


CORPUS = {
    "chain": _wf_chain,
    "with_group": _wf_group,
    "multi_out_group": _wf_multi_output_group,
    "higher_order": _wf_higher_order,
}


# =========================================================================== #
#  Round-trip corpus test                                                       #
# =========================================================================== #


class TestRoundtripCorpus(unittest.TestCase):

    def test_structural_isomorphism(self):
        """load(save(w)) is graph-isomorphic to w for every corpus workflow."""
        for name, build in CORPUS.items():
            with self.subTest(workflow=name):
                wf = build()
                with tempfile.TemporaryDirectory() as td:
                    wf2 = Workflow.load(wf.save(td))
                ok, diffs = graph_iso(wf._graph, wf2._graph)
                self.assertTrue(ok, f"{name}: {diffs}")

    def test_semantic_soundness(self):
        """run(load(save(w))) == run(w) for every corpus workflow."""
        for name, build in CORPUS.items():
            with self.subTest(workflow=name):
                wf = build()
                original = wf.run()
                with tempfile.TemporaryDirectory() as td:
                    wf2 = Workflow.load(wf.save(td))
                self.assertEqual(wf2.run(), original, f"{name} output mismatch")

    def test_iso_helper_detects_difference(self):
        """graph_iso must actually distinguish non-isomorphic graphs."""
        wf_a = _wf_chain()
        wf_b = Workflow("chain")
        wf_b.add = Add(x=99.0, y=4.0)  # different unconnected input value
        wf_b.mul = Mul(x=wf_b.add, y=2.0)
        ok, diffs = graph_iso(wf_a._graph, wf_b._graph)
        self.assertFalse(ok)
        self.assertTrue(diffs)


if __name__ == "__main__":
    unittest.main()
