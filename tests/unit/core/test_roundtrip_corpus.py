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

import numpy as np
import pytest

from aiflow.core import Workflow
from aiflow.core.groups import GroupNode
from aiflow.core.node import Node, as_function_node
from fixtures.nodes import (
    Add,
    AddGroup,
    ContainerDefaults,
    FloatZeroDefault,
    Mul,
    MulAddGroup,
    ZeroDefault,
    ZeroDefaultGroup,
)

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


def _exact(values: dict) -> dict:
    """The values with their types and the sign of a zero: ``False``, ``0`` and
    ``0.0`` are equal, and are three different inputs."""
    return {label: (type(v), repr(v)) for label, v in values.items()}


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
    ``GroupNode`` subgraphs; and the same storage switch
    (``Workflow.storage_enabled``).
    """
    diffs: list[str] = []
    if g1._recording_enabled != g2._recording_enabled:
        diffs.append(
            f"storage switch {g1._recording_enabled} != {g2._recording_enabled}"
        )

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
        if va != vb or _exact(va) != _exact(vb):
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


def _wf_storage_off():
    wf = _wf_chain()
    wf.storage_enabled = False
    return wf


def _wf_equal_to_default():
    """Inputs that compare equal to their port's default and are not it."""
    wf = Workflow("equal_to_default")
    wf.zero = ZeroDefault(x=False)
    wf.negative = FloatZeroDefault(x=-0.0)
    wf.containers = ContainerDefaults(items=[False], mapping={"a": 1.0})
    wf.group = ZeroDefaultGroup(x=0.0)
    return wf


CORPUS = {
    "equal_to_default": _wf_equal_to_default,
    "chain": _wf_chain,
    "with_group": _wf_group,
    "multi_out_group": _wf_multi_output_group,
    "higher_order": _wf_higher_order,
    "storage_off": _wf_storage_off,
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


@pytest.mark.parametrize(
    "value",
    [np.int64(0), np.float64(0.0), np.array([0])],
    ids=["np_int", "np_float", "size1_array"],
)
@pytest.mark.xfail(
    strict=True,
    reason="an exported numpy value is its repr, which the exported file cannot "
    "load: an exported workflow reloads to an equal graph",
)
def test_an_exported_numpy_value_that_equals_the_default_reloads_as_itself(value):
    wf = Workflow("w")
    wf.n = ZeroDefault(x=value)
    with tempfile.TemporaryDirectory() as td:
        wf2 = Workflow.load(wf.save(td))
    ok, diffs = graph_iso(wf._graph, wf2._graph)
    assert ok, diffs


class TestHasExplicitDefaultAfterFactoryCall(unittest.TestCase):
    """A factory-GroupNode boundary port sitting at its default must not enter
    the node hash, so that adding a defaulted parameter to a factory does not
    invalidate DB entries written before that parameter existed.

    ``_clear_sentinels`` marks *every* factory parameter that has a default as
    explicitly defaulted, which forces it into the hash.  That makes the hash a
    function of the factory signature rather than of the values: when ``Lammps``
    gained ``piston_species=None``, existing callers that never mention that
    parameter started hashing differently, so DB entry 226 stopped matching
    after a workflow save+reload.

    The fix lives in ``core/groups.py`` ``WorkflowGroupFactory.__call__``: after
    ``_clear_sentinels``, clear ``_has_explicit_default`` on any boundary port
    whose value still equals its default.  Call syntax is deliberately not part
    of the rule — ``AddGroup()`` and ``AddGroup(x=0.0)`` compute the same thing
    and must hash the same (see ``test_group_hashing.py``).
    """

    def test_non_default_port_stays_in_the_hash(self):
        """A port set away from its default keeps _has_explicit_default=True."""
        wf = Workflow("t")
        wf.grp = AddGroup(x=3.0, y=4.0)

        port_x = wf.grp.inputs.ports.get("x")
        self.assertIsNotNone(port_x)
        self.assertNotEqual(port_x.value, port_x.default)
        self.assertTrue(
            getattr(port_x, "_has_explicit_default", False),
            "Port 'x' holds a non-default value and must stay in the hash.",
        )

    def test_default_valued_port_has_explicit_default_false(self):
        """A port left at its factory default has _has_explicit_default=False.

        Calling ``MulAddGroup(x=3.0, y=4.0)`` without ``z`` simulates a caller
        written against the schema that predates ``z``.
        """
        wf = Workflow("t")
        wf.grp = MulAddGroup(x=3.0, y=4.0)

        port_z = wf.grp.inputs.ports.get("z")
        self.assertIsNotNone(port_z, "Port 'z' should exist in MulAddGroup")
        self.assertEqual(
            port_z.value, port_z.default, "Port 'z' should be at its factory default"
        )
        self.assertFalse(
            getattr(port_z, "_has_explicit_default", True),
            "Port 'z' is at its factory default; _has_explicit_default must be "
            "False so it is excluded from the hash.  This is the groups.py fix "
            "for the schema-evolution hash bug.",
        )

    def test_default_valued_port_excluded_from_hash(self):
        """A port at its default must not appear in the hash JSON at all."""
        from aiflow.core.identity import node_inputs_to_jsongroup

        wf = Workflow("t")
        wf.grp = MulAddGroup(x=3.0, y=4.0)  # z left at its default

        jg = node_inputs_to_jsongroup(wf.grp)
        self.assertNotIn(
            "z",
            jg.data,
            "Port 'z' (at its factory default) must not appear in the hash "
            "JSON, so a caller predating 'z' hashes identically.",
        )

    def test_adding_a_defaulted_parameter_preserves_the_hash(self):
        """The end-to-end invariant: the hash ignores ports left at default.

        ``MulAddGroup(x, y, z=0.0)`` must hash the same as a hypothetical
        two-parameter ``AddGroup``-style call would have, i.e. the presence of
        the extra defaulted port 'z' contributes nothing.
        """
        from aiflow.core.identity import node_inputs_to_jsongroup

        wf = Workflow("t")
        wf.with_z = MulAddGroup(x=3.0, y=4.0, z=0.0)  # z explicitly at default
        wf.without_z = MulAddGroup(x=3.0, y=4.0)  # z omitted

        self.assertEqual(
            node_inputs_to_jsongroup(wf.with_z).data,
            node_inputs_to_jsongroup(wf.without_z).data,
            "Passing a parameter at its default must not change the hash "
            "inputs; otherwise call syntax leaks into node identity.",
        )


if __name__ == "__main__":
    unittest.main()
