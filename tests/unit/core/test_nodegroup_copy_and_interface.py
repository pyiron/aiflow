"""
tests/unit/core/test_nodegroup_copy_and_interface.py
─────────────────────────────────────────────────────
Unit tests for two related features:

1. ``GroupNode.interface`` property — returns a dict describing all boundary
   input and output port aliases (internal node/port pairs).

2. ``GroupNode.copy()`` named-alias rebinding — when a list-based group has
   user-assigned boundary aliases (``wf.grp.input_aliases.foo = ...``), those
   aliases must survive a ``GroupNode.copy()`` call.

   Two distinct code paths exist in ``group_nodes()`` that populate the
   GroupNode's boundary metadata:

   - **Step 5** (cross-group edges): a downstream node outside the group
     reads from an internal node.  This writes to ``_output_boundaries`` but
     NOT to ``_exposed_output_map``.
   - **Step 6b** (last-child exposure): the topologically last child's output
     ports are always exposed.  This writes to BOTH ``_output_boundaries``
     AND ``_exposed_output_map``.

   Before the fix, ``copy()`` only consulted ``_exposed_output_map``, so
   aliases backed by step-5-only boundaries were silently dropped.
"""

from __future__ import annotations

import logging
import unittest

from aiflow.core import Workflow
from aiflow.core.node import GroupNode, as_function_node

# ── Module-level picklable node definitions ──────────────────────────────────


@as_function_node
def LoadData(path: str = "data.csv"):
    data = [1.0, 4.0, 9.0, 16.0, 25.0]
    return data


@as_function_node
def Sqrt(data: list = None):
    import math

    result = [math.sqrt(x) for x in (data or [])]
    return result


@as_function_node
def Mean(data: list = None):
    mean = sum(data) / len(data) if data else 0.0
    return mean


@as_function_node
def Report(report_label: str = "", value: float = 0.0):
    msg = f"{report_label}: {value:.4f}"
    return msg


@as_function_node
def Scale(x: float = 1.0, factor: float = 2.0):
    result = x * factor
    return result


# ── Helper ────────────────────────────────────────────────────────────────────


def _rebind_warnings(copy_fn):
    """
    Execute *copy_fn()* and return any "could not rebind" warning messages
    emitted during the call.
    """
    seen = []

    class _Catcher(logging.Handler):
        def emit(self, record):
            if (
                record.levelno == logging.WARNING
                and "could not rebind" in record.getMessage()
            ):
                seen.append(record.getMessage())

    handler = _Catcher()
    root = logging.getLogger()
    root.addHandler(handler)
    try:
        result = copy_fn()
    finally:
        root.removeHandler(handler)
    return result, seen


# ─────────────────────────────────────────────────────────────────────────────
# 1. GroupNode.interface
# ─────────────────────────────────────────────────────────────────────────────


class TestGroupNodeInterface(unittest.TestCase):
    """Tests for the ``GroupNode.interface`` property."""

    def test_empty_groupnode_interface(self):
        """A freshly created GroupNode with no boundary ports returns empty dicts."""
        gn = GroupNode(label="empty")
        iface = gn.interface
        self.assertEqual(iface, {"inputs": {}, "outputs": {}})

    def test_interface_from_group_nodes_step5(self):
        """
        Interface is populated for a GroupNode created via ``graph.group_nodes()``
        when a downstream node outside the group creates a cross-group edge
        (step-5 path: ``_output_boundaries`` set, ``_exposed_output_map`` NOT set).
        """
        wf = Workflow("wf")
        wf.load = LoadData(path="data.csv")
        wf.mean = Mean(data=wf.load.outputs.data)
        wf.report = Report(report_label="r", value=wf.mean.outputs.mean)

        # Group only load + mean; report stays outside → cross-group edge
        wf.preprocessing = [wf.load, wf.mean]

        gn = wf._graph.nodes["preprocessing"]
        iface = gn.interface

        # The cross-group edge created an output boundary for "mean"
        self.assertIn("mean", iface["outputs"])
        self.assertEqual(iface["outputs"]["mean"], ("mean", "mean"))

        # path was set to a non-default value so it is exposed as an input boundary
        wf2 = Workflow("wf2")
        wf2.load = LoadData(path="custom.csv")  # non-default → exposed
        wf2.mean = Mean(data=wf2.load.outputs.data)
        wf2.report = Report(report_label="r", value=wf2.mean.outputs.mean)
        wf2.preprocessing = [wf2.load, wf2.mean]
        iface2 = wf2._graph.nodes["preprocessing"].interface
        self.assertIn("path", iface2["inputs"])
        self.assertEqual(iface2["inputs"]["path"], ("load", "path"))

    def test_interface_from_group_nodes_step6b(self):
        """
        Interface is populated for a GroupNode created via ``graph.group_nodes()``
        when the last child's outputs are auto-exposed (step-6b path: both
        ``_output_boundaries`` and ``_exposed_output_map`` are set).
        """
        wf = Workflow("wf")
        wf.load = LoadData(path="data.csv")
        wf.mean = Mean(data=wf.load.outputs.data)
        # No external consumer of mean.outputs.mean → step-6b exposes it
        wf.preprocessing = [wf.load, wf.mean]

        gn = wf._graph.nodes["preprocessing"]
        iface = gn.interface

        self.assertIn("mean", iface["outputs"])
        self.assertEqual(iface["outputs"]["mean"], ("mean", "mean"))

    def test_interface_shows_named_aliases_after_copy(self):
        """
        After ``GroupNode.copy()``, the returned GroupNode's ``interface``
        shows the named aliases pointing to the correct INTERNAL nodes.
        """
        wf = Workflow("wf")
        wf.load = LoadData(path="data.csv")
        wf.mean = Mean(data=wf.load.outputs.data)
        wf.report = Report(report_label="r", value=wf.mean.outputs.mean)
        wf.preprocessing = [wf.load, wf.mean]
        wf.preprocessing.input_aliases.file_path = wf.load.inputs.path
        wf.preprocessing.output_aliases.mean_value = wf.mean.outputs.mean

        wf2 = Workflow("wf2")
        wf2.prep = wf.preprocessing.copy()

        iface = wf2.prep.interface
        # Named aliases must map to the internal subgraph node, not "preprocessing"
        self.assertEqual(iface["inputs"]["file_path"], ("load", "path"))
        self.assertEqual(iface["outputs"]["mean_value"], ("mean", "mean"))

    def test_interface_via_group_node_decorator(self):
        """
        A GroupNode created by the ``@group_node`` decorator also exposes
        its boundary ports through ``interface``.
        """
        from aiflow.core.groups import group_node

        @group_node("mean")
        def preprocessing(file_path="data.csv"):
            wf = Workflow("inner")
            wf.load = LoadData(path=file_path)
            wf.mean = Mean(data=wf.load.outputs.data)
            return wf.mean

        node = preprocessing()
        iface = node.interface
        self.assertIn("file_path", iface["inputs"])
        self.assertIn("mean", iface["outputs"])


# ─────────────────────────────────────────────────────────────────────────────
# 2. GroupNode.copy() — named alias rebinding
# ─────────────────────────────────────────────────────────────────────────────


class TestGroupNodeCopyAliasRebinding(unittest.TestCase):
    """Tests for alias rebinding in ``GroupNode.copy()``."""

    # ── Step-6b case (alias backed by _exposed_output_map) ───────────────────

    def test_output_alias_rebound_step6b(self):
        """
        Output alias is correctly rebound when the boundary port was created
        via step-6b (last-child auto-exposure, present in both
        ``_output_boundaries`` and ``_exposed_output_map``).
        """
        wf = Workflow("wf")
        wf.load = LoadData(path="data.csv")
        wf.mean = Mean(data=wf.load.outputs.data)
        # No external consumer → step-6b exposes mean.outputs.mean
        wf.preprocessing = [wf.load, wf.mean]
        wf.preprocessing.output_aliases.result = wf.mean.outputs.mean

        wf2 = Workflow("wf2")
        copy_fn = lambda: wf.preprocessing.copy()  # noqa: E731
        gn, warnings = _rebind_warnings(copy_fn)
        wf2.prep = gn

        self.assertEqual(warnings, [], "Expected no rebind warnings")
        self.assertIn("result", wf2.prep.outputs.ports)

    # ── Step-5 case (alias backed by _output_boundaries only) ────────────────

    def test_output_alias_rebound_step5_cross_group_edge(self):
        """
        Output alias is correctly rebound when the boundary port was created
        via a cross-group edge (step-5 only: in ``_output_boundaries`` but NOT
        in ``_exposed_output_map``).  This was the regression fixed by the
        dual-lookup in ``GroupNode.copy()``.
        """
        wf = Workflow("wf")
        wf.load = LoadData(path="data.csv")
        wf.mean = Mean(data=wf.load.outputs.data)
        wf.report = Report(report_label="r", value=wf.mean.outputs.mean)

        # report is OUTSIDE the group → cross-group edge mean/mean → report/value
        wf.preprocessing = [wf.load, wf.mean]
        wf.preprocessing.output_aliases.mean_value = wf.mean.outputs.mean

        wf2 = Workflow("wf2")
        gn, warnings = _rebind_warnings(lambda: wf.preprocessing.copy())
        wf2.prep = gn

        self.assertEqual(warnings, [], "Expected no rebind warnings for step-5 alias")
        self.assertIn("mean_value", wf2.prep.outputs.ports)

    def test_input_alias_rebound_step5_cross_group_edge(self):
        """
        Input alias is correctly rebound when the boundary port was created
        via a cross-group edge feeding INTO the group (step-5 input path).
        """
        wf = Workflow("wf")
        wf.source = Scale(x=1.0, factor=3.0)
        wf.mean = Mean(data=wf.source.outputs.result)

        # source.outputs.result → mean.inputs.data is an internal edge;
        # source is inside the group, nothing feeds source from outside.
        # We'll test the named input alias on the boundary input port.
        wf.preprocessing = [wf.mean]
        wf.preprocessing.input_aliases.raw_data = wf.mean.inputs.data

        wf2 = Workflow("wf2")
        gn, warnings = _rebind_warnings(lambda: wf.preprocessing.copy())
        wf2.prep = gn

        self.assertEqual(warnings, [], "Expected no rebind warnings for input alias")
        self.assertIn("raw_data", wf2.prep.inputs.ports)

    # ── No-warning contract ───────────────────────────────────────────────────

    def test_copy_emits_no_rebind_warnings_with_named_aliases(self):
        """
        Full tutorial scenario: preprocessing group has both a named input alias
        (file_path) and a named output alias (mean_value), and a downstream node
        (report) outside the group triggers the step-5 cross-group edge.
        No "could not rebind" warnings should be emitted.
        """
        wf = Workflow("wf")
        wf.load = LoadData(path="data.csv")
        wf.sqrt = Sqrt(data=wf.load.outputs.data)
        wf.mean = Mean(data=wf.sqrt.outputs.result)
        wf.report = Report(report_label="r", value=wf.mean.outputs.mean)

        wf.preprocessing = [wf.load, wf.sqrt, wf.mean]
        wf.preprocessing.input_aliases.file_path = wf.load.inputs.path
        wf.preprocessing.output_aliases.mean_value = wf.mean.outputs.mean

        wf2 = Workflow("wf2")
        gn, warnings = _rebind_warnings(lambda: wf.preprocessing.copy())
        wf2.prep = gn

        self.assertEqual(warnings, [])
        self.assertIn("file_path", wf2.prep.inputs.ports)
        self.assertIn("mean_value", wf2.prep.outputs.ports)

    # ── Correctness: run the copied group ─────────────────────────────────────

    def test_copy_runs_correctly_after_alias_rebinding(self):
        """
        The copied group executes correctly and produces the expected result
        via the named output alias.
        """
        wf = Workflow("wf")
        wf.load = LoadData(path="data.csv")
        wf.mean = Mean(data=wf.load.outputs.data)
        wf.report = Report(report_label="r", value=wf.mean.outputs.mean)

        wf.preprocessing = [wf.load, wf.mean]
        wf.preprocessing.input_aliases.file_path = wf.load.inputs.path
        wf.preprocessing.output_aliases.mean_value = wf.mean.outputs.mean

        wf2 = Workflow("wf2")
        wf2.prep = wf.preprocessing.copy()
        wf2.scaler = Scale(x=wf2.prep.outputs.mean_value, factor=2.0)

        result = wf2.run()
        # [1,4,9,16,25] → mean = 11.0 → scaled × 2 = 22.0
        self.assertAlmostEqual(result["scaler"]["result"], 22.0)

    def test_copy_boundary_input_sets_internal_value(self):
        """
        Setting a value on the copied group's named input boundary port
        propagates into the internal subgraph during execution.
        """
        wf = Workflow("wf")
        wf.load = LoadData(path="data.csv")
        wf.mean = Mean(data=wf.load.outputs.data)
        wf.report = Report(report_label="r", value=wf.mean.outputs.mean)

        wf.preprocessing = [wf.load, wf.mean]
        wf.preprocessing.input_aliases.file_path = wf.load.inputs.path
        wf.preprocessing.output_aliases.mean_value = wf.mean.outputs.mean

        wf2 = Workflow("wf2")
        wf2.prep = wf.preprocessing.copy()
        wf2.prep.inputs.file_path.value = "other.csv"
        wf2.scaler = Scale(x=wf2.prep.outputs.mean_value)

        # Should run without error; internal load node picks up the new path
        result = wf2.run()
        self.assertIsNotNone(result)

    # ── Independence ──────────────────────────────────────────────────────────

    def test_copy_is_independent_from_original(self):
        """
        Modifying the copied group's input value does not affect the original
        workflow's node values.
        """
        wf = Workflow("wf")
        wf.load = LoadData(path="data.csv")
        wf.mean = Mean(data=wf.load.outputs.data)
        wf.report = Report(report_label="r", value=wf.mean.outputs.mean)

        wf.preprocessing = [wf.load, wf.mean]
        wf.preprocessing.input_aliases.file_path = wf.load.inputs.path
        wf.preprocessing.output_aliases.mean_value = wf.mean.outputs.mean

        wf2 = Workflow("wf2")
        wf2.prep = wf.preprocessing.copy()

        original_path = wf.load.inputs.path.value
        wf2.prep.inputs.file_path.value = "completely_different.csv"

        self.assertEqual(wf.load.inputs.path.value, original_path)
        self.assertNotEqual(wf2.prep.inputs.file_path.value, original_path)

    def test_two_copies_are_independent(self):
        """
        Two copies of the same group are mutually independent.
        """
        wf = Workflow("wf")
        wf.load = LoadData(path="data.csv")
        wf.mean = Mean(data=wf.load.outputs.data)
        wf.report = Report(report_label="r", value=wf.mean.outputs.mean)

        wf.preprocessing = [wf.load, wf.mean]
        wf.preprocessing.input_aliases.file_path = wf.load.inputs.path
        wf.preprocessing.output_aliases.mean_value = wf.mean.outputs.mean

        wf3 = Workflow("wf3")
        wf3.prep_a = wf.preprocessing.copy()
        wf3.prep_b = wf.preprocessing.copy()

        wf3.prep_a.inputs.file_path.value = "a.csv"
        wf3.prep_b.inputs.file_path.value = "b.csv"

        self.assertEqual(wf3.prep_a.inputs.file_path.value, "a.csv")
        self.assertEqual(wf3.prep_b.inputs.file_path.value, "b.csv")

    # ── Copy without any named aliases ────────────────────────────────────────

    def test_copy_without_named_aliases(self):
        """
        Copying a group that has no named aliases works silently and the
        auto-exposed boundary ports are preserved.
        """
        wf = Workflow("wf")
        wf.load = LoadData(path="data.csv")
        wf.mean = Mean(data=wf.load.outputs.data)
        wf.preprocessing = [wf.load, wf.mean]
        # No named aliases set

        wf2 = Workflow("wf2")
        gn, warnings = _rebind_warnings(lambda: wf.preprocessing.copy())
        wf2.prep = gn

        self.assertEqual(warnings, [])
        # Auto-exposed ports should still be present
        self.assertTrue(
            len(wf2.prep.inputs.ports) > 0 or len(wf2.prep.outputs.ports) > 0,
            "Expected at least one auto-exposed boundary port",
        )


if __name__ == "__main__":
    unittest.main()
