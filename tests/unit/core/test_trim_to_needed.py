"""
tests/unit/core/test_trim_to_needed.py
───────────────────────────────────────
Unit tests for Graph._can_restore_node and Graph._trim_to_needed.

These two methods implement the upstream-pruning optimisation: when a node has
store=True and its output already exists in storage, neither the node nor any of
its exclusive upstream ancestors need to execute.

Covers:
- _can_restore_node: False for nodes without store port, store=False,
  store=True but no HDF5 file present
- _can_restore_node: True for a node with a metadata-only DB entry (output_path=None)
- _trim_to_needed: no-op with no restorable nodes; no-op on empty list;
  prunes exclusive upstream of a restorable node; keeps shared ancestors
  when a non-restorable sibling also needs them; handles full restorable chain
- pull_node integration: upstream execute() is not called when the node
  above it is patched as restorable
- terminal node storage: store_node_in_database creates a DB entry with
  output_path=None when StorageSkippedWarning is raised; _handle_node_storage
  returns True for metadata-only entries; upstream nodes are pruned accordingly
"""

from __future__ import annotations

import unittest
from unittest.mock import MagicMock, patch

from aiflow.core import Edge, Graph, Node
from fixtures.nodes import Add

# =========================================================================== #
#  _can_restore_node                                                            #
# =========================================================================== #


class TestCanRestoreNode(unittest.TestCase):
    def setUp(self):
        self.g = Graph("test")

    def test_node_without_store_port_returns_false(self):
        n = Node("plain")
        n.add_output("out")
        self.g.add_node(n)
        self.assertFalse(self.g._can_restore_node(n))

    def test_node_with_store_false_returns_false(self):
        n = Add(store=False)
        self.g.add_node(n)
        self.assertFalse(self.g._can_restore_node(n))

    def test_node_with_store_true_but_no_file_returns_false(self):
        # No HDF5 file has ever been written — must not claim it's restorable.
        n = Add(store=True)
        self.g.add_node(n)
        self.assertFalse(self.g._can_restore_node(n))

    def test_exception_in_hash_computation_returns_false(self):
        # If get_hash raises, the method must return False
        # conservatively rather than propagating the exception.
        n = Add(store=True)
        self.g.add_node(n)
        with patch("aiflow.core.graph.get_hash", side_effect=RuntimeError("boom")):
            self.assertFalse(self.g._can_restore_node(n))


# =========================================================================== #
#  _trim_to_needed                                                              #
# =========================================================================== #


class TestTrimToNeeded(unittest.TestCase):
    # ── Helpers ───────────────────────────────────────────────────────────────

    def _chain(self, length: int) -> tuple[Graph, list[Node]]:
        """Build a linear chain A0 → A1 → … → A(length-1)."""
        g = Graph("chain")
        nodes = []
        for i in range(length):
            n = Add()
            g.add_node(n)
            nodes.append(n)
        for i in range(len(nodes) - 1):
            g.add_edge(Edge(nodes[i].label, "result", nodes[i + 1].label, "x"))
        return g, nodes

    # ── Edge cases ────────────────────────────────────────────────────────────

    def test_empty_list_returns_empty(self):
        g = Graph("empty")
        self.assertEqual(g._trim_to_needed([]), [])

    def test_no_restorable_nodes_returns_all(self):
        g, nodes = self._chain(3)
        ordered = g.topological_sort()
        with patch.object(g, "_can_restore_node", return_value=False):
            result = g._trim_to_needed(ordered)
        self.assertEqual([n.label for n in result], [n.label for n in ordered])

    # ── Single restorable node in chain ──────────────────────────────────────

    def test_restorable_middle_node_prunes_upstream(self):
        # Chain: A → B(restorable) → C
        # Expected after trim: [B, C]  — A is pruned
        g, (a, b, c) = self._chain(3)
        ordered = g.topological_sort()
        with patch.object(
            g, "_can_restore_node", side_effect=lambda n: n.label == b.label
        ):
            result = g._trim_to_needed(ordered)
        labels = [n.label for n in result]
        self.assertNotIn(a.label, labels)
        self.assertIn(b.label, labels)
        self.assertIn(c.label, labels)

    def test_restorable_leaf_only_returns_leaf(self):
        # Chain: A → B → C(restorable)
        # C is the target — only C needs to run (restoring it is the whole point).
        g, (a, b, c) = self._chain(3)
        ordered = g.topological_sort()
        with patch.object(
            g, "_can_restore_node", side_effect=lambda n: n.label == c.label
        ):
            result = g._trim_to_needed(ordered)
        labels = [n.label for n in result]
        self.assertNotIn(a.label, labels)
        self.assertNotIn(b.label, labels)
        self.assertIn(c.label, labels)

    # ── Shared ancestor ───────────────────────────────────────────────────────

    def test_shared_ancestor_kept_when_non_restorable_sibling_needs_it(self):
        # A feeds both B (restorable) and D (not restorable).
        # B and D both feed C.  A must be kept because D needs it.
        #
        #   A → B(restorable) → C
        #   A → D             → C
        g = Graph("shared")
        a = Add()
        g.add_node(a)
        b = Add()
        g.add_node(b)  # will be patched as restorable
        d = Add()
        g.add_node(d)
        c = Add()
        g.add_node(c)
        g.add_edge(Edge(a.label, "result", b.label, "x"))
        g.add_edge(Edge(a.label, "result", d.label, "x"))
        g.add_edge(Edge(b.label, "result", c.label, "x"))
        g.add_edge(Edge(d.label, "result", c.label, "y"))

        ordered = g.topological_sort()
        with patch.object(
            g, "_can_restore_node", side_effect=lambda n: n.label == b.label
        ):
            result = g._trim_to_needed(ordered)
        labels = [n.label for n in result]
        self.assertIn(a.label, labels, "A must be kept — D (non-restorable) needs it")
        self.assertIn(b.label, labels)
        self.assertIn(d.label, labels)
        self.assertIn(c.label, labels)

    def test_exclusive_ancestor_pruned_when_only_restorable_nodes_downstream(self):
        # A feeds only B (restorable). A has no other successors in the subset.
        # A must be pruned.
        g = Graph("exclusive")
        a = Add()
        g.add_node(a)
        b = Add()
        g.add_node(b)  # patched as restorable
        c = Add()
        g.add_node(c)
        g.add_edge(Edge(a.label, "result", b.label, "x"))
        g.add_edge(Edge(b.label, "result", c.label, "x"))

        ordered = g.topological_sort()
        with patch.object(
            g, "_can_restore_node", side_effect=lambda n: n.label == b.label
        ):
            result = g._trim_to_needed(ordered)
        labels = [n.label for n in result]
        self.assertNotIn(a.label, labels, "A is exclusive to B — should be pruned")

    # ── Full restorable chain ─────────────────────────────────────────────────

    def test_fully_restorable_chain_prunes_root(self):
        # A(restorable) → B(restorable) → C
        # B is restorable so it does NOT pull in A.
        # B is still included so _handle_node_storage can restore it for C.
        # Result: [B, C] — only A is pruned.
        g, (a, b, c) = self._chain(3)
        ordered = g.topological_sort()
        restorable = {a.label, b.label}
        with patch.object(
            g, "_can_restore_node", side_effect=lambda n: n.label in restorable
        ):
            result = g._trim_to_needed(ordered)
        labels = [n.label for n in result]
        self.assertNotIn(
            a.label, labels, "A must be pruned — B is restorable and won't need A"
        )
        self.assertIn(
            b.label, labels, "B stays in list so _handle_node_storage can restore it"
        )
        self.assertIn(c.label, labels)

    # ── Topological order preserved ───────────────────────────────────────────

    def test_output_preserves_topological_order(self):
        g, nodes = self._chain(4)
        # Patch middle node (index 1) as restorable — nodes 0 excluded
        mid = nodes[1]
        ordered = g.topological_sort()
        with patch.object(
            g, "_can_restore_node", side_effect=lambda n: n.label == mid.label
        ):
            result = g._trim_to_needed(ordered)
        # Verify result is a subsequence of the topological order
        order_labels = [n.label for n in ordered]
        result_labels = [n.label for n in result]
        positions = [order_labels.index(lbl) for lbl in result_labels]
        self.assertEqual(
            positions, sorted(positions), "Output must preserve topological order"
        )


# =========================================================================== #
#  Integration: pull_node skips upstream execution                             #
# =========================================================================== #


class TestPullNodeSkipsUpstream(unittest.TestCase):
    def test_upstream_execute_not_called_when_middle_node_restorable(self):
        # Chain: A → B(store=True, patched as restorable) → C
        # pull_node(C) should execute C and restore B but never execute A.
        g = Graph("pull_test")
        a = Add()
        g.add_node(a)
        b = Add(store=True)
        g.add_node(b)
        c = Add()
        g.add_node(c)
        g.add_edge(Edge(a.label, "result", b.label, "x"))
        g.add_edge(Edge(b.label, "result", c.label, "x"))

        # Set literal values so execution doesn't fail on unready inputs
        a.inputs.ports["x"].set_value(1.0)
        a.inputs.ports["y"].set_value(2.0)
        b.inputs.ports["y"].set_value(0.0)
        c.inputs.ports["y"].set_value(0.0)

        # Track whether A.execute() is called
        a_executed = []
        original_a_execute = a.execute

        def tracking_execute():
            a_executed.append(True)
            original_a_execute()

        a.execute = tracking_execute

        # Patch _can_restore_node so B appears restorable, and
        # _handle_node_storage so B's "restore" sets its output directly.
        def fake_restore(
            node,
            db=None,
            before_execution=True,
            verbose=False,
            logger=None,
            precomputed_hash=None,
            is_terminal=False,
        ):
            if node.label == b.label:
                node.outputs.ports["result"].set_value(3.0)
                return True
            return False

        with (
            patch.object(
                g, "_can_restore_node", side_effect=lambda n: n.label == b.label
            ),
            patch.object(g, "_handle_node_storage", side_effect=fake_restore),
        ):
            g.pull_node(c.label)

        self.assertEqual(
            a_executed,
            [],
            "A.execute() must not be called when B is restorable",
        )


# =========================================================================== #
#  Terminal node: metadata-only DB entry                                        #
# =========================================================================== #


class TestTerminalNodeStorage(unittest.TestCase):
    """Tests for nodes with store=True whose output cannot be pickled.

    Such nodes (e.g. plot nodes returning a matplotlib Figure) should be
    recorded in the DB with output_path=None so that on subsequent runs the
    system can (a) treat them as "done" and (b) prune their expensive upstream
    ancestors via _trim_to_needed.
    """

    # ── store_node_in_database falls back to metadata-only on pickle failure ──

    def test_store_node_in_database_creates_db_entry_when_output_unpicklable(self):
        """When store_node_outputs raises StorageSkippedWarning, db.create()
        must still be called with output_path=None."""
        from aiflow.core.storage.outputs import StorageSkippedWarning
        from aiflow.database.instance_database.node import store_node_in_database

        node = Add(store=True)
        node.inputs.ports["x"].set_value(1.0)
        node.inputs.ports["y"].set_value(2.0)
        node.outputs.ports["result"].set_value(3.0)

        mock_db = MagicMock()
        mock_db.create = MagicMock()

        with (
            patch(
                "aiflow.database.instance_database.node.store_node_outputs",
                side_effect=StorageSkippedWarning("cannot pickle"),
            ),
            patch(
                "aiflow.database.instance_database.node.get_hash",
                return_value="deadbeef" * 8,
            ),
        ):
            import warnings

            with warnings.catch_warnings(record=True):
                warnings.simplefilter("always")
                store_node_in_database(mock_db, node, store_outputs=True)

        mock_db.create.assert_called_once()
        node_data = mock_db.create.call_args[0][0]
        self.assertIsNone(
            node_data.output_path,
            "DB entry must have output_path=None when pickling failed",
        )

    # ── _can_restore_node treats metadata-only DB entry as restorable ─────────

    def test_can_restore_node_returns_true_for_metadata_only_db_entry(self):
        """A node with store=True whose DB entry has output_path=None is
        considered restorable — its execution can be skipped."""
        g = Graph("meta_test")
        n = Add(store=True)
        g.add_node(n)

        mock_db = MagicMock()
        mock_db_result = MagicMock()
        mock_db_result.output_path = None  # metadata-only
        mock_db_result.status = None  # a finished run, not a check-point
        mock_db.read.return_value = mock_db_result
        g._db = mock_db

        with patch("aiflow.core.graph.get_hash", return_value="deadbeef" * 8):
            result = g._can_restore_node(n)

        self.assertTrue(
            result,
            "_can_restore_node must return True for a metadata-only DB entry",
        )

    def test_can_restore_node_is_false_for_a_metadata_only_entry_with_consumers(self):
        """_can_restore_node must agree with _handle_node_storage.

        If it said "restorable" here, _trim_to_needed would prune this node's
        ancestors — and then _handle_node_storage would run the node anyway,
        with inputs nothing computed.
        """
        g = Graph("meta_consumer_test")
        a = Add(store=True)
        g.add_node(a)
        b = Add()
        g.add_node(b)
        g.add_edge(Edge(a.label, "result", b.label, "x"))

        mock_db = MagicMock()
        # Without this the file-based branch above matches: MagicMock / "x" is
        # a MagicMock and its .exists() is truthy.  We want the DB branch.
        del mock_db.storage_path
        mock_db_result = MagicMock()
        mock_db_result.output_path = None
        mock_db_result.status = None
        mock_db.read.return_value = mock_db_result
        g._db = mock_db

        with patch("aiflow.core.graph.get_hash", return_value="deadbeef" * 8):
            result = g._can_restore_node(a)

        self.assertFalse(result)

    def test_can_restore_node_is_false_for_a_check_point_row(self):
        """A row written before the node finished carries no outputs."""
        from aiflow import database

        g = Graph("checkpoint_test")
        n = Add(store=True)
        g.add_node(n)

        mock_db = MagicMock()
        # Without this the file-based branch above matches: MagicMock / "x" is
        # a MagicMock and its .exists() is truthy.  We want the DB branch.
        del mock_db.storage_path
        mock_db_result = MagicMock()
        mock_db_result.output_path = None
        mock_db_result.status = database.STATUS_SUBMITTED
        mock_db.read.return_value = mock_db_result
        g._db = mock_db

        with patch("aiflow.core.graph.get_hash", return_value="deadbeef" * 8):
            result = g._can_restore_node(n)

        self.assertFalse(result)

    # ── _handle_node_storage skips execution for metadata-only entries ────────

    def test_handle_node_storage_reruns_a_terminal_node_with_no_stored_output(self):
        """A metadata-only row (output_path=None) on a terminal store=True node
        must not skip it: the output was never written, so the node re-runs
        and this time persists its result."""
        g = Graph("handle_meta_test")
        n = Add(store=True)
        g.add_node(n)

        mock_db_result = MagicMock()
        mock_db_result.output_path = None  # metadata-only
        mock_db_result.status = None  # a finished run, not a check-point

        mock_db = MagicMock()
        # No file-based fallback: only the DB row is under test.
        del mock_db.storage_path
        mock_db.read.return_value = mock_db_result

        with patch("aiflow.core.graph.get_hash", return_value="deadbeef" * 8):
            restored = g._handle_node_storage(
                n, db=mock_db, before_execution=True, is_terminal=True
            )

        self.assertFalse(
            restored,
            "a store=True node whose row has no stored output must re-run",
        )

    def test_handle_node_storage_runs_a_metadata_only_node_that_feeds_others(self):
        """The same row on a node with consumers must NOT skip execution.

        A skipped node produces no outputs, so its consumer receives None and
        fails far from the cause — the "Expected SimSetupBundle, got NoneType"
        report.  Only a terminal node may stand in for its own execution.
        """
        g = Graph("handle_meta_consumer_test")
        n = Add(store=True)
        g.add_node(n)

        mock_db_result = MagicMock()
        mock_db_result.output_path = None
        mock_db_result.status = None

        mock_db = MagicMock()
        mock_db.read.return_value = mock_db_result

        with patch("aiflow.core.graph.get_hash", return_value="deadbeef" * 8):
            restored = g._handle_node_storage(
                n, db=mock_db, before_execution=True, is_terminal=False
            )

        self.assertFalse(
            restored,
            "a metadata-only entry must not skip a node that feeds others",
        )

    # ── Upstream nodes are pruned when terminal node has metadata-only entry ──

    def test_trim_to_needed_prunes_upstream_of_terminal_metadata_only_node(self):
        """Chain: A(expensive) → B(store=True, metadata-only in DB).
        On the second run B is "restorable" so A must be pruned."""
        g = Graph("terminal_prune")
        a = Add()
        g.add_node(a)
        b = Add(store=True)
        g.add_node(b)
        g.add_edge(Edge(a.label, "result", b.label, "x"))

        ordered = g.topological_sort()
        # B is the terminal leaf; it has a metadata-only DB entry → restorable
        with patch.object(
            g, "_can_restore_node", side_effect=lambda n: n.label == b.label
        ):
            result = g._trim_to_needed(ordered)

        labels = [n.label for n in result]
        self.assertNotIn(a.label, labels, "Upstream A must be pruned")
        self.assertIn(
            b.label,
            labels,
            "Terminal B stays so it can be 'skipped' by _handle_node_storage",
        )
