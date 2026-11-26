"""
Unit tests for graph execution capabilities.
"""

import concurrent.futures
import contextlib
import unittest

import pytest

from aiflow.core import Edge, FileStore, Graph, Node, NotData, Workflow
from aiflow.core.node import NodeStatus, set_reserved_port
from aiflow.core.remote_cache import mark_non_modal
from aiflow.core.stdlib.executors import ThreadPoolExecutor as ThreadPoolExecutorNode
from tests.unit.fixtures.nodes import Add, Mul, MulAddGroup, SplitRange


class SourceNode(Node):
    """Node that provides a constant value."""

    def __init__(self, name: str, value):
        super().__init__(name)
        self.add_output("value")
        self.value = value

    def execute(self):
        self.outputs.value.set_value(self.value)


class AddNode(Node):
    """Node that adds two input values."""

    def __init__(self, name: str):
        super().__init__(name)
        self.add_input("a")
        self.add_input("b")
        self.add_output("sum")

    def execute(self):
        a = self.inputs.a.value
        b = self.inputs.b.value
        self.outputs.sum.set_value(a + b)


class MultiplyNode(Node):
    """Node that multiplies two input values."""

    def __init__(self, name: str):
        super().__init__(name)
        self.add_input("a")
        self.add_input("b")
        self.add_output("product")

    def execute(self):
        a = self.inputs.a.value
        b = self.inputs.b.value
        self.outputs.product.set_value(a * b)


#: A run without and with a run-level executor (see the ``run_executor``
#: fixture, which a ``unittest.TestCase`` cannot take).
_RUN_EXECUTORS = (
    contextlib.nullcontext,
    lambda: concurrent.futures.ThreadPoolExecutor(max_workers=2),
)


class TestGraphExecution(unittest.TestCase):
    def setUp(self):
        """Create a simple computation graph for testing."""
        self.graph = Graph()

        # Create nodes
        self.a = SourceNode("A", 5)
        self.b = SourceNode("B", 3)
        self.add = AddNode("Add")
        self.multiply = MultiplyNode("Multiply")

        # Add nodes to graph
        self.graph.add_node(self.a)
        self.graph.add_node(self.b)
        self.graph.add_node(self.add)
        self.graph.add_node(self.multiply)

        # Connect nodes
        self.graph.add_edge(Edge("A", "value", "Add", "a"))
        self.graph.add_edge(Edge("B", "value", "Add", "b"))
        self.graph.add_edge(Edge("Add", "sum", "Multiply", "a"))
        self.graph.add_edge(Edge("B", "value", "Multiply", "b"))

    def test_topological_sort(self):
        """Test topological sort produces correct execution order."""
        order = [node.label for node in self.graph.topological_sort()]
        # A and B can be in either order since they have no dependencies
        self.assertIn(order[0], ["A", "B"])
        self.assertIn(order[1], ["A", "B"])
        self.assertEqual(order[2], "Add")
        self.assertEqual(order[3], "Multiply")

    def test_topological_sort_cycle(self):
        """Test cycle detection in topological sort."""
        # Create a cycle: Multiply -> C -> Multiply
        c = Node("C")
        c.add_input("in")
        c.add_output("out")
        self.graph.add_node(c)
        self.graph.add_edge(Edge("Multiply", "product", "C", "in"))
        self.graph.add_edge(Edge("C", "out", "Multiply", "a"))

        with self.assertRaises(ValueError):
            self.graph.topological_sort()

    def test_run_execution(self):
        """Test full graph execution propagates values correctly."""
        for executor in _RUN_EXECUTORS:
            self.setUp()
            with self.subTest(executor=executor), executor() as pool:
                self.graph.run(executor=pool)

                # Verify final output
                multiply_node = self.graph.nodes["Multiply"]
                self.assertEqual(multiply_node.outputs.product.value, 24)

    def test_run_unready_inputs(self):
        """Test execution fails with unready inputs."""
        for executor in _RUN_EXECUTORS:
            self.setUp()
            # Remove connection to one input
            self.graph.delete_edge("B", "value", "Add", "b")
            with self.subTest(executor=executor), executor() as pool:
                with self.assertRaises(ValueError):
                    self.graph.run(executor=pool)

    def test_pull_node(self):
        """Test pulling a specific node executes only necessary dependencies."""
        result = self.graph.pull_node("Add")

        # Verify only Add and its dependencies were executed
        self.assertEqual(result["sum"], 8)  # 5+3 = 8

        # Multiply node should not have been executed
        multiply_node = self.graph.nodes["Multiply"]
        self.assertFalse(multiply_node.outputs.product.ready)

    def test_pull_node_isolation(self):
        """Test pull_node doesn't affect main graph state."""
        # Initial state check
        multiply_node = self.graph.nodes["Multiply"]
        self.assertFalse(multiply_node.outputs.product.ready)

        # Pull a node
        self.graph.pull_node("Add")

        # Verify main graph state unchanged
        self.assertFalse(multiply_node.outputs.product.ready)

    def test_pull_node_with_multiple_paths(self):
        """Test pull_node handles multiple dependency paths correctly."""
        # Add another path to Multiply
        # Remove the existing connection from Add to Multiply to isolate the D path
        self.graph.delete_edge("Add", "sum", "Multiply", "a")
        d = SourceNode("D", 2)
        self.graph.add_node(d)
        self.graph.add_edge(Edge("D", "value", "Multiply", "a"))

        result = self.graph.pull_node("Multiply")

        # Should use the D->Multiply path (value 2*3=6)
        # rather than the Add->Multiply path (which would be 8*3=24)
        self.assertEqual(result["product"], 6)


# ── run()'s return value ─────────────────────────────────────────────────────
#
# The contract of brief #161, Decision 7: ``Graph.run()`` and ``Workflow.run()``
# return ``{label: {port: value}}`` with one entry per top-level node, in
# topological order, whatever path each node took (executed, restored from
# storage, trimmed or skipped).  A node without a value in this run maps its
# ports to ``NotData``; a GroupNode appears with its own outputs only.


class _QueueOnlyExecutor:
    """A cluster executor whose job is queued and never finishes.

    ``submit`` writes the queue id where executorlib would and returns a future
    nobody completes, so a non-modal run submits the node and moves on.
    """

    future_queue = None  # with ``info``, what makes it look like executorlib's

    def __init__(self, cache_directory):
        self.cache_directory = str(cache_directory)

    @property
    def info(self):
        return {"executor_kwargs": {"cache_directory": self.cache_directory}}

    def submit(self, fn, *args, resource_dict=None, **kwargs):
        from executorlib.standalone.hdf import dump

        key = resource_dict["cache_key"]
        dump(
            file_name=f"{self.cache_directory}/{key}_i.h5",
            data_dict={"queue_id": 4242},
        )
        return concurrent.futures.Future()

    def shutdown(self, wait=True, *, cancel_futures=False):
        pass


def _chain(wf, store=False, **ports):
    """``a = 1 + 2`` feeding ``m = a * 3``."""
    wf.a = Add(x=1.0, y=2.0, **ports)
    wf.m = Mul(x=wf.a.outputs.result, y=3.0, store=store)


def _sink_executed(tmp_path):
    wf = Workflow("w", store=FileStore(tmp_path))
    _chain(wf)
    return wf, {"a": {"result": 3.0}, "m": {"result": 9.0}}, set()


def _sink_restored_upstream_trimmed(tmp_path):
    def build():
        wf = Workflow("w", store=FileStore(tmp_path))
        wf.span = SplitRange(x=1.0, width=0.5)
        wf.m = Mul(x=wf.span.outputs.high, y=3.0, store=True)
        return wf

    build().run()
    # A fresh workflow restores ``m``; ``span`` is trimmed, so none of its
    # ports has a value.
    expected = {"span": {"low": NotData, "high": NotData}, "m": {"result": 4.5}}
    return build(), expected, {"m"}


def _sink_restored_independent_executed(tmp_path):
    def build():
        wf = Workflow("w", store=FileStore(tmp_path))
        wf.other = Add(x=1.0, y=1.0)
        wf.stored = SplitRange(x=40.0, width=2.0)
        set_reserved_port(wf.stored, "store", True)
        return wf

    build().run()
    expected = {"other": {"result": 2.0}, "stored": {"low": 38.0, "high": 42.0}}
    return build(), expected, {"stored"}


def _same_workflow_rerun_upstream_trimmed(tmp_path):
    # The ports of ``span`` still hold the first run's values; the second run
    # trims it, so it has no value from *this* run.
    wf = Workflow("w", store=FileStore(tmp_path))
    wf.span = SplitRange(x=1.0, width=0.5)
    wf.m = Mul(x=wf.span.outputs.high, y=3.0, store=True)
    wf.run()
    expected = {"span": {"low": NotData, "high": NotData}, "m": {"result": 4.5}}
    return wf, expected, {"m"}


def _two_sinks(tmp_path):
    wf = Workflow("w", store=FileStore(tmp_path))
    _chain(wf)
    wf.s = Add(x=wf.a.outputs.result, y=10.0)
    expected = {"a": {"result": 3.0}, "m": {"result": 9.0}, "s": {"result": 13.0}}
    return wf, expected, set()


def _skipped_after_non_modal_submission(tmp_path):
    executor = _QueueOnlyExecutor(tmp_path)
    mark_non_modal(executor)
    wf = Workflow("w", store=FileStore(tmp_path))
    _chain(wf, executor=executor)
    wf.independent = Add(x=5.0, y=5.0)
    expected = {
        "a": {"result": NotData},
        "m": {"result": NotData},
        "independent": {"result": 10.0},
    }
    return wf, expected, set()


def _workflow_executor_node(tmp_path):
    wf = Workflow("w", store=FileStore(tmp_path))
    wf.executor = ThreadPoolExecutorNode()
    _chain(wf)
    expected = {
        "executor": {"Executor": NotData},
        "a": {"result": 3.0},
        "m": {"result": 9.0},
    }
    return wf, expected, set()


def _group_node(tmp_path):
    wf = Workflow("w", store=FileStore(tmp_path))
    wf.g = MulAddGroup(x=2.0, y=3.0, z=1.0)
    wf.m = Mul(x=wf.g.outputs.total, y=3.0)
    expected = {"g": {"product": 6.0, "total": 7.0}, "m": {"result": 21.0}}
    return wf, expected, set()


def _workflow_run(wf):
    return wf.run()


def _graph_run(wf):
    return wf._graph.run()


def _workflow_run_with_executor(wf):
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as executor:
        return wf.run(executor=executor)


def _graph_run_with_executor(wf):
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as executor:
        return wf._graph.run(executor=executor)


_GRAPH_CASES = [
    _sink_executed,
    _sink_restored_upstream_trimmed,
    _sink_restored_independent_executed,
    _same_workflow_rerun_upstream_trimmed,
    _two_sinks,
    _skipped_after_non_modal_submission,
    _group_node,
]


def _return_cases():
    for run in (
        _workflow_run,
        _graph_run,
        _workflow_run_with_executor,
        _graph_run_with_executor,
    ):
        for build in _GRAPH_CASES:
            yield pytest.param(build, run, id=f"{run.__name__}-{build.__name__}")
    # Only Workflow.run() picks ``wf.executor`` as the run's executor; Graph.run()
    # and run(executor=…) treat that node as an ordinary one.
    yield pytest.param(
        _workflow_executor_node,
        _workflow_run,
        id="_workflow_run-_workflow_executor_node",
    )


@pytest.mark.parametrize("build, run", list(_return_cases()))
def test_run_returns_every_top_level_node_output_in_topological_order(
    build, run, tmp_path
):
    wf, expected, restored = build(tmp_path)

    result = run(wf)

    # The case exercises the path it names: these nodes, and only these,
    # were loaded from storage instead of executed.
    nodes = wf._graph.nodes.values()
    assert {n.label for n in nodes if n.last_run_status == NodeStatus.CACHED} == (
        restored
    )
    assert result == expected
    order = list(result)
    for edge in wf._graph.edges:
        assert order.index(edge.source) < order.index(edge.target), edge
