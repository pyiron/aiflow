"""
Reproducer for the GroupNode executor bug.

When a GroupNode wraps a MakeExecutor node and has an output port wired to a
computation node's reserved executor port, the computation node must:
  - call executor.submit() (not run locally)
  - receive resource kwargs (threads_per_core) injected from executor.info

When a GroupNode itself has a reserved executor port, the whole subgraph must
be submitted as a single remote job via _execute_subgraph_remotely.
"""

import sys
import unittest

from aiflow.core import as_function_node, Graph, Edge


class MockExecutor:
    """Synchronous executor that records whether submit() was called."""

    def __init__(self, executor_kwargs=None):
        self.was_called = False
        self._executor_kwargs = executor_kwargs or {}

    @property
    def info(self):
        return {"executor_kwargs": self._executor_kwargs}

    def submit(self, fn, *args, **kwargs):
        self.was_called = True

        class _Future:
            def __init__(self, result):
                self._result = result

            def result(self):
                return self._result

        return _Future(fn(*args, **kwargs))


@as_function_node("executor_out")
def MakeExecutor():
    """Produces a MockExecutor — stands in for SlurmExecutor."""
    executor_out = MockExecutor({"threads_per_core": 2})
    return executor_out


@as_function_node("result")
def DoWork(x: int = 0, threads_per_core: int = 1):
    """Target node — executor NOT in signature (reserved port path)."""
    result = x + threads_per_core
    return result


def _add_executor_port(node):
    """Add reserved executor port to a node (mimics toggle_reserved_port)."""
    node.inputs.add(
        "executor",
        port_type=object,
        default=None,
        value=None,
        has_explicit_default=True,
    )


class TestGroupNodeExecutorOutput(unittest.TestCase):
    """GroupNode wraps MakeExecutor — its output port routes executor to DoWork."""

    def test_direct_executor_dispatches(self):
        """Baseline: MakeExecutor → DoWork.executor directly, no GroupNode."""
        g = Graph()
        g.add_node(MakeExecutor())
        g.add_node(DoWork(x=10))
        _add_executor_port(g.nodes["DoWork"])

        g.add_edge(
            Edge(
                source="MakeExecutor",
                sourceHandle="executor_out",
                target="DoWork",
                targetHandle="executor",
            )
        )

        g.run()

        executor_obj = g.nodes["MakeExecutor"].outputs.ports["executor_out"]._value
        self.assertTrue(
            executor_obj.was_called,
            "executor.submit() was NOT called in direct case",
        )
        # threads_per_core=2 from executor_kwargs injected; result = 10 + 2
        self.assertEqual(g.nodes["DoWork"].outputs.ports["result"]._value, 12)

    def test_groupnode_executor_output_dispatches(self):
        """GroupNode wraps MakeExecutor; its output port wires to DoWork.executor."""
        g = Graph()
        g.add_node(MakeExecutor())
        g.add_node(DoWork(x=10))
        _add_executor_port(g.nodes["DoWork"])

        # Wire executor before grouping so the cross-group edge is rewired.
        g.add_edge(
            Edge(
                source="MakeExecutor",
                sourceHandle="executor_out",
                target="DoWork",
                targetHandle="executor",
            )
        )

        # Group MakeExecutor — simulates GUI grouping of SlurmExecutor.
        group = g.group_nodes(["MakeExecutor"], group_name="ExecGroup")

        non_self_ports = [k for k in group.outputs.ports if k != "self"]
        self.assertGreater(
            len(non_self_ports),
            0,
            f"GroupNode has no output ports; _output_boundaries={group._output_boundaries}",
        )

        g.run()

        inner_maker = group.subgraph.nodes.get("MakeExecutor")
        executor_obj = inner_maker.outputs.ports["executor_out"]._value
        self.assertTrue(
            executor_obj.was_called,
            "BUG: executor.submit() NOT called — DoWork ran in-process",
        )
        self.assertEqual(g.nodes["DoWork"].outputs.ports["result"]._value, 12)


class TestGroupNodeExecutorInput(unittest.TestCase):
    """GroupNode wraps DoWork and receives the executor as its own input port."""

    def test_groupnode_with_executor_input_submits_subgraph(self):
        """GroupNode has reserved executor port; subgraph is submitted remotely.

        The mock executor is synchronous so the test runs without SLURM.
        threads_per_core=2 is injected into DoWork before submission; result = 12.
        """
        g = Graph()
        g.add_node(MakeExecutor())
        g.add_node(DoWork(x=10))

        # Group DoWork before wiring the executor (typical GUI workflow).
        group = g.group_nodes(["DoWork"], group_name="WorkGroup")

        # Add executor port to the GroupNode (mimics toggle_reserved_port on GroupNode).
        _add_executor_port(group)

        # Wire MakeExecutor → GroupNode.executor.
        g.add_edge(
            Edge(
                source="MakeExecutor",
                sourceHandle="executor_out",
                target=group.label,
                targetHandle="executor",
            )
        )

        g.run()

        executor_obj = g.nodes["MakeExecutor"].outputs.ports["executor_out"]._value
        self.assertTrue(
            executor_obj.was_called,
            "BUG: executor.submit() NOT called — subgraph ran in-process",
        )

        # threads_per_core=2 injected into DoWork inside the subgraph; result = 12.
        inner_worker = group.subgraph.nodes.get("DoWork")
        self.assertIsNotNone(inner_worker, "DoWork not found inside GroupNode subgraph")
        self.assertEqual(
            inner_worker.outputs.ports["result"]._value,
            12,
            "threads_per_core was not injected; expected result=12 (10+2)",
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
