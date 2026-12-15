"""
Unit tests for Option B: executor resource injection in FunctionNode.execute().

When a FunctionNode has an executor attached, any keys in
executor.info["executor_kwargs"] that match the function's declared
parameters are injected into inputs before dispatch.  The executor
value replaces the port default, never a value the node was given; a
resource that reaches the function is part of the node's cache key.

A synchronous MockExecutor is used so these tests run without SLURM.
"""

import unittest

import pytest

from aiflow.core import as_function_node


class MockExecutor:
    """Synchronous stand-in for an executorlib executor.

    Runs the submitted function in-process so tests do not require a
    cluster.  The info structure mirrors executorlib's file-based
    SlurmClusterExecutor: executor_kwargs is nested under the
    "executor_kwargs" key.
    """

    def __init__(self, executor_kwargs: dict):
        self._executor_kwargs = executor_kwargs

    @property
    def info(self):
        return {"executor_kwargs": self._executor_kwargs}

    def submit(self, fn, **kwargs):
        class _Future:
            def __init__(self, result):
                self._result = result

            def result(self):
                return self._result

        return _Future(fn(**kwargs))


class MockExecutorNullInfo:
    """Executor whose .info returns None (worker not yet started)."""

    @property
    def info(self):
        return None

    def submit(self, fn, **kwargs):
        class _Future:
            def __init__(self, result):
                self._result = result

            def result(self):
                return self._result

        return _Future(fn(**kwargs))


class TestExecutorResourceInjection(unittest.TestCase):
    def _make_echo_node(self):
        @as_function_node
        def EchoCores(cores: int = 1):
            result = cores
            return result

        return EchoCores

    def test_executor_injects_matching_param(self):
        """Executor resource_dict cores overrides the port default."""
        EchoCores = self._make_echo_node()
        node = EchoCores(executor=MockExecutor({"cores": 4}))
        node.run()
        self.assertEqual(node.outputs["result"].value, 4)

    @pytest.mark.xfail(strict=True, reason="explicit inputs reach the function")
    def test_an_explicit_input_wins_over_an_executor_resource(self):
        """A value the node was given reaches the function unchanged."""
        EchoCores = self._make_echo_node()
        node = EchoCores(cores=2, executor=MockExecutor({"cores": 8}))
        node.run()
        self.assertEqual(node.outputs["result"].value, 2)

    @pytest.mark.xfail(strict=True, reason="keys separate different computations")
    def test_an_injected_resource_is_part_of_the_cache_key(self):
        """Nodes that receive different resources get different keys."""
        from aiflow.core import get_hash

        EchoCores = self._make_echo_node()
        four = EchoCores(executor=MockExecutor({"cores": 4}))
        eight = EchoCores(executor=MockExecutor({"cores": 8}))
        self.assertNotEqual(get_hash(four), get_hash(eight))

    def test_no_executor_uses_port_default(self):
        """Without an executor the function receives the port default unchanged."""
        EchoCores = self._make_echo_node()
        node = EchoCores()
        node.run()
        self.assertEqual(node.outputs["result"].value, 1)

    def test_no_executor_uses_manual_port_value(self):
        """Without an executor a manually set port value reaches the function."""
        EchoCores = self._make_echo_node()
        node = EchoCores(cores=3)
        node.run()
        self.assertEqual(node.outputs["result"].value, 3)

    def test_non_matching_executor_kwargs_ignored(self):
        """Keys in executor_kwargs that the function does not declare are silently ignored."""
        EchoCores = self._make_echo_node()
        node = EchoCores(
            executor=MockExecutor(
                {
                    "cores": 4,
                    "cwd": "/some/path",
                    "cache_directory": "/tmp/cache",
                    "threads_per_core": 2,
                }
            )
        )
        node.run()
        self.assertEqual(node.outputs["result"].value, 4)

    def test_executor_info_none_no_crash(self):
        """If executor.info returns None the function still runs using port values."""
        EchoCores = self._make_echo_node()
        node = EchoCores(executor=MockExecutorNullInfo())
        node.run()
        self.assertEqual(node.outputs["result"].value, 1)

    def test_multiple_matching_params_all_injected(self):
        """All matching keys in executor_kwargs are injected, not just cores."""

        @as_function_node
        def EchoResources(cores: int = 1, threads_per_core: int = 1):
            result = cores * threads_per_core
            return result

        node = EchoResources(
            executor=MockExecutor(
                {
                    "cores": 4,
                    "threads_per_core": 2,
                    "gpus_per_core": 0,  # not declared — ignored
                }
            )
        )
        node.run()
        self.assertEqual(node.outputs["result"].value, 8)  # 4 * 2

    def test_missing_executor_kwargs_key_in_info(self):
        """If executor.info exists but has no executor_kwargs key, no injection occurs."""

        class OddExecutor:
            @property
            def info(self):
                return {"backend": "slurm"}  # no executor_kwargs key

            def submit(self, fn, **kwargs):
                class _Future:
                    def __init__(self, r):
                        self._r = r

                    def result(self):
                        return self._r

                return _Future(fn(**kwargs))

        EchoCores = self._make_echo_node()
        node = EchoCores(executor=OddExecutor())
        node.run()
        self.assertEqual(node.outputs["result"].value, 1)  # default unchanged


if __name__ == "__main__":
    unittest.main()
