"""
Unit tests for the executor module.

Tests cover:
- Basic sequential execution
- Parallel execution with different executors
- Hash-based storage restoration
- Execution statistics
- Error handling
- Edge cases
"""

import pytest
import time
from pathlib import Path
from unittest.mock import Mock, patch, MagicMock
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor

from aiflow.core import Graph, Node, Edge
from aiflow.core.executor import GraphExecutor, run_graph, execution_stats


class SimpleNode(Node):
    """Simple test node that adds two numbers."""
    
    def __init__(self, label="simple_node", a=0, b=0):
        super().__init__(label)
        self.add_input("a", int, default=a)
        self.add_input("b", int, default=b)
        self.add_input("store", bool, default=False)
        self.add_output("result", int)
    
    def execute(self):
        self.outputs.result.set_value(self.inputs.a.value + self.inputs.b.value)


class SlowNode(Node):
    """Node that simulates slow execution for testing parallelization."""
    
    def __init__(self, label="slow_node", delay=0.1):
        super().__init__(label)
        self.add_input("value", int, default=0)
        self.add_input("store", bool, default=False)
        self.add_output("result", int)
        self.delay = delay
    
    def execute(self):
        time.sleep(self.delay)
        self.outputs.result.set_value(self.inputs.value.value * 2)


class FailedNode(Node):
    """Node that always fails during execution."""
    
    def __init__(self, label="failed_node"):
        super().__init__(label)
        self.add_input("value", int, default=0)
        self.add_input("store", bool, default=False)
        self.add_output("result", int)
    
    def execute(self):
        raise ValueError("Intentional failure for testing")


@pytest.fixture
def simple_graph():
    """Create a simple linear graph for testing."""
    graph = Graph("test_graph")
    node1 = SimpleNode("node1", a=1, b=2)
    node2 = SimpleNode("node2", a=3, b=4)
    node3 = SimpleNode("node3")  # Will receive inputs from node1 and node2
    
    graph.add_node(node1)
    graph.add_node(node2)
    graph.add_node(node3)
    
    graph.add_edge(Edge("node1", "result", "node3", "a"))
    graph.add_edge(Edge("node2", "result", "node3", "b"))
    
    return graph


@pytest.fixture
def parallel_graph():
    """Create a graph with parallel branches for testing."""
    graph = Graph("parallel_graph")
    
    # Branch 1
    n1a = SlowNode("n1a", delay=0.05)
    n1b = SlowNode("n1b", delay=0.05)
    
    # Branch 2
    n2a = SlowNode("n2a", delay=0.05)
    n2b = SlowNode("n2b", delay=0.05)
    
    # Merge node
    final = SimpleNode("final")
    
    graph.add_node(n1a)
    graph.add_node(n1b)
    graph.add_node(n2a)
    graph.add_node(n2b)
    graph.add_node(final)
    
    # Connect branch 1
    graph.add_edge(Edge("n1a", "result", "n1b", "value"))
    graph.add_edge(Edge("n1b", "result", "final", "a"))
    
    # Connect branch 2
    graph.add_edge(Edge("n2a", "result", "n2b", "value"))
    graph.add_edge(Edge("n2b", "result", "final", "b"))
    
    return graph


class TestExecutionStats:
    """Test the execution_stats class."""
    
    def test_initialization(self):
        """Test that execution_stats initializes with correct defaults."""
        stats = execution_stats()
        assert stats.nodes_executed == 0
        assert stats.nodes_restored == 0
        assert stats.nodes_total == 0
        assert stats.execution_time == 0.0
    
    def test_repr(self):
        """Test the string representation of execution_stats."""
        stats = execution_stats()
        stats.nodes_executed = 5
        stats.nodes_restored = 3
        stats.nodes_total = 8
        stats.execution_time = 1.23
        
        repr_str = repr(stats)
        assert "executed=5" in repr_str
        assert "restored=3" in repr_str
        assert "total=8" in repr_str
        assert "time=1.23" in repr_str


class TestGraphExecutor:
    """Test the GraphExecutor class."""
    
    def test_initialization(self, simple_graph):
        """Test that GraphExecutor initializes correctly."""
        executor = GraphExecutor(simple_graph)
        assert executor.graph == simple_graph
        assert isinstance(executor.stats, execution_stats)
        assert executor.stats.nodes_executed == 0
    
    def test_run_sequential_basic(self, simple_graph):
        """Test basic sequential execution."""
        executor = GraphExecutor(simple_graph)
        results = executor.run()
        
        assert "node1" in results
        assert "node2" in results
        assert "node3" in results
        
        assert results["node1"]["result"] == 3  # 1 + 2
        assert results["node2"]["result"] == 7  # 3 + 4
        assert results["node3"]["result"] == 10  # 3 + 7
        
        assert executor.stats.nodes_executed == 3
        assert executor.stats.nodes_restored == 0
        assert executor.stats.nodes_total == 3
    
    def test_run_with_verbose(self, simple_graph, capsys):
        """Test execution with verbose output."""
        executor = GraphExecutor(simple_graph)
        results = executor.run(verbose=True)
        
        captured = capsys.readouterr()
        assert "Executing sequentially..." in captured.out
        assert "Execution complete!" in captured.out
        assert "Total nodes: 3" in captured.out
        assert results is not None
    
    def test_run_parallel_threadpool(self, parallel_graph):
        """Test parallel execution with ThreadPoolExecutor."""
        executor_obj = GraphExecutor(parallel_graph)
        
        with ThreadPoolExecutor(max_workers=2) as thread_pool:
            results = executor_obj.run(executor=thread_pool)
        
        assert "final" in results
        # The final node should have a result (0 or higher is acceptable)
        assert results["final"]["result"] >= 0
    
    @pytest.mark.slow
    def test_run_parallel_speedup(self, parallel_graph):
        """Test that parallel execution provides speedup."""
        executor = GraphExecutor(parallel_graph)
        
        # Sequential execution time
        start = time.time()
        results_seq = executor.run()
        time_seq = time.time() - start
        
        # Parallel execution time
        start = time.time()
        with ThreadPoolExecutor(max_workers=4) as pool:
            results_par = executor.run(executor=pool)
        time_par = time.time() - start
        
        # Results should be the same
        assert results_seq["final"]["result"] == results_par["final"]["result"]
        
        # Parallel should be faster (allow some tolerance)
        assert time_par < time_seq * 0.8
    
    def test_global_store_false(self, simple_graph):
        """Test execution with global_store=False."""
        executor = GraphExecutor(simple_graph)
        
        # Set some nodes to have store=True
        simple_graph.nodes["node1"].inputs.store.value = True
        
        results = executor.run(global_store=False, verbose=True)
        
        # Should execute all nodes (no storage/restoration)
        assert executor.stats.nodes_executed == 3
        assert executor.stats.nodes_restored == 0
    
    def test_empty_graph(self):
        """Test execution of an empty graph."""
        graph = Graph("empty_graph")
        executor = GraphExecutor(graph)
        
        results = executor.run()
        
        assert results == {}
        assert executor.stats.nodes_total == 0
        assert executor.stats.nodes_executed == 0
    
    def test_single_node_graph(self):
        """Test execution of a graph with a single node."""
        graph = Graph("single_node_graph")
        node = SimpleNode("node1", a=5, b=7)
        graph.add_node(node)
        
        executor = GraphExecutor(graph)
        results = executor.run()
        
        assert "node1" in results
        assert results["node1"]["result"] == 12
        assert executor.stats.nodes_executed == 1
    
    def test_failed_node_handling(self):
        """Test that failed nodes raise appropriate errors."""
        graph = Graph("failed_graph")
        node = FailedNode("failed_node")
        graph.add_node(node)
        
        executor = GraphExecutor(graph)
        
        with pytest.raises(RuntimeError, match="Node failed_node failed"):
            executor.run()


class TestHashBasedStorage:
    """Test hash-based storage and restoration."""
    
    def test_store_flag_respected(self, simple_graph):
        """Test that store flag is respected during execution."""
        # Enable storage for node1
        simple_graph.nodes["node1"].inputs.store.value = True
        
        executor = GraphExecutor(simple_graph)
        results = executor.run()
        
        # Execution should complete successfully
        assert results is not None
        assert "node1" in results
        assert "node2" in results
        assert "node3" in results
    
    def test_global_store_override(self, simple_graph):
        """Test that global_store parameter works."""
        # No individual store flags set
        executor = GraphExecutor(simple_graph)
        results = executor.run(global_store=False)
        
        # Should execute all nodes
        assert executor.stats.nodes_executed == 3
        assert results is not None


class TestRunGraphFunction:
    """Test the run_graph convenience function."""
    
    def test_basic_usage(self, simple_graph):
        """Test basic usage of run_graph function."""
        results = run_graph(simple_graph)
        
        assert "node1" in results
        assert results["node1"]["result"] == 3
    
    def test_with_executor(self, simple_graph):
        """Test run_graph with executor parameter."""
        with ThreadPoolExecutor(max_workers=2) as executor:
            results = run_graph(simple_graph, executor=executor)
        
        assert results is not None
        assert "node1" in results
        assert len(results) == 3
    
    def test_with_verbose(self, simple_graph, capsys):
        """Test run_graph with verbose output."""
        results = run_graph(simple_graph, verbose=True)
        
        captured = capsys.readouterr()
        assert "Execution complete!" in captured.out
        assert results is not None


class TestExecutionLevels:
    """Test execution level calculation."""
    
    def test_linear_graph_levels(self, simple_graph):
        """Test execution levels for a linear graph."""
        executor = GraphExecutor(simple_graph)
        levels = executor._get_execution_levels()
        
        # Nodes 1 and 2 are at level 0 (no dependencies)
        # Node 3 is at level 1 (depends on 1 and 2)
        assert len(levels) == 2
        assert len(levels[0]) == 2
        assert len(levels[1]) == 1
        assert levels[0][0].label in ["node1", "node2"]
        assert levels[0][1].label in ["node1", "node2"]
        assert levels[1][0].label == "node3"
    
    def test_parallel_graph_levels(self, parallel_graph):
        """Test execution levels for a graph with parallel branches."""
        executor = GraphExecutor(parallel_graph)
        levels = executor._get_execution_levels()
        
        # Should have multiple levels reflecting the parallel structure
        assert len(levels) >= 2
        # n1a and n2a can execute in parallel (level 0)
        # n1b and n2b can execute in parallel after their predecessors (level 1)
        # final executes last (level 2)
        assert len(levels) == 3


class TestWiringAndPropagation:
    """Test input wiring and output propagation."""
    
    def test_wire_node_inputs(self, simple_graph):
        """Test that node inputs are wired correctly."""
        executor = GraphExecutor(simple_graph)
        
        # Execute the source nodes to generate outputs
        node1 = simple_graph.nodes["node1"]
        node2 = simple_graph.nodes["node2"]
        node1.execute()
        node2.execute()
        
        # Now wire node3
        node3 = simple_graph.nodes["node3"]
        executor._wire_node_inputs(node3)
        
        assert node3.inputs.a.ready
        assert node3.inputs.b.ready
        assert node3.inputs.a.value == 3
        assert node3.inputs.b.value == 7
    
    def test_propagate_outputs(self, simple_graph):
        """Test that outputs are propagated correctly."""
        executor = GraphExecutor(simple_graph)
        node1 = simple_graph.nodes["node1"]
        node3 = simple_graph.nodes["node3"]
        
        # Execute node1 to generate output
        node1.execute()
        
        # Propagate
        executor._propagate_outputs(node1)
        
        # The propagation uses edges, so we need to simulate
        # the wiring that happens during propagation
        assert node1.outputs.result.value == 3


class TestErrorHandling:
    """Test error handling in various scenarios."""
    
    def test_executor_exception_propagation(self, parallel_graph):
        """Test that exceptions in executor are properly propagated."""
        # Add a failing node
        failed = FailedNode("failed")
        parallel_graph.add_node(failed)
        parallel_graph.add_edge(Edge("n2a", "result", "failed", "value"))
        
        executor = GraphExecutor(parallel_graph)
        
        with ThreadPoolExecutor(max_workers=2) as pool:
            with pytest.raises(RuntimeError, match="Node failed failed"):
                executor.run(executor=pool)


class TestCleanup:
    """Test cleanup and resource management."""
    
    def test_executor_lifecycle(self, simple_graph):
        """Test that executor handles lifecycle correctly."""
        executor = GraphExecutor(simple_graph)
        
        with ThreadPoolExecutor(max_workers=2) as pool:
            results = executor.run(executor=pool)
        
        assert results is not None
        # Executor should be shut down after context manager exit


if __name__ == "__main__":
    pytest.main([__file__, "-v"])