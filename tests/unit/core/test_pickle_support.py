"""Test pickle support for function nodes."""

import pickle
import pytest

from aiflow.core import as_function_node, Workflow


# Module-level functions for pickle tests (must be importable)
@as_function_node(output_label="result")
def _test_add(a: float, b: float) -> float:
    """Add two numbers."""
    result = a + b
    return result


@as_function_node(output_label="result")
def _test_multiply(x: float, y: float = 2.0) -> float:
    """Multiply numbers."""
    result = x * y
    return result


@as_function_node(output_label="result")
def _test_square(x: float) -> float:
    """Square a number."""
    result = x ** 2
    return result


@as_function_node(output_label="sum_val")
def _test_add_two(a: float, b: float) -> float:
    """Add two numbers."""
    sum_val = a + b
    return sum_val


@as_function_node(output_label="value")
def _test_identity(x: float) -> float:
    """Identity function."""
    value = x
    return value


@as_function_node(output_label=['sum', 'product'])
def _test_calculate(a: float, b: float):
    """Calculate sum and product."""
    return a + b, a * b


class TestPickleSupport:
    """Tests for pickle serialization of function nodes."""

    def test_pickle_function_node(self):
        """Test that a single function node can be pickled and unpickled."""
        node = _test_add(a=3, b=4)
        
        # Pickle and unpickle
        pickled = pickle.dumps(node)
        unpickled_node = pickle.loads(pickled)
        
        # Verify node properties
        assert unpickled_node.label == node.label
        assert list(unpickled_node.inputs.ports.keys()) == ['a', 'b']
        assert unpickled_node.inputs['a'].value == 3
        assert unpickled_node.inputs['b'].value == 4
        
        # Verify execution
        result = unpickled_node.run()
        assert result == 7.0

    def test_pickle_function_node_with_default(self):
        """Test pickling a node with default values."""
        node = _test_multiply(x=5)
        
        # Pickle and unpickle
        pickled = pickle.dumps(node)
        unpickled_node = pickle.loads(pickled)
        
        # Verify
        assert unpickled_node.inputs['x'].value == 5
        assert unpickled_node.inputs['y'].value == 2.0  # Default value
        assert unpickled_node.run() == 10.0

    def test_pickle_workflow(self):
        """Test that a workflow can be pickled and unpickled."""
        # Create workflow
        wf = Workflow("test_workflow")
        wf.input = _test_add_two(a=3, b=4)
        wf.result = _test_square(x=wf.input)

        # Pickle and unpickle
        pickled = pickle.dumps(wf)
        unpickled_wf = pickle.loads(pickled)
        
        # Verify workflow structure
        assert 'input' in unpickled_wf._graph.nodes
        assert 'result' in unpickled_wf._graph.nodes
        
        # Execute and verify
        result = unpickled_wf.run()
        assert result == 49.0  # (3 + 4)^2

    def test_pickle_preserves_getstate(self):
        """Test that __getstate__ still works for JSON serialization."""
        node = _test_identity(x=42)
        
        # JSON state should still work
        state = node.__getstate__()
        assert isinstance(state, dict)
        assert state['label'] == '_test_identity'
        assert state['type'] is not None

    def test_pickle_multi_output_function(self):
        """Test pickling a function with multiple outputs."""
        node = _test_calculate(a=3, b=4)
        
        # Pickle and unpickle
        pickled = pickle.dumps(node)
        unpickled_node = pickle.loads(pickled)
        
        # Verify execution
        sum_result, product_result = unpickled_node.run()
        assert sum_result == 7.0
        assert product_result == 12.0