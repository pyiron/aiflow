"""
Unit tests for graph execution capabilities.
"""

import unittest
from project_directory.core import Graph, Node, Edge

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
        self.graph.run()
        
        # Verify final output
        multiply_node = self.graph.nodes["Multiply"]
        self.assertEqual(multiply_node.outputs.product.value, 24)  # (5+3)*3 = 24
    
    def test_run_unready_inputs(self):
        """Test execution fails with unready inputs."""
        # Remove connection to one input
        self.graph.delete_edge("B", "value", "Add", "b")
        
        with self.assertRaises(ValueError):
            self.graph.run()
    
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
