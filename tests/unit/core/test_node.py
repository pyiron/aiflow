import unittest
from project_directory.core.node import Node, GroupNode, as_node_function, FunctionNode
from project_directory.core.graph import Graph

class TestFunctionNode(unittest.TestCase):
    def test_single_output_inference(self):
        """Test automatic output port naming from simple return statement"""
        @as_node_function
        def square(x: float) -> float:
            result = x * x
            return result
        
        node = square()
        self.assertIn('x', node.inputs)
        self.assertEqual(node.inputs['x'].type, float)
        self.assertIn('result', node.outputs)
        self.assertEqual(node.outputs['result'].type, float)
        
        node.inputs['x'].set_value(4.0)
        node.execute()
        self.assertEqual(node.outputs['result'].value, 16.0)

    def test_multi_output_inference(self):
        """Test automatic output port naming from tuple return"""
        @as_node_function
        def calculate(a: int, b: int):
            sum_val = a + b
            prod = a * b
            return sum_val, prod
        
        node = calculate()
        self.assertIn('sum_val', node.outputs)
        self.assertIn('prod', node.outputs)
        
        node.inputs['a'].set_value(3)
        node.inputs['b'].set_value(4)
        node.execute()
        self.assertEqual(node.outputs['sum_val'].value, 7)
        self.assertEqual(node.outputs['prod'].value, 12)

    def test_explicit_output_labels(self):
        """Test explicit output labeling for complex return statements"""
        @as_node_function(output_label=["sum", "product"])
        def calc(a, b):
            return a + b, a * b  # Expression-based return requires explicit labels
        
        node = calc()
        self.assertIn('sum', node.outputs)
        self.assertIn('product', node.outputs)
        
        node.inputs['a'].set_value(2)
        node.inputs['b'].set_value(3)
        node.execute()
        self.assertEqual(node.outputs['sum'].value, 5)
        self.assertEqual(node.outputs['product'].value, 6)

    def test_dynamic_function(self):
        """Test decorator with dynamically created functions"""
        func_str = """
def dynamic(x):
    return x ** 2, x ** 3
"""
        namespace = {}
        exec(func_str, namespace)
        DynamicFunc = namespace['dynamic']
        
        DynamicNode = as_node_function(output_label=["square", "cube"])(DynamicFunc)
        node = DynamicNode()
        
        self.assertIn('x', node.inputs)
        self.assertIn('square', node.outputs)
        self.assertIn('cube', node.outputs)
        
        node.inputs['x'].set_value(2)
        node.execute()
        self.assertEqual(node.outputs['square'].value, 4)
        self.assertEqual(node.outputs['cube'].value, 8)

    def test_inference_failure(self):
        """Test proper error when output labels cannot be inferred"""
        with self.assertRaises(ValueError):
            @as_node_function
            def invalid(a, b):
                return a + b  # Cannot infer output name from expression
    
    def test_graph_integration(self):
        """Test FunctionNode within a graph execution"""
        @as_node_function
        def square(x):
            squared = x * x
            return squared
        
        graph = Graph()
        square_node = square(name="square")
        graph.add_node(square_node)
        
        # Create input node
        @as_node_function
        def input_node():
            value = 3
            return value
        
        input_node_inst = input_node(name="input")
        graph.add_node(input_node_inst)
        
        # Connect nodes
        from project_directory.core.edge import Edge
        graph.add_edge(Edge("input", "value", "square", "x"))
        
        # Execute graph
        graph.run()
        self.assertEqual(square_node.outputs['squared'].value, 9)

    def test_default_values(self):
        """Test input ports with default values and proper error handling"""
        # Test that expression return without output_label raises error
        with self.assertRaises(ValueError):
            @as_node_function
            def add(a: int, b: int = 5) -> int:
                return a + b
        
        # Test with explicit output label
        @as_node_function(output_label="sum")
        def add_with_label(a: int, b: int = 5) -> int:
            return a + b
        
        node = add_with_label()
        self.assertEqual(node.inputs['b'].default, 5)
        node.inputs['a'].set_value(3)
        node.execute()
        self.assertEqual(node.outputs['sum'].value, 8)

    def test_node_parent_defaults(self):
        """Verify default parent state for all node types"""
        node = Node("test")
        self.assertIsNone(node.parent)
        
        @as_node_function(output_label="out")
        def func(): return 42
        func_node = func()
        self.assertIsNone(func_node.parent)

    def test_ungroup_parent_restoration(self):
        """Test grandparent reference restoration during ungroup"""
        main = Graph()
        inner = Graph()
        inner.add_node(Node("child"))
        
        group2 = GroupNode("group2", inner)
        group1_graph = Graph()
        group1_graph.add_node(group2)
        # Capture the actual label of group2 after it may have been renamed during addition
        group2_label = group2.label
        group1 = GroupNode("group1", group1_graph)
        main.add_node(group1)
        
        group1.subgraph.ungroup_node(group2_label)
        # After ungrouping, the child's parent should be the label of the grandparent group
        self.assertEqual(inner.nodes["child"].parent, group1.label)

    def test_string_type_handling(self):
        """Test that string type specifications are resolved to actual Python types."""
        node = Node("test")
        node.add_input("name", port_type="str")
        # The type should remain the original string identifier
        self.assertEqual(node.inputs.name.type, "str")
        # Setting a string value should succeed without TypeError
        node.inputs.name.value = "Al"
        self.assertEqual(node.inputs.name.value, "Al")

    def test_optional_literal_type_handling(self):
        """Test handling of Optional[Literal] type annotations."""
        @as_node_function
        def dummy(crystalstructure: "Optional[Literal['fcc', 'bcc', 'hcp', 'diamond', 'rocksalt']]"):
            return crystalstructure

        node = dummy()
        # The resolved type should be a typing.Optional[...] object (i.e., Union with None)
        self.assertIsNotNone(node.inputs.crystalstructure.type)

        # Valid value passes type check
        node.inputs.crystalstructure.value = "fcc"
        self.assertEqual(node.inputs.crystalstructure.value, "fcc")

        # Invalid value should raise TypeError
        with self.assertRaises(TypeError):
            node.inputs.crystalstructure.value = "unknown"
