import unittest
from aiflow.core import Node, GroupNode, as_function_node
from aiflow.core import Graph


# ---------------------------------------------------------------------------
# Function-based nodes used across tests
# ---------------------------------------------------------------------------


@as_function_node
def Square(x):
    result = x * x
    return result


@as_function_node
def Constant(x):
    return x


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


class TestFunctionNode(unittest.TestCase):
    def test_single_output_inference(self):
        """Test automatic output port naming from simple return statement."""

        @as_function_node
        def square(x: float) -> float:
            result = x * x
            return result

        node = square()
        self.assertIn("x", node.inputs)
        self.assertEqual(node.inputs["x"].type, float)
        self.assertIn("result", node.outputs)
        self.assertEqual(node.outputs["result"].type, float)

        node.inputs["x"].set_value(4.0)
        node.execute()
        self.assertEqual(node.outputs["result"].value, 16.0)

    def test_multi_output_inference(self):
        """Test automatic output port naming from tuple return."""

        @as_function_node
        def calculate(a: int, b: int):
            sum_val = a + b
            prod = a * b
            return sum_val, prod

        node = calculate()
        self.assertIn("sum_val", node.outputs)
        self.assertIn("prod", node.outputs)

        node.inputs["a"].set_value(3)
        node.inputs["b"].set_value(4)
        node.execute()
        self.assertEqual(node.outputs["sum_val"].value, 7)
        self.assertEqual(node.outputs["prod"].value, 12)

    def test_explicit_output_labels(self):
        """Test explicit output labeling for complex return statements."""

        @as_function_node(output_label=["sum", "product"])
        def calc(a, b):
            return a + b, a * b

        node = calc()
        self.assertIn("sum", node.outputs)
        self.assertIn("product", node.outputs)

        node.inputs["a"].set_value(2)
        node.inputs["b"].set_value(3)
        node.execute()
        self.assertEqual(node.outputs["sum"].value, 5)
        self.assertEqual(node.outputs["product"].value, 6)

    def test_dynamic_function(self):
        """Test decorator with dynamically created functions."""
        func_str = """
def dynamic(x):
    return x ** 2, x ** 3
"""
        namespace = {}
        exec(func_str, namespace)
        DynamicFunc = namespace["dynamic"]

        DynamicNode = as_function_node(output_label=["square", "cube"])(DynamicFunc)
        node = DynamicNode()

        self.assertIn("x", node.inputs)
        self.assertIn("square", node.outputs)
        self.assertIn("cube", node.outputs)

        node.inputs["x"].set_value(2)
        node.execute()
        self.assertEqual(node.outputs["square"].value, 4)
        self.assertEqual(node.outputs["cube"].value, 8)

    def test_inference_failure(self):
        """Test proper error when output labels cannot be inferred."""
        with self.assertRaises(ValueError):

            @as_function_node
            def invalid(a, b):
                return a + b

    def test_graph_integration(self):
        """Test FunctionNode within a graph execution."""

        @as_function_node
        def square(x):
            squared = x * x
            return squared

        graph = Graph()
        square_node = square(name="square")
        graph.add_node(square_node)

        @as_function_node
        def input_node():
            value = 3
            return value

        input_node_inst = input_node(name="input")
        graph.add_node(input_node_inst)

        from aiflow.core import Edge

        graph.add_edge(Edge("input", "value", "square", "x"))

        graph.run()
        self.assertEqual(square_node.outputs["squared"].value, 9)

    def test_default_values(self):
        """Test input ports with default values and proper error handling."""
        with self.assertRaises(ValueError):

            @as_function_node
            def add(a: int, b: int = 5) -> int:
                return a + b

        @as_function_node(output_label="sum")
        def add_with_label(a: int, b: int = 5) -> int:
            return a + b

        node = add_with_label()
        self.assertEqual(node.inputs["b"].default, 5)
        node.inputs["a"].set_value(3)
        node.execute()
        self.assertEqual(node.outputs["sum"].value, 8)

    def test_node_parent_defaults(self):
        """Verify default parent state for all node types."""
        node = Node("test")
        self.assertIsNone(node.parent)

        @as_function_node(output_label="out")
        def func():
            return 42

        func_node = func()
        self.assertIsNone(func_node.parent)

    def test_ungroup_parent_restoration(self):
        """
        Test node placement after ungrouping a nested GroupNode.

        Setup
        -----
        main
        └── group1  (GroupNode, subgraph = group1_graph)
            └── group2  (GroupNode, subgraph = inner)
                └── child  (Node)

        After ``group1.subgraph.ungroup_node(group2_label)``:
        * ``group2`` is dissolved inside ``group1.subgraph``.
        * ``child`` is promoted to a top-level node *within*
          ``group1.subgraph`` — it appears in ``group1.subgraph.nodes``.
        * ``child.parent`` is ``None`` because it has no GroupNode
          parent within ``group1.subgraph``.
        * ``group2`` itself is removed from ``group1.subgraph.nodes``.
        """
        main = Graph()
        inner = Graph()
        inner.add_node(Node("child"))

        group2 = GroupNode("group2", inner)
        group1_graph = Graph()
        group1_graph.add_node(group2)
        group2_label = group2.label

        group1 = GroupNode("group1", group1_graph)
        main.add_node(group1)

        group1.subgraph.ungroup_node(group2_label)

        # group2 must be gone from group1's subgraph.
        self.assertNotIn(
            group2_label,
            group1.subgraph.nodes,
            "group2 should have been removed from group1.subgraph after ungroup",
        )

        # "child" must now be a top-level node within group1.subgraph.
        self.assertIn(
            "child",
            group1.subgraph.nodes,
            f"'child' should be in group1.subgraph.nodes after ungrouping "
            f"group2; found: {list(group1.subgraph.nodes.keys())}",
        )

        child = group1.subgraph.nodes["child"]

        # child has no GroupNode parent within group1.subgraph — it is a
        # top-level node there.  Its parent attribute must be None.
        self.assertIsNone(
            child.parent,
            f"child.parent should be None (top-level within group1.subgraph) "
            f"after ungrouping group2; got '{child.parent}'",
        )

        # group1 itself is still registered in main.
        self.assertIn(
            group1.label,
            main.nodes,
            "group1 should still be in main.nodes",
        )

    def test_string_type_handling(self):
        """Test that string type specifications are resolved to actual Python types."""
        node = Node("test")
        node.add_input("name", port_type="str")
        self.assertEqual(node.inputs.name.type, "str")
        node.inputs.name.value = "Al"
        self.assertEqual(node.inputs.name.value, "Al")

    def test_optional_literal_type_handling(self):
        """Test handling of Optional[Literal] type annotations."""

        @as_function_node
        def dummy(
            # aiflow resolves typing names in string annotations itself.
            crystalstructure: "Optional[Literal['fcc', 'bcc', 'hcp', 'diamond', 'rocksalt']]",  # noqa: F821
        ):
            return crystalstructure

        node = dummy()
        self.assertIsNotNone(node.inputs.crystalstructure.type)

        node.inputs.crystalstructure.value = "fcc"
        self.assertEqual(node.inputs.crystalstructure.value, "fcc")


if __name__ == "__main__":
    unittest.main()
