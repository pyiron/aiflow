"""
Unit tests for the workflow module.

These tests verify the declarative workflow construction capabilities,
including automatic edge creation, multi-output node handling, and error cases.
"""

import unittest
from project_directory.core import Workflow, Node, Edge, Graph
from project_directory.core.node import as_node_function


# Function-based node for squaring
@as_node_function
def Square(x):
    result = x * x
    return result


@as_node_function
def Constant(x):
    return x


# Multi-output function
@as_node_function
def Calculate(a: int, b: int):
    """Calculates sum and product"""
    sum_val = a + b
    prod = a * b
    return sum_val, prod  # Creates outputs 'sum_val' and 'prod'


class TestWorkflowBasic(unittest.TestCase):

    def setUp(self):
        """Create a simple workflow for testing."""
        self.wf = Workflow("test_workflow")
        self.wf.input = Constant(x=4)
        self.square = Square

    def test_node_creation(self):
        """Verify basic node creation in workflow."""
        self.wf.squared = self.square(x=self.wf.input)

        # Verify node was added to workflow
        self.assertIn("squared", self.wf._graph.nodes)
        self.assertEqual(self.wf.squared.label, "squared")

        # Verify edge was created
        self.assertEqual(len(self.wf._graph.edges), 1)
        edge = self.wf._graph.edges[0]
        self.assertEqual(edge.source, "input")
        self.assertEqual(edge.sourceHandle, "x")
        self.assertEqual(edge.target, "squared")
        self.assertEqual(edge.targetHandle, "x")

    def test_chained_workflow(self):
        """Test multiple connected nodes in a workflow."""
        self.wf = Workflow("test_workflow")
        self.wf.input = Constant(x=4)
        self.wf.squared = self.square(x=self.wf.input)
        self.wf.result = self.square(x=self.wf.squared)

        # Verify two edges were created
        self.assertEqual(len(self.wf._graph.edges), 2)

        # Verify first edge
        edge1 = self.wf._graph.edges[0]
        self.assertEqual(edge1.source, "input")
        self.assertEqual(edge1.target, "squared")

        # Verify second edge
        edge2 = self.wf._graph.edges[1]
        self.assertEqual(edge2.source, "squared")
        self.assertEqual(edge2.target, "result")

        # Execute and verify result
        self.wf._graph.run()
        self.assertEqual(self.wf.result.outputs.result.value, 256.0)  # 4^2^2

    def test_workflow_with_literal_values(self):
        """Test workflow with direct value assignments."""
        self.wf = Workflow("test_workflow")
        self.wf.constant = Constant(x=10)
        self.wf.result = self.square(x=self.wf.constant)

        # Execute and verify
        self.wf.run()
        self.assertEqual(self.wf.result.outputs.result.value, 100.0)


class TestWorkflowMultiOutput(unittest.TestCase):

    def setUp(self):
        """Create a workflow with multi-output nodes."""
        self.wf = Workflow("multi_output")

        # Input nodes
        self.wf.a = Constant(x=3)
        self.wf.b = Constant(x=4)

        self.calculate = Calculate

    def test_multi_output_connection(self):
        """Test explicit port references for multi-output nodes."""
        self.wf.calc = self.calculate(a=self.wf.a, b=self.wf.b)
        self.wf.sum_result = Square(x=self.wf.calc.outputs.sum_val)
        self.wf.prod_result = Square(x=self.wf.calc.outputs.prod)

        # Verify edges
        self.assertEqual(
            len(self.wf._graph.edges), 4
        )  # 2 from inputs to calc, 2 from calc outputs

        # Execute and verify
        self.wf.run()
        self.assertEqual(self.wf.sum_result.outputs.result.value, 49.0)  # (3+4)^2
        self.assertEqual(self.wf.prod_result.outputs.result.value, 144.0)  # (3*4)^2

    def test_ambiguous_multi_output_reference(self):
        """Test error when referencing multi-output node without port specification."""
        self.wf.calc = Calculate(a=self.wf.a, b=self.wf.b)

        with self.assertRaises(ValueError) as context:
            self.wf.error = Square(x=self.wf.calc)

        self.assertIn("has 2 outputs", str(context.exception))
        self.assertIn(
            "Specify port using: calc.outputs.<port_name>", str(context.exception)
        )

    def test_nonexistent_port_reference(self):
        """Test error when referencing non-existent port."""
        self.wf.calc = self.calculate(a=self.wf.a, b=self.wf.b)

        with self.assertRaises(AttributeError) as context:
            self.wf.error = Square(x=self.wf.calc.outputs.invalid)

        self.assertIn(
            "Port 'invalid' not found in PortCollection", str(context.exception)
        )


class TestWorkflowIntegration(unittest.TestCase):

    def setUp(self):
        """Create a workflow for integration testing."""
        self.wf = Workflow("integration")
        self.wf.a = Node("A")
        self.wf.a.add_output("out")
        self.wf.b = Node("B")
        self.wf.b.add_input("in1")
        self.wf.b.add_input("in2")
        self.wf.b.add_output("out")
        self.wf.c = Node("C")
        self.wf.c.add_input("in3")

        # Connect nodes
        self.wf.b.inputs.in1 = self.wf.a
        self.wf.c.inputs.in3 = self.wf.b.outputs.out

    def test_graph_grouping(self):
        """Test workflow integration with graph grouping operations."""
        # Group nodes A and B
        group = self.wf._graph.group_nodes(["a", "b"])

        # Verify group was created
        self.assertIn("group_a_b", self.wf._graph.nodes)
        # Children remain in the top‑level graph after grouping
        self.assertIn("a", self.wf._graph.nodes)
        self.assertIn("b", self.wf._graph.nodes)

        # TODO:
        # Verify external connection
        # self.assertEqual(len(self.wf._graph.edges), 1)
        # edge = self.wf._graph.edges[0]
        # self.assertEqual(edge.source, "group_a_b")
        # self.assertEqual(edge.target, "c")

        # Ungroup and verify restoration
        self.wf._graph.ungroup_node(group.label)
        self.assertIn("a", self.wf._graph.nodes)
        self.assertIn("b", self.wf._graph.nodes)
        # self.assertEqual(len(self.wf._graph.edges), 2)  # A->B and B->C


if __name__ == "__main__":
    unittest.main()
