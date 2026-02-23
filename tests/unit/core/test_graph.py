"""
Unit tests for the graph module.

These tests verify the core functionality of node grouping and ungrouping,
including port mapping, edge rewiring, and recursive grouping behavior.
"""

import unittest
from core import Graph, Node, Edge, GroupNode

class TestGraphGrouping(unittest.TestCase):
    
    def setUp(self):
        """Create a simple graph for testing."""
        self.graph = Graph()
        self.a = Node("A")
        self.a.add_output("out1")
        self.a.add_output("out2")
        self.b = Node("B")
        self.b.add_input("in1")
        self.b.add_input("in2")
        self.b.add_output("out")  # Add missing output port for B
        self.c = Node("C")
        self.c.add_input("in")
        self.c.add_output("out")
        
        self.graph.add_node(self.a)
        self.graph.add_node(self.b)
        self.graph.add_node(self.c)
        self.graph.add_edge(Edge("A", "out1", "B", "in1"))
        self.graph.add_edge(Edge("A", "out2", "B", "in2"))
        self.graph.add_edge(Edge("B", "out", "C", "in"))  # Now valid since B has 'out' port

    def test_node_creation(self):
        """Verify basic node and edge creation."""
        self.assertIn("A", self.graph.nodes)
        self.assertIn("B", self.graph.nodes)
        self.assertIn("C", self.graph.nodes)
        self.assertEqual(len(self.graph.edges), 3)  # All edges should be valid
    
    def test_invalid_edge_creation(self):
        """Test error handling for invalid edge creation."""
        # Try to create edge with non-existent source port
        with self.assertRaises(ValueError):
            self.graph.add_edge(Edge("B", "invalid_out", "C", "in"))
        
        # Try to create edge with non-existent target port
        with self.assertRaises(ValueError):
            self.graph.add_edge(Edge("C", "out", "B", "invalid_in"))
        
        # Try to create edge with non-existent nodes
        with self.assertRaises(ValueError):
            self.graph.add_edge(Edge("X", "out", "Y", "in"))
    
    def test_group_creation(self):
        """Test grouping two nodes and verifying port mappings."""
        group = self.graph.group_nodes(["A", "B"])
        
        self.assertIsInstance(group, GroupNode)
        self.assertEqual(group.label, "group_A_B")
        self.assertIn("A", self.graph.nodes)
        self.assertIn("B", self.graph.nodes)
        self.assertIn(group.label, self.graph.nodes)
        
        # Verify mapped ports
        # Only external connections should be mapped (B.out to C.in)
        self.assertIn("B__out", group.outputs.ports)
        self.assertEqual(len(group.inputs.ports), 0)  # No external inputs
        
        # Verify external connection
        self.assertEqual(len(self.graph.edges), 1)
        edge = self.graph.edges[0]
        self.assertEqual(edge.source, "group_A_B")
        self.assertEqual(edge.sourceHandle, "B__out")
        self.assertEqual(edge.target, "C")
        self.assertEqual(edge.targetHandle, "in")
        
        # Verify internal connections are not exposed
        self.assertNotIn("A.out1", group.outputs.ports)
        self.assertNotIn("A.out2", group.outputs.ports)
        self.assertNotIn("B.in1", group.inputs.ports)
        self.assertNotIn("B.in2", group.inputs.ports)

    def test_ungrouping(self):
        """Test ungrouping restores original structure."""
        group = self.graph.group_nodes(["A", "B"])
        self.graph.ungroup_node(group.label)
        
        self.assertIn("A", self.graph.nodes)
        self.assertIn("B", self.graph.nodes)
        self.assertNotIn("group_A_B", self.graph.nodes)
        self.assertEqual(len(self.graph.edges), 3)  # All original edges restored
        
        # Verify original connections restored
        edge1 = next(e for e in self.graph.edges if e.source == "A" and e.target == "B" and e.sourceHandle == "out1")
        self.assertEqual(edge1.targetHandle, "in1")
        edge2 = next(e for e in self.graph.edges if e.source == "A" and e.target == "B" and e.sourceHandle == "out2")
        self.assertEqual(edge2.targetHandle, "in2")
        edge3 = next(e for e in self.graph.edges if e.source == "B" and e.target == "C")
        self.assertEqual(edge3.sourceHandle, "out")
        self.assertEqual(edge3.targetHandle, "in")

    def test_recursive_grouping(self):
        """Test grouping a group with another node."""
        # First group A and B
        group_ab = self.graph.group_nodes(["A", "B"])
        
        # Then group the result with C
        group_abc = self.graph.group_nodes(["group_A_B", "C"])
        
        self.assertEqual(group_abc.label, "group_C_group_A_B")
        
        # After grouping, the connection between group_A_B and C becomes internal
        # So the new group should have no exposed ports (no external connections)
        self.assertEqual(len(group_abc.inputs.ports), 0)
        self.assertEqual(len(group_abc.outputs.ports), 0)
        
        # Verify internal connections are not exposed
        self.assertNotIn("C.in", group_abc.inputs.ports)
        self.assertNotIn("group_A_B.B.out", group_abc.inputs.ports)
        self.assertNotIn("group_A_B.A.out1", group_abc.outputs.ports)
        
        # Ungroup outer group
        self.graph.ungroup_node(group_abc.label)
        self.assertIn("group_A_B", self.graph.nodes)
        self.assertIn("C", self.graph.nodes)
        
        # Ungroup inner group
        self.graph.ungroup_node("group_A_B")
        self.assertIn("A", self.graph.nodes)
        self.assertIn("B", self.graph.nodes)
        
        # Verify full restoration
        self.assertEqual(len(self.graph.edges), 3)
        self.assertEqual(len(self.graph.nodes), 3)
        # Verify C's output port is still present but not connected
        self.assertIn("out", self.graph.nodes["C"].outputs.ports)

    def test_recursive_grouping_edges(self):
        """Verify that grouping a group with another node results in no internal edges."""
        # Re-create the graph as in setUp
        graph = Graph()
        a = Node("A")
        a.add_input("in1")
        a.add_output("out1")
        a.add_output("out2")
        b = Node("B")
        b.add_input("in1")
        b.add_input("in2")
        b.add_output("out")
        c = Node("C")
        c.add_input("in")
        c.add_output("out")
        graph.add_node(a)
        graph.add_node(b)
        graph.add_node(c)
        graph.add_edge(Edge("A", "out1", "B", "in1"))
        graph.add_edge(Edge("A", "out2", "B", "in2"))
        graph.add_edge(Edge("B", "out", "C", "in"))
        # First group A and B
        group_ab = graph.group_nodes(["A", "B"])
        # Then group the result with C
        group_abc = graph.group_nodes(["group_A_B", "C"])
        # The subgraph of the outer group should contain no edges
        self.assertEqual(len(group_abc.subgraph.edges), 0)

    # def test_copy_consistency_after_group_expand_collapse(self):
    #     """Verify that Graph.copy() does not alter node or edge counts after
    #     a sequence of grouping, expanding, regrouping, expanding, and collapsing."""
    #     # Create a fresh graph
    #     g = Graph()
    #     a = Node("A")
    #     a.add_output("out1")
    #     a.add_output("out2")
    #     b = Node("B")
    #     b.add_input("in1")
    #     b.add_input("in2")
    #     b.add_output("out")  # Provide output for B
    #     c = Node("C")
    #     c.add_input("in")
    #     c.add_output("out")
    #     g.add_node(a)
    #     g.add_node(b)
    #     g.add_node(c)
    #     g.add_edge(Edge("A", "out1", "B", "in1"))
    #     g.add_edge(Edge("A", "out2", "B", "in2"))
    #     g.add_edge(Edge("B", "out", "C", "in"))

    #     # Initial counts
    #     init_node_cnt = len(g.nodes)
    #     init_edge_cnt = len(g.edges)
    #     self.assertEqual(init_node_cnt, 3)
    #     self.assertEqual(init_edge_cnt, 3)

    #     # Ensure copy reflects same counts
    #     g_copy = g.copy()
    #     self.assertEqual(len(g_copy.nodes), init_node_cnt)
    #     self.assertEqual(len(g_copy.edges), init_edge_cnt)

    #     # Group A and B, then expand the group
    #     g.group_nodes(["A", "B"], "group_AB")
    #     g.expand("group_AB")
    #     # Group the expanded group with C
    #     g.group_nodes(["group_AB", "C"], "group_ABC")
    #     # Verify counts unchanged after grouping
    #     self.assertEqual(len(g.nodes), init_node_cnt)
    #     self.assertEqual(len(g.edges), init_edge_cnt)

    #     # Expand outer group, then collapse it
    #     g.expand("group_ABC")
    #     g.collapse("group_ABC")
    #     # After collapse, counts should return to initial values
    #     self.assertEqual(len(g.nodes), init_node_cnt)
    #     self.assertEqual(len(g.edges), init_edge_cnt)

    #     # Final copy should also have the original counts
    #     final_copy = g.copy()
    #     self.assertEqual(len(final_copy.nodes), init_node_cnt)
    #     self.assertEqual(len(final_copy.edges), init_edge_cnt)

    def test_invalid_grouping(self):
        """Test error cases for grouping operations."""
        with self.assertRaises(ValueError):
            self.graph.group_nodes(["X", "Y"])  # Non-existent nodes
        
        with self.assertRaises(ValueError):
            self.graph.ungroup_node("nonexistent")  # Non-existent group

    def test_port_access(self):
        """Verify both port access methods work."""
        node = Node("Test")
        node.add_input("data", port_type=int, default=0)
        node.add_output("result", port_type=str, default="default")
        
        # Dot notation access to Port objects
        self.assertEqual(node.inputs.data.label, "data")
        self.assertEqual(node.inputs.data.type, int)
        self.assertEqual(node.inputs.data.default, 0)
        self.assertFalse(node.inputs.data.ready)
        
        self.assertEqual(node.outputs.result.label, "result")
        self.assertEqual(node.outputs.result.type, str)
        self.assertEqual(node.outputs.result.default, "default")
        
        # Dictionary syntax access
        self.assertEqual(node.inputs["data"].label, "data")
        self.assertEqual(node.outputs["result"].label, "result")
        
        # Value setting and readiness
        node.outputs.result.set_value("computed")
        self.assertEqual(node.outputs.result.value, "computed")
        self.assertTrue(node.outputs.result.ready)
        
        node.outputs.result.reset()
        self.assertEqual(node.outputs.result.value, "default")
        self.assertFalse(node.outputs.result.ready)
        
        # # Type validation
        # TODO: activate when implementing improved type checking
        # with self.assertRaises(TypeError):
        #     node.outputs.result.set_value(123)  # Not a string
        
        # Invalid access
        with self.assertRaises(AttributeError):
            _ = node.inputs.invalid
        with self.assertRaises(KeyError):
            _ = node.outputs["invalid"]

    def test_delete_edge(self):
        """Test edge deletion functionality."""
        # Add a new edge that doesn't exist in initial setup
        self.graph.add_edge(Edge("A", "out1", "C", "in"))
        self.assertEqual(len(self.graph.edges), 4)  # Original 3 + 1 new
        
        # Delete the edge
        self.graph.delete_edge("A", "out1", "C", "in")
        self.assertEqual(len(self.graph.edges), 3)
        
        # Try to delete non-existent edge
        with self.assertRaises(ValueError):
            self.graph.delete_edge("A", "out1", "C", "in")
    
    def test_delete_edge_with_group(self):
        """Test edge deletion when edges are part of grouped nodes."""
        # Group nodes A and B
        group = self.graph.group_nodes(["A", "B"])
        
        # Delete edge that was internal to the group
        with self.assertRaises(ValueError):
            self.graph.delete_edge("A", "out1", "B", "in1")
        
        # Delete edge connected to group
        self.graph.delete_edge("group_A_B", "B__out", "C", "in")
        self.assertEqual(len(self.graph.edges), 0)
        
        # Verify group still exists but has no external connections
        self.assertIn("group_A_B", self.graph.nodes)
        # After edge deletion, group should have no outputs
        self.assertEqual(len(group.outputs.ports), 0)

    def test_delete_node(self):
        """Test node deletion removes node and all connected edges."""
        # Delete node B
        self.graph.delete_node("B")
        
        # Verify node is removed
        self.assertNotIn("B", self.graph.nodes)
        
        # Verify all connected edges are deleted (3 edges total)
        self.assertEqual(len(self.graph.edges), 0)
        
        # Verify remaining nodes still exist
        self.assertIn("A", self.graph.nodes)
        self.assertIn("C", self.graph.nodes)
        
        # Verify node A's ports remain intact
        self.assertEqual(len(self.graph.nodes["A"].outputs.ports), 2)
        self.assertIn("out1", self.graph.nodes["A"].outputs.ports)
        self.assertIn("out2", self.graph.nodes["A"].outputs.ports)
        
        # Verify node C's ports remain intact
        self.assertEqual(len(self.graph.nodes["C"].inputs.ports), 1)
        self.assertIn("in", self.graph.nodes["C"].inputs.ports)

    def test_delete_node_with_group(self):
        """Test node deletion when node is part of a group."""
        # Group nodes A and B
        self.graph.group_nodes(["A", "B"])
        
        # Should not be able to delete individual nodes in group
        with self.assertRaises(ValueError):
            self.graph.delete_node("A")
        
        # Delete the group node
        self.graph.delete_node("group_A_B")
        
        # Verify group is removed
        self.assertNotIn("group_A_B", self.graph.nodes)
        
        # Verify all nodes in group are restored and then deleted
        self.assertNotIn("A", self.graph.nodes)
        self.assertNotIn("B", self.graph.nodes)
        self.assertIn("C", self.graph.nodes)
        
        # Verify all edges are deleted
        self.assertEqual(len(self.graph.edges), 0)

    def test_delete_nonexistent_node(self):
        """Test error handling for deleting nonexistent node."""
        with self.assertRaises(ValueError):
            self.graph.delete_node("X")

    def test_delete_output_port(self):
        """Test output port deletion removes port and connected edges."""
        # Delete output port 'out1' from node A
        self.graph.delete_port("A", "out1", is_input=False)
        
        # Verify port is removed
        self.assertNotIn("out1", self.graph.nodes["A"].outputs.ports)
        
        # Verify connected edge is deleted (1 of 3 edges)
        self.assertEqual(len(self.graph.edges), 2)
        
        # Verify remaining edge from A.out2 to B.in2 still exists
        edge = next(e for e in self.graph.edges 
                   if e.source == "A" and e.sourceHandle == "out2")
        self.assertEqual(edge.target, "B")
        self.assertEqual(edge.targetHandle, "in2")

    def test_delete_input_port(self):
        """Test input port deletion removes port and connected edges."""
        # Delete input port 'in1' from node B
        self.graph.delete_port("B", "in1", is_input=True)
        
        # Verify port is removed
        self.assertNotIn("in1", self.graph.nodes["B"].inputs.ports)
        
        # Verify connected edge is deleted (1 of 3 edges)
        self.assertEqual(len(self.graph.edges), 2)
        
        # Verify remaining edge from A.out2 to B.in2 still exists
        edge = next(e for e in self.graph.edges 
                   if e.source == "A" and e.sourceHandle == "out2")
        self.assertEqual(edge.target, "B")
        self.assertEqual(edge.targetHandle, "in2")

    def test_delete_nonexistent_port(self):
        """Test error handling for deleting nonexistent port."""
        with self.assertRaises(ValueError):
            self.graph.delete_port("A", "invalid", is_input=False)
        
        with self.assertRaises(ValueError):
            self.graph.delete_port("B", "invalid", is_input=True)

    def test_add_duplicate_node(self):
        """Test adding a node with duplicate name assigns a new unique name."""
        # Add a duplicate node
        new_node = Node("A")
        self.graph.add_node(new_node)
        
        # Verify original node still exists
        self.assertIn("A", self.graph.nodes)
        # Verify new node has auto-generated name
        self.assertIn("A_1", self.graph.nodes)
        self.assertEqual(new_node.label, "A_1")
        
        # Add another duplicate to test incrementing
        another_node = Node("A")
        self.graph.add_node(another_node)
        self.assertIn("A_2", self.graph.nodes)
        self.assertEqual(another_node.label, "A_2")
    
    def test_add_duplicate_input_port(self):
        """Test adding duplicate input port raises error."""
        node = Node("Test")
        node.add_input("data")
        with self.assertRaises(ValueError):
            node.add_input("data")
    
    def test_add_duplicate_output_port(self):
        """Test adding duplicate output port raises error."""
        node = Node("Test")
        node.add_output("result")
        with self.assertRaises(ValueError):
            node.add_output("result")
    
    def test_add_duplicate_edge(self):
        """Test adding duplicate edge raises error."""
        edge = Edge("A", "out1", "B", "in1")
        with self.assertRaises(ValueError):
            self.graph.add_edge(edge)

if __name__ == "__main__":
    unittest.main()
