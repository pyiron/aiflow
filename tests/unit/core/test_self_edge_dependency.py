import pytest
from src.core.graph import Graph, Edge
from src.core.node import Node

class DummyNode(Node):
    """A minimal node with an integer input and output."""
    def __init__(self, label):
        super().__init__(label)
        # Input expecting an int.
        self.add_input("in1", port_type=int, default=None)
        # Output producing an int.
        self.add_output("out1", port_type=int, value=0)

    def run(self):
        # No operation needed for this test.
        pass

def test_dependency_excludes_self():
    """
    Verify that when an edge uses sourceHandle="self", the source node is NOT
    considered a data dependency for the target node's _get_dependency_subgraph.
    """
    graph = Graph()
    a = DummyNode("A")
    b = DummyNode("B")
    c = DummyNode("C")

    # Register nodes in the graph.
    graph.add_node(a)
    graph.add_node(b)
    graph.add_node(c)

    # Regular data dependency: A.out1 -> B.in1
    graph.add_edge(Edge(source="A", sourceHandle="out1", target="B", targetHandle="in1"))
    # Self edge: A (self) -> C.in1 (should NOT be a data dependency)
    graph.add_edge(Edge(source="A", sourceHandle="self", target="C", targetHandle="in1"))

    # Compute dependency subgraphs.
    deps_b = graph._get_dependency_subgraph("B")
    deps_c = graph._get_dependency_subgraph("C")

    # A should be a dependency of B via the regular edge.
    assert "A" in deps_b, "A should be a dependency of B via the out1->in1 edge"
    # A should NOT be a dependency of C because the edge uses the special self handle.
    assert "A" not in deps_c, "A should not be a dependency of C via a self edge"
