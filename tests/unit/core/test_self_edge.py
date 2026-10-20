import pytest

from aiflow.core.graph import Graph, Edge
from aiflow.core.node import Node, Port


class SimpleNode(Node):
    """A minimal node with an integer output and a Node‑type input."""

    def __init__(self, label):
        super().__init__(label)
        # Output port named "out" of type int with a default value.
        self.add_output("out", port_type=int, value=42)
        # Input port expecting a Node instance.
        self.add_input("node_input", port_type=Node)

    def execute(self):
        # No operation needed for this test.
        pass


def test_self_edge_wiring():
    # Create two distinct nodes.
    a = SimpleNode("A")
    b = SimpleNode("B")

    graph = Graph()
    graph.add_node(a)
    graph.add_node(b)

    # Connect node A to node B using the special "self" sourceHandle.
    edge = Edge(source="A", sourceHandle="self", target="B", targetHandle="node_input")
    graph.add_edge(edge)

    # Validation should succeed – "self" is now an accepted sourceHandle.
    valid, errors = graph.validate()
    assert valid
    assert errors == []

    # After edge creation, the target port should reference the source node.
    target_port = b.inputs["node_input"]
    assert target_port.ready is True
    assert target_port.value is a  # The value should be the source node instance.

    # Running the graph should not raise any errors.
    graph.run()
