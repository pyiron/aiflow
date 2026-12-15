import numpy as np
import pytest

from aiflow.core import get_hash
from aiflow.core.edge import Edge
from aiflow.core.graph import Graph
from aiflow.core.identity import node_to_jsongroup
from aiflow.core.node import Node
from fixtures.nodes import Ambiguous, Hold


def test_node_to_jsongroup_connected_inputs():
    # Create a simple graph with two nodes and connect them
    graph = Graph()

    # Node A with an output port
    node_a = Node("A")
    node_a.add_output("out")
    graph.add_node(node_a)

    # Node B with an input port
    node_b = Node("B")
    node_b.add_input("inp")
    graph.add_node(node_b)

    # Connect A.out -> B.inp
    graph.add_edge(Edge(source="A", sourceHandle="out", target="B", targetHandle="inp"))

    # The connection should set the input port's value to the source Port object,
    # making the `connected` property return True.
    assert node_b.inputs["inp"].connected is True

    # Convert node B to a JSONGroup and verify that the connected input label is recorded
    jsongroup = node_to_jsongroup(node_b)

    # The 'connected_inputs' field should contain the label of the connected input port
    assert jsongroup.data["node"]["connected_inputs"] == ["inp"]


@pytest.mark.parametrize("make", [np.arange(5), Ambiguous, lambda: 3])
def test_hash_of_a_node_does_not_depend_on_a_value_having_a_truth_value(make):
    """Whether an input still has its default is decided without taking the
    truth value of a comparison, so any value a port can hold can be hashed."""
    value = make() if callable(make) else make
    assert get_hash(Hold(obj=value)) == get_hash(Hold(obj=value))
    assert get_hash(Hold(obj=value)) != get_hash(Hold())
