import dataclasses

import pytest

from src.core.node import Node, as_out_dataclass_node


@dataclasses.dataclass
class SimpleData:
    """Simple dataclass used for testing."""
    a: int
    b: str
    c: float = 0.0  # default value should be respected


def test_as_out_dataclass_node_creates_subclass():
    """The generated class must inherit from Node."""
    OutNode = as_out_dataclass_node(SimpleData)
    assert issubclass(OutNode, Node)


def test_inputs_and_outputs_match_dataclass_fields():
    """All dataclass fields become both inputs and outputs."""
    OutNode = as_out_dataclass_node(SimpleData)

    expected_fields = {"a", "b", "c"}

    # Instantiate a node to inspect instance-level ports.
    instance = OutNode(SimpleData(a=1, b="test", c=0.0))

    # Verify that the node has a single input port named 'input' of the dataclass type.
    assert 'input' in instance.inputs
    assert instance.inputs['input'].type == SimpleData

    # Verify that each dataclass field appears as an output port.
    assert set(instance.outputs.keys()) == expected_fields


def test_node_initialisation_with_dataclass_instance():
    """Creating the node with a dataclass instance should populate inputs."""
    OutNode = as_out_dataclass_node(SimpleData)

    data_instance = SimpleData(a=1, b="test", c=3.14)
    node = OutNode(data_instance)

    # The node should have the 'input' port set to the dataclass instance.
    assert node.inputs['input'].value is data_instance
    assert node.inputs['input'].ready is True


def test_node_run_returns_original_dataclass():
    """Running the node should return a tuple of the dataclass field values."""
    OutNode = as_out_dataclass_node(SimpleData)

    data_instance = SimpleData(a=42, b="answer", c=1.618)
    node = OutNode(data_instance)

    result = node.run()
    # The run method returns a tuple of output values in the order of fields.
    assert result == (data_instance.a, data_instance.b, data_instance.c)
