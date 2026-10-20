import copy
import dataclasses

import pytest

from aiflow.core import Workflow
from aiflow.core.groups import group_node
from aiflow.core.node import Node, as_function_node, as_out_dataclass_node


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
    assert "input" in instance.inputs
    assert instance.inputs["input"].type == SimpleData

    # Verify that each dataclass field appears as an output port.
    assert set(instance.outputs.keys()) == expected_fields


def test_node_initialisation_with_dataclass_instance():
    """Creating the node with a dataclass instance should populate inputs."""
    OutNode = as_out_dataclass_node(SimpleData)

    data_instance = SimpleData(a=1, b="test", c=3.14)
    node = OutNode(data_instance)

    # The node should have the 'input' port set to the dataclass instance.
    assert node.inputs["input"].value is data_instance
    assert node.inputs["input"].ready is True


def test_node_run_returns_original_dataclass():
    """Running the node should return a tuple of the dataclass field values."""
    OutNode = as_out_dataclass_node(SimpleData)

    data_instance = SimpleData(a=42, b="answer", c=1.618)
    node = OutNode(data_instance)

    result = node.run()
    # The run method returns a tuple of output values in the order of fields.
    assert result == (data_instance.a, data_instance.b, data_instance.c)


# ---------------------------------------------------------------------------
# Copy / deepcopy survival
#
# DataclassOutputNode builds its ports in __init__.  Without a __reduce__,
# deepcopy falls back to cls.__new__ + Node.__setstate__, which restores port
# *values* but cannot rebuild port *structure* — the copy came back with no
# ports at all, and any enclosing GroupNode was silently corrupted.
# ---------------------------------------------------------------------------


@as_out_dataclass_node
@dataclasses.dataclass
class CopyProbeData:
    """Out-dataclass node used by the copy tests below."""

    energy: float = 0.0
    tag: str = ""


@as_function_node("result")
def MakeCopyProbe(scale: int = 1):
    result = CopyProbeData._original_dataclass(energy=-1.0 * scale, tag="probe")
    return result


@group_node("energy")
def ProbeGroup(scale: int = 1):
    inner = Workflow("probe_group")
    inner.make = MakeCopyProbe(scale=scale)
    inner.unpack = CopyProbeData(input=inner.make.outputs.result)
    return inner.unpack.outputs.energy


def test_deepcopy_preserves_ports():
    """deepcopy must keep the 'input' port and every field output."""
    node = CopyProbeData()
    clone = copy.deepcopy(node)

    assert set(clone.inputs.ports) == set(node.inputs.ports) == {"input"}
    assert set(clone.outputs.ports) == set(node.outputs.ports) == {"energy", "tag"}


def test_deepcopy_preserves_input_value():
    """A concrete dataclass instance on the input port survives the copy."""
    instance = CopyProbeData._original_dataclass(energy=-3.5, tag="kept")
    clone = copy.deepcopy(CopyProbeData(instance))

    assert clone.inputs["input"].value.energy == -3.5
    assert clone.inputs["input"].value.tag == "kept"


def test_group_node_copy_preserves_out_dataclass_child():
    """GroupNode.copy() must not strip the ports of an out-dataclass child."""
    clone = ProbeGroup(scale=1).copy()
    child = clone.subgraph.nodes["unpack"]

    assert "input" in child.inputs.ports
    assert {"energy", "tag"} <= set(child.outputs.ports)


def test_convergence_template_reruns():
    """A group holding an out-dataclass node can be re-run as a template.

    This is the reported failure mode: a convergence loop mutates an input on
    a @group_node template and calls it repeatedly, which previously raised
    KeyError: "Port 'input' not found in PortCollection".
    """
    group = ProbeGroup(scale=1)

    results = []
    for scale in (1, 2, 3):
        group.inputs.scale.value = scale
        results.append(group())

    assert results == [-1.0, -2.0, -3.0]
