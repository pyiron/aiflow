import dataclasses

import pytest

from aiflow.core.node import as_out_dataclass_node, Node
from aiflow.core.ports import _type_check


@dataclasses.dataclass
class ExtendedData:
    """Dataclass used for extended testing of as_out_dataclass_node."""

    a: int
    b: str
    c: float = 0.0  # default value


def test_type_check_accepts_node_class_as_type():
    """
    The special handling in ``_type_check`` should resolve a ``Node`` subclass
    that wraps a dataclass back to the original dataclass type.
    """
    OutNode = as_out_dataclass_node(ExtendedData)

    # Create a pure dataclass instance.
    data_instance = ExtendedData(a=1, b="test", c=3.14)

    # ``_type_check`` must return True when the type is the node class.
    assert _type_check(data_instance, OutNode) is True


def test_pure_dataclass_constructor_returns_original_dataclass():
    """
    ``OutNode.pure_dataclass`` should return an instance of the original
    dataclass (i.e. the same type as ``ExtendedData``) and not a node.
    """
    OutNode = as_out_dataclass_node(ExtendedData)

    # The pure_dataclass method returns the underlying dataclass.
    data_instance = OutNode.pure_dataclass(a=10, b="pure", c=2.71)

    # Verify the type is the original dataclass.
    assert isinstance(data_instance, ExtendedData)
    # Also verify the alias ``dataclass_type`` points to the same class.
    assert OutNode.dataclass_type is ExtendedData
    assert isinstance(data_instance, OutNode.dataclass_type)


def test_node_constructor_returns_node_instance():
    """
    ``OutNode.dataclass`` (kept for backward compatibility) should create a node
    instance with its ``input`` port pre‑populated with the created dataclass.
    """
    OutNode = as_out_dataclass_node(ExtendedData)

    node = OutNode.dataclass(a=5, b="node", c=1.23)

    # The returned object must be an instance of the generated node class.
    assert isinstance(node, OutNode)
    # The node must be a subclass of ``Node``.
    assert isinstance(node, Node)

    # The input port should contain the pure dataclass instance.
    assert isinstance(node.inputs["input"].value, ExtendedData)
    assert node.inputs["input"].ready is True

    # Running the node should yield a tuple of field values.
    result = node.run()
    assert result == (5, "node", 1.23)


def test_type_annotation_works_with_node_class():
    """
    Users should be able to annotate a variable with the node class directly,
    e.g. ``my_input: Particle = Particle.pure_dataclass(...)``.
    The framework's type checking should accept this usage.
    """
    OutNode = as_out_dataclass_node(ExtendedData)

    # Create a pure dataclass instance via the helper.
    data_instance = OutNode.pure_dataclass(a=42, b="annotation", c=9.81)

    # Annotate the variable with the node class.
    my_input: OutNode = data_instance  # type: ignore  # noqa: F821

    # Simulate assigning this value to a port whose type is the node class.
    # The underlying type check resolves to the original dataclass.
    assert _type_check(my_input, OutNode) is True
