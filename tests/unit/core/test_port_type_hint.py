"""
Unit tests for the ``Port.type_hint`` method added to ``src/aiflow/core/node.py``.
"""

import pytest

# Import the Port and Node classes from the package.
from aiflow.core.node import Node, Port


@pytest.fixture
def dummy_node():
    """Create a minimal node instance required by Port."""
    return Node("dummy")


def test_type_hint_builtin_int(dummy_node):
    """Port.type_hint should convert a string representation to the builtin type."""
    port = Port(label="int_port", node=dummy_node, port_type="int")
    # When the stored value is a string, it should be converted to int.
    assert port.type_hint("42") == 42
    # When the value is already an int, it should be returned unchanged.
    assert port.type_hint(7) == 7


def test_type_hint_none_type(dummy_node):
    """Port.type_hint must recognise the special ``builtins.NoneType`` marker."""
    port = Port(label="none_port", node=dummy_node, port_type="builtins.NoneType")
    value = None
    # The method should simply return the provided value unchanged.
    assert port.type_hint(value) is value
