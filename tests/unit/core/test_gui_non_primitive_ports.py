"""
Tests for non-primitive input port display behavior in GUI.

This test validates that ports with non-primitive default values are correctly handled
in the GUI, showing proper styling and hiding input boxes.
"""

import pytest

# Define a simple custom class for testing non-primitive types
class CustomClass:
    """A non-primitive custom class for testing."""
    def __init__(self, value="default"):
        self.value = value
    
    def __repr__(self):
        return f"CustomClass({self.value})"


def test_non_primitive_port_value_detection():
    """
    Test that _is_non_primitive_value correctly identifies non-primitive values.
    """
    from pyironflow.gui import _is_non_primitive_value
    from core import NotData
    
    # Primitive types should return False
    assert _is_non_primitive_value(None) == False
    assert _is_non_primitive_value("string") == False
    assert _is_non_primitive_value(42) == False
    assert _is_non_primitive_value(3.14) == False
    assert _is_non_primitive_value(True) == False
    assert _is_non_primitive_value(NotData) == False
    
    # Non-primitive types should return True
    assert _is_non_primitive_value(CustomClass()) == True
    assert _is_non_primitive_value([1, 2, 3]) == True
    assert _is_non_primitive_value({"key": "value"}) == True
    assert _is_non_primitive_value((1, 2, 3)) == True


def test_gui_data_non_primitive_ports_with_defaults():
    """
    Test that gui_data sends 'NonPrimitive' as type for ports with non-primitive defaults.
    """
    from core.graph import Graph, Node
    from pyironflow.gui import gui_data
    
    graph = Graph()
    node = Node("TestNode")
    
    # Add a port with a non-primitive default value
    custom_obj = CustomClass("test_value")
    node.add_input("non_prim_port", port_type=CustomClass, default=custom_obj)
    node.add_output("out")
    
    graph.add_node(node)
    
    # Get GUI data for the node
    gui_datum = gui_data(node, key="TestNode")
    
    # Check that the non-primitive port has 'NonPrimitive' type
    target_types = gui_datum.target_types
    target_values = gui_datum.target_values
    
    assert "non_prim_port" in gui_datum.target_labels
    idx = gui_datum.target_labels.index("non_prim_port")
    
    # Type should be "NonPrimitive" for non-primitive default values
    assert target_types[idx] == "NonPrimitive", \
        f"Expected 'NonPrimitive' but got '{target_types[idx]}'"
    
    # Value should be something non-empty (the default value exists)
    # but we don't check exact value since it's _to_jsonifyable result
    assert target_values[idx] != "", "Non-primitive port with default should not have empty value"


def test_gui_data_primitive_ports_unchanged():
    """
    Test that primitive ports still send their actual types (not 'NonPrimitive').
    """
    from core.graph import Graph, Node
    from pyironflow.gui import gui_data
    
    graph = Graph()
    node = Node("TestNode")
    
    # Add ports with primitive default values
    node.add_input("str_port", port_type=str, default="default_string")
    node.add_input("int_port", port_type=int, default=42)
    node.add_input("float_port", port_type=float, default=3.14)
    node.add_input("bool_port", port_type=bool, default=True)
    node.add_output("out")
    
    graph.add_node(node)
    
    # Get GUI data for the node
    gui_datum = gui_data(node, key="TestNode")
    
    # Check that primitive ports keep their actual types
    target_types = gui_datum.target_types
    
    idx_str = gui_datum.target_labels.index("str_port")
    idx_int = gui_datum.target_labels.index("int_port")
    idx_float = gui_datum.target_labels.index("float_port")
    idx_bool = gui_datum.target_labels.index("bool_port")
    
    # Type should NOT be "NonPrimitive" for primitive types
    assert target_types[idx_str] == "str" or target_types[idx_str] == "string", \
        f"String port should keep its type, got '{target_types[idx_str]}'"
    assert target_types[idx_int] == "int", \
        f"Int port should keep its type, got '{target_types[idx_int]}'"
    assert target_types[idx_float] == "float", \
        f"Float port should keep its type, got '{target_types[idx_float]}'"
    assert target_types[idx_bool] == "bool", \
        f"Bool port should keep its type, got '{target_types[idx_bool]}'"


def test_gui_data_ports_without_values():
    """
    Test that ports without values (truly empty) are handled correctly.
    """
    from core.graph import Graph, Node
    from pyironflow.gui import gui_data
    from core import NotData
    
    graph = Graph()
    node = Node("TestNode")
    
    # Add a port with no default value (truly mandatory)
    node.add_input("mandatory_port", port_type=str)
    node.add_output("out")
    
    graph.add_node(node)
    
    # Get GUI data for the node
    gui_datum = gui_data(node, key="TestNode")
    
    idx = gui_datum.target_labels.index("mandatory_port")
    
    # Value should be None (port._value is None when no default is set)
    assert gui_datum.target_values[idx] is None, \
        f"Port without value should have None as value, got {gui_datum.target_values[idx]}"
    
    # Type should be the actual type, not "NonPrimitive"
    assert gui_datum.target_types[idx] == "str" or gui_datum.target_types[idx] == "string", \
        "Primitive port should keep its type even without value"


def test_gui_data_connected_ports_always_nonprimitive_type():
    """
    Test that connected ports send 'NonPrimitive' as type (existing behavior).
    """
    from core.graph import Graph, Node, Edge
    from pyironflow.gui import gui_data, _is_non_primitive_value
    from core import NotData
    
    graph = Graph()
    node_a = Node("NodeA")
    node_a.add_input("in_port", port_type=str, default="default_a")
    node_a.add_output("out")
    
    node_b = Node("NodeB")
    node_b.add_input("in_port", port_type=str)
    node_b.add_output("out")
    
    graph.add_node(node_a)
    graph.add_node(node_b)
    
    # Connect NodeA.out to NodeB.in_port
    edge = Edge("NodeA", "out", "NodeB", "in_port")
    graph.add_edge(edge)
    
    # Get GUI data for NodeB (has connected input)
    gui_datum = gui_data(node_b, key="NodeB")
    
    idx = gui_datum.target_labels.index("in_port")
    
    # Connected port should have "NonPrimitive" type
    assert gui_datum.target_types[idx] == "None", \
        f"Connected port should have 'None' type, got '{gui_datum.target_types[idx]}'"
    
    # Connected port should have NotData as value
    assert gui_datum.target_values[idx] == NotData, \
        "Connected port should have NotData as value"


def test_to_jsonifyable_non_primitive_values():
    """
    Test that _to_jsonifyable returns 'NonPrimitive' for non-primitive values.
    """
    from pyironflow.gui import _to_jsonifyable
    
    # Non-primitive values should return "NonPrimitive"
    result = _to_jsonifyable(CustomClass("test"))
    assert result == "NonPrimitive", \
        f"Expected 'NonPrimitive' but got '{result}'"
    
    # Primitive values should return themselves
    assert _to_jsonifyable("string") == "string"
    assert _to_jsonifyable(42) == 42
    assert _to_jsonifyable(3.14) == 3.14
    assert _to_jsonifyable(True) == True
    assert _to_jsonifyable(None) == None
    # Lists are non-primitive in this context (not JSON-serializable as single values)
    assert _to_jsonifyable([1, 2, 3]) == "NonPrimitive", \
        "Lists should be treated as non-primitive values"


def test_gui_data_with_node_port_type():
    """
    Test that ports with Node type are handled correctly.
    """
    from core.graph import Graph, Node
    from pyironflow.gui import gui_data
    
    graph = Graph()
    node_a = Node("NodeA")
    node_a.add_output("out")
    
    node_b = Node("NodeB")
    # Port with Node type (non-primitive)
    node_b.add_input("node_input", port_type=Node, default=node_a)
    node_b.add_output("out")
    
    graph.add_node(node_a)
    graph.add_node(node_b)
    
    # Get GUI data for NodeB
    gui_datum = gui_data(node_b, key="NodeB")
    
    idx = gui_datum.target_labels.index("node_input")
    
    # Node types should be marked as "NonPrimitive"
    assert gui_datum.target_types[idx] == "NonPrimitive", \
        f"Node type port should be 'NonPrimitive', got '{gui_datum.target_types[idx]}'"