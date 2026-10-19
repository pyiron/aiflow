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


def test_is_primitive_type_simple_types():
    """
    Test that _is_primitive_type correctly identifies simple primitive types.
    """
    from aiflow.gui.gui_utilities import _is_primitive_type
    
    # Simple primitive types should return True
    assert _is_primitive_type("str") == True
    assert _is_primitive_type("int") == True
    assert _is_primitive_type("float") == True
    assert _is_primitive_type("bool") == True
    
    # Case insensitivity
    assert _is_primitive_type("STR") == True
    assert _is_primitive_type("Int") == True
    
    # Non-primitive types should return False
    assert _is_primitive_type("Atoms") == False
    assert _is_primitive_type("CustomClass") == False
    assert _is_primitive_type("Node") == False
    assert _is_primitive_type("dict") == False
    assert _is_primitive_type("list") == False
    assert _is_primitive_type("tuple") == False


def test_is_primitive_type_optional():
    """
    Test that _is_primitive_type correctly handles Optional[] type wrappers.
    """
    from aiflow.gui.gui_utilities import _is_primitive_type
    
    # Optional[primitive] should be True
    assert _is_primitive_type("Optional[str]") == True
    assert _is_primitive_type("Optional[int]") == True
    assert _is_primitive_type("Optional[float]") == True
    assert _is_primitive_type("Optional[bool]") == True
    
    # Optional[non-primitive] should be False
    assert _is_primitive_type("Optional[Atoms]") == False
    assert _is_primitive_type("Optional[CustomClass]") == False
    assert _is_primitive_type("Optional[dict]") == False
    
    # Optional without type - this is an edge case that doesn't occur in practice
    # (type_to_str always provides the inner type)
    # We don't test this edge case


def test_is_primitive_type_union():
    """
    Test that _is_primitive_type correctly handles Union[] and pipe syntax.
    """
    from aiflow.gui.gui_utilities import _is_primitive_type
    
    # Union with pipe syntax - all primitives should be True
    assert _is_primitive_type("str | int") == True
    assert _is_primitive_type("str | int | float") == True
    assert _is_primitive_type("str | None") == True
    assert _is_primitive_type("int | None") == True
    
    # Union with bracket syntax - all primitives should be True
    assert _is_primitive_type("Union[str, int]") == True
    assert _is_primitive_type("Union[str, int, None]") == True
    
    # Union with None - all primitives should be True
    assert _is_primitive_type("Union[str, None]") == True
    assert _is_primitive_type("Union[int, None]") == True
    
    # Union with non-primitive should be False
    assert _is_primitive_type("str | Atoms") == False
    assert _is_primitive_type("Union[str, Atoms]") == False
    assert _is_primitive_type("Atoms | None") == False
    assert _is_primitive_type("Union[Atoms, None]") == False


def test_is_primitive_type_literal():
    """
    Test that _is_primitive_type correctly handles Literal types.
    """
    from aiflow.gui.gui_utilities import _is_primitive_type
    
    # Literal types should be True (they get special dropdown UI)
    assert _is_primitive_type('Literal["volume", "full"]') == True
    assert _is_primitive_type("Literal[1, 2, 3]") == True
    assert _is_primitive_type('Literal["a", "b", "c"]') == True


def test_non_primitive_port_value_detection():
    """
    Test that _is_non_primitive_value correctly identifies non-primitive values.
    
    Note: This function checks VALUES, not TYPES. None is considered non-primitive
    because it's not a str/int/float/bool. The type-based logic is handled by
    _is_primitive_type() instead.
    """
    from aiflow.gui.gui_utilities import _is_non_primitive_value
    from aiflow.core import NotData
    
    # NotData is a special marker, not primitive
    assert _is_non_primitive_value(NotData) == False
    
    # Primitive types should return False
    assert _is_non_primitive_value("string") == False
    assert _is_non_primitive_value(42) == False
    assert _is_non_primitive_value(3.14) == False
    assert _is_non_primitive_value(True) == False
    
    # None is considered non-primitive (not in str/int/float/bool tuple)
    # This is legacy behavior - type checking is done by _is_primitive_type() now
    assert _is_non_primitive_value(None) == True
    
    # Non-primitive types should return True
    assert _is_non_primitive_value(CustomClass()) == True
    assert _is_non_primitive_value([1, 2, 3]) == True
    assert _is_non_primitive_value({"key": "value"}) == True
    assert _is_non_primitive_value((1, 2, 3)) == True


def test_non_primitive_default_is_rejected():
    """
    Port *defaults* must be JSON primitives so the GUI can render an editable
    field and the workflow can be saved as JSON.  Non-primitives belong on the
    value side, not the default side.
    """
    import pytest
    from aiflow.core.graph import Node

    node = Node("TestNode")
    with pytest.raises(TypeError, match="CustomClass"):
        node.add_input("non_prim_port", port_type=CustomClass,
                       default=CustomClass("test_value"))


def test_literal_string_default_is_accepted():
    """Literal["a"] and Literal["a", "b"] with string args must not raise.

    Pattern used by nodes like SlurmExecutor:  partition: str = Literal["normal"]
    The Literal is normalized to its first arg so the port holds a real string.
    """
    from typing import Literal
    from aiflow.core.graph import Node

    node = Node("TestNode")
    node.add_input("partition", port_type=str, default=Literal["normal"])
    assert node.inputs["partition"].value == "normal"
    assert node.inputs["partition"].default == "normal"

    node2 = Node("TestNode2")
    node2.add_input("mode", default=Literal["a", "b"])
    assert node2.inputs["mode"].value == "a"
    assert node2.inputs["mode"].default == "a"


def test_literal_non_string_primitives_accepted():
    """Literal of ints/bools is also valid — args are still JSON primitives."""
    from typing import Literal
    from aiflow.core.graph import Node

    node = Node("TestNode")
    node.add_input("count", default=Literal[1, 2, 3])
    assert node.inputs["count"].value == 1


def test_gui_data_non_primitive_ports_with_values():
    """
    Test that gui_data sends 'NonPrimitive' as type for ports holding a
    non-primitive value.
    """
    from aiflow.core.graph import Graph, Node
    from aiflow.gui.gui_utilities import gui_data

    graph = Graph()
    node = Node("TestNode")

    # Add a port carrying a non-primitive value
    custom_obj = CustomClass("test_value")
    node.add_input("non_prim_port", port_type=CustomClass, value=custom_obj)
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
    
    # Value should be something non-empty (the value exists)
    # but we don't check exact value since it's _to_jsonifyable result
    assert target_values[idx] != "", "Non-primitive port with default should not have empty value"


def test_gui_data_primitive_ports_unchanged():
    """
    Test that primitive ports still send their actual types (not 'NonPrimitive').
    """
    from aiflow.core.graph import Graph, Node
    from aiflow.gui.gui_utilities import gui_data
    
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
    from aiflow.core.graph import Graph, Node
    from aiflow.gui.gui_utilities import gui_data
    from aiflow.core import NotData
    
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


def test_gui_data_connected_ports_preserve_type():
    """
    Test that connected ports preserve their original type and have NotData as value.
    
    With the new type detection logic, port types are determined solely by the
    type annotation (str/int/float/bool are primitive, everything else is NonPrimitive).
    Connection status does not change the type string - only the value changes to NotData.
    """
    from aiflow.core.graph import Graph, Node, Edge
    from aiflow.gui.gui_utilities import gui_data
    from aiflow.core import NotData
    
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
    
    # Connected port should preserve its original type ("str" is primitive)
    assert gui_datum.target_types[idx] == "str", \
        f"Connected port should preserve type 'str', got '{gui_datum.target_types[idx]}'"
    
    # Connected port should have NotData as value
    assert gui_datum.target_values[idx] == NotData, \
        "Connected port should have NotData as value"


def test_to_jsonifyable_non_primitive_values():
    """
    Test that _to_jsonifyable returns 'NonPrimitive' for non-primitive values.
    """
    from aiflow.gui.gui_utilities import _to_jsonifyable
    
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
    from aiflow.core.graph import Graph, Node
    from aiflow.gui.gui_utilities import gui_data
    
    graph = Graph()
    node_a = Node("NodeA")
    node_a.add_output("out")
    
    node_b = Node("NodeB")
    # Port with Node type (non-primitive)
    node_b.add_input("node_input", port_type=Node, value=node_a)
    node_b.add_output("out")
    
    graph.add_node(node_a)
    graph.add_node(node_b)
    
    # Get GUI data for NodeB
    gui_datum = gui_data(node_b, key="NodeB")
    
    idx = gui_datum.target_labels.index("node_input")
    
    # Node types should be marked as "NonPrimitive"
    assert gui_datum.target_types[idx] == "NonPrimitive", \
        f"Node type port should be 'NonPrimitive', got '{gui_datum.target_types[idx]}'"