"""
Test that reserved port names are detected and reported with clear error messages.
"""

import pytest
from pyiron_core.src.core.node import as_function_node, as_inp_dataclass_node, as_out_dataclass_node
from dataclasses import dataclass


class TestReservedPortNames:
    """Test that reserved keyword 'label' is caught early."""

    def test_as_function_node_with_reserved_label(self):
        """Test that using 'label' as a parameter raises a clear error when instantiated."""
        
        # The decorator itself doesn't raise an error, but instantiation does
        @as_function_node
        def report(label: str, value: float):
            """Print a labelled result."""
            result_msg = f"  [report] {label}: {value:.4f}"
            print(result_msg)
            return result_msg
        
        with pytest.raises(ValueError) as exc_info:
            node = report()
        
        error_msg = str(exc_info.value)
        assert "Cannot use reserved keyword 'label' as an input port name" in error_msg
        assert "Reserved port names are: label" in error_msg
        assert "Please rename the parameter in your function 'report'" in error_msg

    def test_as_function_node_with_name_parameter_works(self):
        """Test that using 'name' as a parameter now works (only 'label' is reserved)."""
        
        # 'name' is no longer reserved, so this should work fine
        @as_function_node("result")
        def process(name: str, data: int):
            """Process with a name parameter."""
            return data * 2
        
        # Should not raise an error
        node = process(name="test", data=5)
        assert node.inputs.name.value == "test"
        assert node.inputs.data.value == 5
        # Execute the node to get the output
        node.run()
        assert node.outputs.result.value == 10

    def test_as_inp_dataclass_node_with_reserved_label(self):
        """Test that using 'label' as a dataclass field raises a clear error when instantiated."""
        
        # The decorator itself doesn't raise an error, but instantiation does
        @as_inp_dataclass_node
        @dataclass
        class BadConfig:
            label: str
            value: float = 1.0
        
        with pytest.raises(ValueError) as exc_info:
            node = BadConfig()
        
        error_msg = str(exc_info.value)
        assert "Cannot use reserved keyword 'label' as a port name in dataclass 'BadConfig'" in error_msg
        assert "Reserved port names are: label" in error_msg
        assert "Please rename the field in your dataclass" in error_msg

    def test_as_out_dataclass_node_with_reserved_label(self):
        """Test that using 'label' as a dataclass field doesn't break output nodes."""
        # Output dataclass nodes create output ports from fields, not input ports
        # 'label' is only reserved for input ports
        @as_out_dataclass_node
        @dataclass
        class GoodOutput:
            label: str
            value: float = 1.0
        
        # Should work fine - output ports can be named 'label'
        node = GoodOutput()
        assert "label" in node.outputs
        assert "value" in node.outputs

    def test_normal_function_works(self):
        """Test that normal functions without reserved names still work."""
        @as_function_node
        def add(a: float, b: float):
            result = a + b
            return result
        
        node = add(a=3.0, b=4.0)
        assert node.inputs.a.value == 3.0
        assert node.inputs.b.value == 4.0
        assert "a" in node.inputs
        assert "b" in node.inputs

    def test_normal_dataclass_works(self):
        """Test that normal dataclasses without reserved names still work."""
        @as_inp_dataclass_node
        @dataclass
        class Config:
            learning_rate: float = 1e-3
            epochs: int = 10

        node = Config(learning_rate=0.01, epochs=20)
        assert node.inputs.learning_rate.value == 0.01
        assert node.inputs.epochs.value == 20
        assert "learning_rate" in node.inputs
        assert "epochs" in node.inputs


class TestReservedPortAutoCreate:
    """store/executor/debug can be passed at construction even when not in the signature."""

    def test_function_node_store_true(self):
        @as_function_node("result")
        def Add(x: float, y: float) -> float:
            return x + y

        node = Add(x=1.0, y=2.0, store=True)
        assert "store" in node.inputs
        assert node.inputs["store"].value is True
        assert node.inputs["store"].default is False

    def test_function_node_store_false(self):
        @as_function_node("result")
        def Add(x: float, y: float) -> float:
            return x + y

        node = Add(x=1.0, y=2.0, store=False)
        assert "store" in node.inputs
        assert node.inputs["store"].value is False

    def test_function_node_declared_store_unchanged(self):
        """Functions that already declare store in their signature still work."""
        @as_function_node("result")
        def Add(x: float, y: float, store: bool = False) -> float:
            return x + y

        node = Add(x=1.0, y=2.0, store=True)
        assert node.inputs["store"].value is True

    def test_function_node_executor_auto_create(self):
        @as_function_node("result")
        def Add(x: float, y: float) -> float:
            return x + y

        sentinel = object()
        node = Add(x=1.0, y=2.0, executor=sentinel)
        assert "executor" in node.inputs
        assert node.inputs["executor"].value is sentinel

    def test_function_node_debug_auto_create(self):
        @as_function_node("result")
        def Add(x: float, y: float) -> float:
            return x + y

        node = Add(x=1.0, y=2.0, debug=True)
        assert "debug" in node.inputs
        assert node.inputs["debug"].value is True

    def test_dataclass_node_store_auto_create(self):
        @as_inp_dataclass_node
        @dataclass
        class Params:
            lr: float = 1e-3

        node = Params(lr=0.01, store=True)
        assert "store" in node.inputs
        assert node.inputs["store"].value is True
        assert node.inputs["store"].default is False

    def test_unknown_kwarg_still_raises(self):
        @as_function_node("result")
        def Add(x: float, y: float) -> float:
            return x + y

        with pytest.raises(ValueError, match='Input port "unknown"'):
            Add(x=1.0, y=2.0, unknown=99)