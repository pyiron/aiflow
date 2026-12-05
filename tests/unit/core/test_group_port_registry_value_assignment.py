"""
Test that GroupPortRegistry supports value assignment for WorkflowGroup inputs.
"""

import numpy as np
import pytest

from aiflow.core import Workflow, as_function_node
from aiflow.core.groups import group_node
from fixtures.nodes import Ambiguous, HoldGroup


class TestGroupPortRegistryValueAssignment:
    """Test that GroupPortRegistry supports both Port and value assignment."""

    def test_workflowgroup_input_value_assignment(self):
        """Test that we can assign scalar values to WorkflowGroup input ports."""

        @as_function_node("result")
        def Add(x: int, y: int) -> int:
            return x + y

        @group_node("sum")
        def Simple_Add_Group(x: int, y: int = 10):
            wf = Workflow("inner_add")
            wf.add = Add(x=x, y=y)
            return wf.add

        # Create workflow and group
        wf = Workflow("test")
        wf.my_group = Simple_Add_Group(x=5, y=3)

        # Test 1: Direct value assignment
        original_x = wf.my_group.inputs.x.value
        assert original_x == 5

        wf.my_group.inputs.x = 100
        assert wf.my_group.inputs.x.value == 100
        assert wf.my_group.inputs.x.ready is True

        # Reset
        wf.my_group.inputs.x = original_x
        assert wf.my_group.inputs.x.value == original_x

    def test_workflowgroup_multiple_value_assignments(self):
        """Test that we can assign multiple values in succession (simulating iteration)."""

        @as_function_node("result")
        def Multiply(x: int, y: int) -> int:
            return x * y

        @group_node("product")
        def Multiply_Group(x: int, y: int = 2):
            wf = Workflow("inner_mult")
            wf.mult = Multiply(x=x, y=y)
            return wf.mult

        wf = Workflow("test")
        wf.my_group = Multiply_Group(x=1, y=10)

        # Simulate iteration
        values = [10, 20, 30, 40, 50]
        for i, val in enumerate(values):
            wf.my_group.inputs.x = val
            assert wf.my_group.inputs.x.value == val
            assert wf.my_group.inputs.x.ready is True

    def test_workflowgroup_output_ports_dont_support_value_assignment(self):
        """
        Output PortCollection does not support scalar value assignment via
        attribute access — unknown attribute names fall through to
        object.__setattr__ silently.  The registry (output_aliases) still
        raises TypeError for non-Port assignment.
        """

        @as_function_node("result")
        def Add(x: int, y: int) -> int:
            return x + y

        @group_node("sum")
        def Add_Group(x: int, y: int):
            wf = Workflow("inner")
            wf.add = Add(x=x, y=y)
            return wf.add

        wf = Workflow("test")
        wf.group = Add_Group(x=5, y=3)

        # output_aliases (GroupPortRegistry) raises TypeError for scalar assignment
        with pytest.raises(TypeError, match="Expected a Port instance"):
            wf.group.output_aliases.sum = 42

    def test_workflowgroup_nonexistent_alias_value_assignment_fails(self):
        """
        Assigning a scalar to a non-existent alias on output_aliases raises TypeError.
        """

        @as_function_node("result")
        def Add(x: int, y: int) -> int:
            return x + y

        @group_node("sum")
        def Add_Group(x: int, y: int):
            wf = Workflow("inner")
            wf.add = Add(x=x, y=y)
            return wf.add

        wf = Workflow("test")
        wf.group = Add_Group(x=5, y=3)

        # Non-existent alias on output_aliases raises TypeError
        with pytest.raises(TypeError, match="Expected a Port instance"):
            wf.group.output_aliases.nonexistent = 42

    def test_workflowgroup_value_assignment_with_different_types(self):
        """Test that value assignment works with different scalar types."""

        @as_function_node("result")
        def Process(name: str, value: float, count: int) -> str:
            return f"{name}: {value * count}"

        @group_node("result")
        def Process_Group(name: str, value: float = 1.0, count: int = 2):
            wf = Workflow("inner")
            wf.process = Process(name=name, value=value, count=count)
            return wf.process

        wf = Workflow("test")
        wf.group = Process_Group(name="test", value=2.5, count=3)

        # Test string assignment
        wf.group.inputs.name = "new_name"
        assert wf.group.inputs.name.value == "new_name"

        # Test float assignment
        wf.group.inputs.value = 5.5
        assert wf.group.inputs.value.value == 5.5

        # Test int assignment
        wf.group.inputs.count = 10
        assert wf.group.inputs.count.value == 10

    def test_workflowgroup_value_assignment_doesnt_affect_other_instances(self):
        """Test that value assignment to one group doesn't affect other instances."""

        @as_function_node("result")
        def Add(x: int, y: int) -> int:
            return x + y

        @group_node("sum")
        def Add_Group(x: int, y: int):
            wf = Workflow("inner")
            wf.add = Add(x=x, y=y)
            return wf.add

        wf = Workflow("test")
        wf.group1 = Add_Group(x=5, y=3)
        wf.group2 = Add_Group(x=10, y=20)

        # Change group1's x value
        wf.group1.inputs.x = 999

        # group2 should be unaffected
        assert wf.group1.inputs.x.value == 999
        assert wf.group2.inputs.x.value == 10

    def test_workflowgroup_port_readback_after_value_assignment(self):
        """Test that we can read port values back after assignment."""

        @as_function_node("result")
        def Add(x: int, y: int) -> int:
            return x + y

        @group_node("sum")
        def Add_Group(x: int, y: int):
            wf = Workflow("inner")
            wf.add = Add(x=x, y=y)
            return wf.add

        wf = Workflow("test")
        wf.group = Add_Group(x=5, y=3)

        # Assign value
        wf.group.inputs.x = 123

        # Read back via port access
        port = wf.group.inputs.x
        assert port.value == 123
        assert port.ready is True

        # Read back via .value property
        assert wf.group.inputs.x.value == 123

    def test_workflowgroup_value_assignment_then_run(self):
        """Test that value assignment persists through node execution."""

        @as_function_node("result")
        def Add(x: int, y: int) -> int:
            return x + y

        @group_node("sum")
        def Add_Group(x: int, y: int):
            wf = Workflow("inner")
            wf.add = Add(x=x, y=y)
            return wf.add

        wf = Workflow("test")
        wf.group = Add_Group(x=5, y=3)

        # Change value
        wf.group.inputs.x = 100
        wf.group.inputs.y = 200

        # Execute and check result
        wf.run()
        result = wf.group.outputs.sum.value
        assert result == 300  # 100 + 200

    def test_workflowgroup_keys_method(self):
        """
        PortCollection.keys() returns a list.
        input_aliases.keys() / output_aliases.keys() also return lists.
        """

        @as_function_node("result")
        def Add(x: int, y: int) -> int:
            return x + y

        @group_node("sum")
        def Add_Group(x: int, y: int):
            wf = Workflow("inner")
            wf.add = Add(x=x, y=y)
            return wf.add

        wf = Workflow("test")
        wf.group = Add_Group(x=5, y=3)

        # PortCollection.keys() returns a list (after Option B fix)
        input_keys = wf.group.inputs.keys()
        assert isinstance(input_keys, list)
        assert set(input_keys) == {"x", "y"}

        output_keys = wf.group.outputs.keys()
        assert isinstance(output_keys, list)
        assert output_keys == ["sum"]

        # input_aliases / output_aliases also expose .keys()
        assert isinstance(wf.group.input_aliases.keys(), list)
        assert set(wf.group.input_aliases.keys()) == {"x", "y"}

        assert isinstance(wf.group.output_aliases.keys(), list)
        assert wf.group.output_aliases.keys() == ["sum"]

        # Empty registry test — use input_aliases._aliases, not inputs._aliases
        wf.group2 = Add_Group(x=1, y=1)

        for alias in list(wf.group2.input_aliases._aliases.keys()):
            del wf.group2.input_aliases._aliases[alias]

        assert wf.group2.input_aliases.keys() == []


@pytest.mark.parametrize("make", [lambda: np.arange(5), Ambiguous, lambda: 3])
def test_a_group_can_be_built_with_a_value_that_has_no_truth_value(make):
    """Building a group from a factory argument never takes the truth value of
    a comparison of user values; the value reaches the inner node."""
    value = make()
    group = HoldGroup(obj=value)
    assert group.inputs["obj"].value is value
    assert group.run() is value
