"""``aiflow.core.stdlib.controls``: branch, loop_until, Map and Reduce."""

import math

import numpy as np
import pytest

from aiflow.core import as_function_node
from aiflow.core.stdlib.controls import Map, Reduce, branch, loop_until


@as_function_node
def Square(x: float = 0.0):
    y = x * x
    return y


@as_function_node
def Fragile(x: float = 0.0):
    if x < 0:
        raise ValueError("negative")
    y = math.sqrt(x)
    return y


@as_function_node
def Add(acc: float = 0.0, x: float = 0.0):
    total = acc + x
    return total


@as_function_node
def recursive(x: int, stop_at: int = 10) -> tuple[int, bool]:
    """Count up until ``stop_at`` is passed."""
    x_new = x + 1
    break_condition = x_new > stop_at
    return x_new, break_condition


def test_nodes_live_in_the_stdlib():
    for node in (Map(), Reduce(), branch(), loop_until()):
        assert type(node).__module__ == "aiflow.core.stdlib.controls"


def test_the_sweep_executor_port_has_the_reserved_port_type():
    from aiflow.core.node import _RESERVED_PORT_DEFAULTS

    executor_type, _ = _RESERVED_PORT_DEFAULTS["executor"]
    for node in (Map(),):
        assert node.inputs.executor.type is executor_type


@pytest.mark.parametrize("condition, expected", [(True, 4.0), (False, 9.0)])
def test_branch_pulls_only_the_selected_node(condition, expected):
    out = branch(
        condition=condition, then_node=Square(x=2.0), else_node=Square(x=3.0)
    ).run()
    assert out == expected


def test_loop_until_stops_at_the_break_condition():
    out = loop_until(recursive_function=recursive(x=0, stop_at=3), max_steps=10).run()
    assert out == 4


def test_loop_until_stops_after_max_steps():
    out = loop_until(recursive_function=recursive(x=0, stop_at=100), max_steps=5).run()
    assert out == 5


@pytest.mark.parametrize("values", [[1.0, 2.0, 3.0], np.array([1.0, 2.0, 3.0])])
def test_map_over_a_list_or_an_array(values):
    out = Map(node=Square(), input_label="x", values=values).run()
    assert out == [1.0, 4.0, 9.0]


def test_map_of_one_value_is_a_list():
    assert Map(node=Square(), input_label="x", values=[3.0]).run() == [9.0]


def test_map_raises_on_a_failing_cell():
    with pytest.raises(ValueError, match="negative"):
        Map(node=Fragile(), input_label="x", values=[4.0, -1.0]).run()


def test_map_leaves_the_template_as_it_was():
    template = Square(x=5.0)
    Map(node=template, input_label="x", values=[1.0, 2.0]).run()
    assert template.inputs.x.value == 5.0


def test_reduce_folds_the_values_in_order():
    @as_function_node
    def Concat(acc: str = "", x: str = ""):
        joined = acc + x
        return joined

    out = Reduce(
        node=Concat(), input_label="acc, x", values=["a", "b", "c"], initial=">"
    ).run()
    assert out == ">abc"


def test_reduce_of_no_values_is_the_initial_value():
    assert Reduce(node=Add(), input_label="acc, x", values=[], initial=7.0).run() == 7.0


def test_reduce_needs_two_labels():
    with pytest.raises(ValueError, match="must name two ports"):
        Reduce(node=Add(), input_label="x", values=[1.0], initial=0.0).run()
