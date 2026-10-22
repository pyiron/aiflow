"""``aiflow.core.stdlib.controls``: branch, loop_until, iterate and IterToDataFrame."""

import math
import sys

import numpy as np
import pytest

from aiflow.core import as_function_node
from aiflow.core.stdlib.controls import IterToDataFrame, branch, iterate, loop_until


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
def recursive(x: int, stop_at: int = 10) -> tuple[int, bool]:
    """Count up until ``stop_at`` is passed."""
    x_new = x + 1
    break_condition = x_new > stop_at
    return x_new, break_condition


def test_nodes_live_in_the_stdlib():
    for node in (IterToDataFrame(), iterate(), branch(), loop_until()):
        assert type(node).__module__ == "aiflow.core.stdlib.controls"


def test_the_sweep_executor_port_has_the_reserved_port_type():
    from aiflow.core.node import _RESERVED_PORT_DEFAULTS

    executor_type, _ = _RESERVED_PORT_DEFAULTS["executor"]
    for node in (IterToDataFrame(), iterate()):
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
def test_iterate_over_a_list_or_an_array(values):
    out = iterate(node=Square(), input_label="x", values=values).run()
    assert list(out) == [1.0, 4.0, 9.0]


def test_iter_to_dataframe_records_a_failed_cell_as_missing():
    sweep = IterToDataFrame(node=Fragile(), input_label="x", values=[4.0, -1.0, 9.0])
    sweep.run()
    df = sweep.outputs.df.value
    assert list(df["x"]) == [4.0, -1.0, 9.0]
    assert df["y"][0] == 2.0 and math.isnan(df["y"][1]) and df["y"][2] == 3.0
    assert df["error"][1] == "ValueError: negative"


def test_iter_to_dataframe_without_pandas_says_how_to_get_it(monkeypatch):
    monkeypatch.setitem(sys.modules, "pandas", None)
    sweep = IterToDataFrame(node=Square(), input_label="x", values=[1.0])
    with pytest.raises(Exception, match="pip install pandas"):
        sweep.run()


def test_iterate_does_not_need_pandas(monkeypatch):
    monkeypatch.setitem(sys.modules, "pandas", None)
    assert iterate(node=Square(), input_label="x", values=[2.0, 3.0]).run() == [
        4.0,
        9.0,
    ]
