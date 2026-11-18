"""``aiflow_evals.sweeps.IterToDataFrame``: one row per cell, a column per label."""

import math
from concurrent.futures import ThreadPoolExecutor

import pytest

from aiflow.core import as_function_node
from aiflow_evals.sweeps import IterToDataFrame


@as_function_node
def Affine(x: float = 0.0, a: float = 1.0, b: float = 0.0):
    y = a * x + b
    return y


@as_function_node
def Shift(y: float = 0.0, d: float = 0.0):
    y = y + d
    return y


@as_function_node
def Fragile(x: float = 0.0):
    if x < 0:
        raise ValueError("negative")
    y = math.sqrt(x)
    return y


def _df(node, input_label, values, executor=None):
    sweep = IterToDataFrame(
        node=node, input_label=input_label, values=values, executor=executor
    )
    sweep.run()
    return sweep.outputs.df.value


@pytest.mark.parametrize("parallel", [False, True])
def test_one_column_per_label_in_order(parallel):
    cells = [(1.0, 2.0, 0.0), (2.0, 2.0, 1.0), (3.0, -1.0, 0.5)]
    pool = ThreadPoolExecutor(max_workers=2) if parallel else None
    try:
        df = _df(Affine(), "x, a,b", cells, executor=pool)
    finally:
        if pool is not None:
            pool.shutdown()
    assert list(df.columns) == ["x", "a", "b", "y"]
    assert df["x"].tolist() == [1.0, 2.0, 3.0]
    assert df["y"].tolist() == [2.0, 5.0, -2.5]
    assert "error" not in df.columns


def test_dict_cells_fill_columns_in_label_order():
    cells = [{"b": 0.0, "x": 1.0, "a": 2.0}, {"a": -1.0, "b": 0.5, "x": 3.0}]
    df = _df(Affine(), "x,a,b", cells)
    assert list(df.columns) == ["x", "a", "b", "y"]
    assert df["y"].tolist() == [2.0, -2.5]


def test_a_label_that_clashes_with_an_output_gets_the_input_prefix():
    df = _df(Shift(), "y,d", [(1.0, 0.5)])
    assert list(df.columns) == ["input_y", "d", "y"]
    assert df.iloc[0].tolist() == [1.0, 0.5, 1.5]


@as_function_node
def Describe(x: float = 0.0):
    if x < 0:
        raise ValueError("negative")
    text = f"x={x}"
    return text


@as_function_node
def SplitSign(x: float = 0.0):
    if x < 0:
        raise ValueError("negative")
    sign = "+"
    size = abs(x)
    return sign, size


@pytest.mark.parametrize(
    "node, column, ok",
    [(Fragile(), "y", 2.0), (Describe(), "text", "x=4.0"), (SplitSign(), "sign", "+")],
)
def test_a_failed_cell_is_recorded_as_nan_whatever_the_output(node, column, ok):
    df = _df(node, "x", [4.0, -1.0])
    assert list(df["x"]) == [4.0, -1.0]
    assert df[column][0] == ok
    assert isinstance(df[column][1], float) and math.isnan(df[column][1])
    assert df["error"][1] == "ValueError: negative"
