"""``aiflow.core.stdlib.controls``: Branch, WhileLoop, Map, Sweep and Reduce."""

import concurrent.futures
import math

import numpy as np
import pytest

from aiflow.core import as_function_node
from aiflow.core.stdlib.controls import Branch, Map, Reduce, Sweep, WhileLoop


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
def CountUp(x: int = 0, stop_at: int = 10):
    """Count up until ``stop_at`` is passed."""
    x_new = x + 1
    done = x_new > stop_at
    return x_new, done


@as_function_node
def AppendStep(history: list | None = None, length: int = 3):
    """Grow a list by one entry; done once it has ``length`` entries."""
    history = [*(history or []), len(history or [])]
    done = len(history) >= length
    return history, done


@as_function_node
def ThreeOutputs(x: float = 0.0):
    x_new = x + 1
    done = True
    residual = 0.0
    return x_new, done, residual


@as_function_node
def DivMod(x: int = 0, divisor: int = 1):
    quotient, remainder = divmod(x, divisor)
    return quotient, remainder


def test_nodes_live_in_the_stdlib():
    for node in (Map(), Sweep(), Reduce(), Branch(), WhileLoop()):
        assert type(node).__module__ == "aiflow.core.stdlib.controls"


def test_the_sweep_executor_port_has_the_reserved_port_type():
    from aiflow.core.node import _RESERVED_PORT_DEFAULTS

    executor_type, _ = _RESERVED_PORT_DEFAULTS["executor"]
    for node in (Map(), Sweep()):
        assert node.inputs.executor.type is executor_type


@pytest.mark.parametrize("condition, expected", [(True, 4.0), (False, 9.0)])
def test_branch_pulls_only_the_selected_node(condition, expected):
    out = Branch(
        condition=condition, then_node=Square(x=2.0), else_node=Square(x=3.0)
    ).run()
    assert out == expected


def test_while_loop_starts_from_the_template_and_stops_when_done():
    x, n_steps = WhileLoop(step=CountUp(x=2, stop_at=5), max_steps=10).run()
    assert (x, n_steps) == (6, 4)


def test_while_loop_raises_when_max_steps_do_not_finish_it():
    with pytest.raises(RuntimeError, match="did not finish within 5 steps"):
        WhileLoop(step=CountUp(x=0, stop_at=100), max_steps=5).run()


def test_while_loop_carries_any_type_through_the_named_port():
    history, n_steps = WhileLoop(
        step=AppendStep(length=3), loop_variable="history"
    ).run()
    assert (history, n_steps) == ([0, 1, 2], 3)


def test_while_loop_rejects_a_loop_variable_that_is_not_a_port():
    with pytest.raises(ValueError, match="'y' is not an input port"):
        WhileLoop(step=CountUp(), loop_variable="y").run()


@pytest.mark.parametrize("step", [Square, ThreeOutputs])
def test_while_loop_needs_a_step_with_two_outputs(step):
    with pytest.raises(ValueError, match="a loop step needs two"):
        WhileLoop(step=step()).run()


def test_while_loop_leaves_the_template_as_it_was():
    template = CountUp(x=1, stop_at=3)
    WhileLoop(step=template).run()
    assert template.inputs.x.value == 1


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


class SerialisingExecutor:
    """Serialises every task as a process or cluster executor does, then runs it."""

    def submit(self, fn, *args, **kwargs):
        import cloudpickle

        fn, args, kwargs = cloudpickle.loads(cloudpickle.dumps((fn, args, kwargs)))
        future = concurrent.futures.Future()
        try:
            future.set_result(fn(*args, **kwargs))
        except Exception as exc:  # surfaced through the future, as in a real pool
            future.set_exception(exc)
        return future


@pytest.fixture(params=["sequential", "threads", "serialising"])
def executor(request):
    """No executor, one in this process, and one that serialises every task."""
    if request.param == "sequential":
        yield None
    elif request.param == "threads":
        with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
            yield pool
    else:
        yield SerialisingExecutor()


def test_sweep_returns_one_record_per_cell_in_order(executor):
    records = Sweep(
        node=Square(), input_label="x", values=[3.0, 1.0, 2.0], executor=executor
    ).run()
    assert records == [
        {"x": 3.0, "y": 9.0, "error": None},
        {"x": 1.0, "y": 1.0, "error": None},
        {"x": 2.0, "y": 4.0, "error": None},
    ]


def test_sweep_records_a_failing_cell_and_goes_on(executor):
    records = Sweep(
        node=Fragile(), input_label="x", values=[4.0, -1.0], executor=executor
    ).run()
    assert records == [
        {"x": 4.0, "y": 2.0, "error": None},
        {"x": -1.0, "y": None, "error": "ValueError: negative"},
    ]


def test_sweep_records_every_label_and_every_output(executor):
    records = Sweep(
        node=DivMod(),
        input_label="x, divisor",
        values=[(7, 2), {"x": 9, "divisor": 4}, (1, 0)],
        executor=executor,
    ).run()
    assert records == [
        {"x": 7, "divisor": 2, "quotient": 3, "remainder": 1, "error": None},
        {"x": 9, "divisor": 4, "quotient": 2, "remainder": 1, "error": None},
        {
            "x": 1,
            "divisor": 0,
            "quotient": None,
            "remainder": None,
            "error": "ZeroDivisionError: integer division or modulo by zero",
        },
    ]


@pytest.mark.slow
def test_sweep_runs_its_cells_in_a_process_pool():
    from fixtures.nodes import Square as SquareInt

    with concurrent.futures.ProcessPoolExecutor(max_workers=2) as pool:
        records = Sweep(
            node=SquareInt(), input_label="n", values=[3, 2], executor=pool
        ).run()
    assert records == [
        {"n": 3, "out": 9, "error": None},
        {"n": 2, "out": 4, "error": None},
    ]


def test_sweep_rejects_a_node_with_an_output_called_error():
    ran = []

    @as_function_node
    def Fit(x: float = 0.0):
        ran.append(x)
        value = 2 * x
        error = 0.1
        return value, error

    with pytest.raises(ValueError, match="output called 'error'"):
        Sweep(node=Fit(), input_label="x", values=[1.0]).run()
    assert ran == [], "the check must come before any cell runs"


def test_sweep_keys_an_input_called_error_with_a_prefix():
    @as_function_node
    def Scaled(error: float = 0.0):
        y = 2 * error
        return y

    records = Sweep(node=Scaled(), input_label="error", values=[1.0]).run()
    assert records == [{"input_error": 1.0, "y": 2.0, "error": None}]


def test_sweep_keys_an_input_named_like_an_output_with_a_prefix():
    @as_function_node
    def Increment(y: float = 0.0):
        y = y + 1
        return y

    records = Sweep(node=Increment(), input_label="y", values=[1.0]).run()
    assert records == [{"input_y": 1.0, "y": 2.0, "error": None}]


def test_sweep_leaves_the_template_as_it_was():
    template = Square(x=5.0)
    Sweep(node=template, input_label="x", values=[1.0, 2.0]).run()
    assert template.inputs.x.value == 5.0
