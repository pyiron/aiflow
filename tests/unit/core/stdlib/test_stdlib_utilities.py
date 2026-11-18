"""``aiflow.core.stdlib.utilities``: list, range and object helpers."""

from types import SimpleNamespace

import numpy as np
import pytest

from aiflow.core.stdlib import utilities as u


def test_list_helpers():
    assert u.GetItem(obj=[1, 2, 3], index=1).run() == 2
    assert u.GetItem(obj={"a": 1}, index="a").run() == 1
    assert u.Prepend(x=0, xs=[1, 2]).run() == [0, 1, 2]
    assert u.Prepend(x=0).run() == [0]
    assert u.Append(xs=[1, 2], x=3).run() == [1, 2, 3]


def test_list_of_skips_unset_inputs():
    node = u.ListOfFloats()
    node.inputs.x1 = 1.5
    assert node.run() == [1.5]


def test_range():
    assert u.Range(start=2, stop=8, step=2).run() == [2, 4, 6]


@pytest.mark.parametrize(
    "x_min, x_max, num_points, endpoint",
    [(0, 10, 50, True), (0, 1, 4, False), (-2.5, 3.0, 7, True), (1, 1, 3, True)],
)
def test_linspace_matches_numpy(x_min, x_max, num_points, endpoint):
    out = u.Linspace(
        x_min=x_min, x_max=x_max, num_points=num_points, endpoint=endpoint
    ).run()
    assert isinstance(out, list)
    np.testing.assert_allclose(
        out, np.linspace(x_min, x_max, num_points, endpoint=endpoint)
    )
    if endpoint and num_points > 1:
        assert out[-1] == x_max


@pytest.mark.parametrize("num_points, expected", [(0, []), (1, [2.0])])
def test_linspace_edge_cases(num_points, expected):
    assert u.Linspace(x_min=2.0, x_max=5.0, num_points=num_points).run() == expected


def test_get_attribute_raises_for_a_missing_attribute():
    obj = SimpleNamespace(a=1)
    assert u.GetAttribute(obj=obj, attr="a").run() == 1
    with pytest.raises(AttributeError):
        u.GetAttribute(obj=obj, attr="missing").run()


def test_get_attribute_output_is_untyped():
    assert u.GetAttribute().outputs.value.type is None


def test_or():
    assert u.Or(x=True, y=False).run() is True


def test_dict_of_keys_each_input_by_its_port_name():
    assert u.DictOf(key1=1, key2="b").run() == {"key1": 1, "key2": "b"}
    assert u.DictOf(items={"a": 1, "b": None}).run() == {"a": 1, "b": None}


@pytest.mark.parametrize(
    "literal, expected",
    [
        ("3", 3),
        ("2.5", 2.5),
        ("['Al', 'Cu']", ["Al", "Cu"]),
        ("[(1, 'a'), (2, 'b')]", [(1, "a"), (2, "b")]),
    ],
)
def test_value_parses_a_python_literal(literal, expected):
    assert u.Value(literal=literal).run() == expected


def test_value_does_not_evaluate_code():
    with pytest.raises(ValueError):
        u.Value(literal="__import__('os').getcwd()").run()


def test_zip_pairs_up_lists_of_equal_length():
    assert u.Zip(a=[1, 2], b=["x", "y"]).run() == [(1, "x"), (2, "y")]
    with pytest.raises(ValueError):
        u.Zip(a=[1, 2], b=["x"]).run()


def test_product_gives_every_combination_last_list_fastest():
    out = u.Product(lists={"a": [1, 2], "b": ["x", "y"], "c": [True]}).run()
    assert out == [(1, "x", True), (1, "y", True), (2, "x", True), (2, "y", True)]


def test_zip_and_product_feed_a_multi_label_sweep():
    from aiflow.core import as_function_node
    from aiflow.core.stdlib.controls import Map

    @as_function_node
    def Join(a: int = 0, b: str = ""):
        joined = f"{a}{b}"
        return joined

    cells = u.Product(a=[1, 2], b=["x", "y"]).run()
    assert Map(node=Join(), input_label="a, b", values=cells).run() == [
        "1x",
        "1y",
        "2x",
        "2y",
    ]


def test_len():
    assert u.Len(obj=[1, 2, 3]).run() == 3


@pytest.mark.parametrize(
    "node, x, y, expected",
    [
        (u.Equal, 1, 1, True),
        (u.Equal, "a", "b", False),
        (u.Less, 1, 2, True),
        (u.Less, 2, 2, False),
        (u.Greater, 3, 2, True),
        (u.Greater, 2, 2, False),
        (u.And, True, False, False),
        (u.And, True, True, True),
        (u.Or, False, False, False),
    ],
)
def test_comparisons_and_boolean_nodes(node, x, y, expected):
    assert node(x=x, y=y).run() is expected


def test_comparisons_and_boolean_nodes_work_element_wise_on_arrays():
    a, b = np.array([1, 2, 3]), np.array([3, 2, 1])
    np.testing.assert_array_equal(u.Less(x=a, y=b).run(), [True, False, False])
    np.testing.assert_array_equal(u.And(x=a > 1, y=b > 1).run(), [False, True, False])


@pytest.mark.parametrize("x, expected", [(True, False), (False, True)])
def test_not(x, expected):
    assert u.Not(x=x).run() is expected


def test_a_comparison_drives_a_branch():
    from aiflow.core import Workflow
    from aiflow.core.stdlib.controls import Branch

    wf = Workflow("pick")
    wf.small = u.Value(literal="1")
    wf.large = u.Value(literal="2")
    wf.is_small = u.Less(x=3, y=5)
    wf.pick = Branch(condition=wf.is_small, then_node=wf.small, else_node=wf.large)
    wf.run()
    assert wf.pick.outputs.result.value == 1
