"""``aiflow.core.stdlib.utilities``: list, range and object helpers."""

from types import SimpleNamespace

import numpy as np
import pytest

from aiflow.core.stdlib import utilities as u


def test_list_helpers():
    assert u.Index(values=[1, 2, 3], index=1).run() == 2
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


def test_attributes():
    obj = SimpleNamespace(a=1)
    assert u.GetAttribute(obj=obj, attr="a").run() == 1
    assert u.GetAttribute(obj=obj, attr="missing").run() is None
    assert u.SetAttribute(obj=obj, attr="b", val=2).run().b == 2


def test_set_attribute_output_is_untyped_like_get_attribute():
    assert u.SetAttribute().outputs.obj.type is None
    assert u.GetAttribute().outputs.value.type is None


def test_or():
    assert u.Or(x=True, y=False).run() is True
