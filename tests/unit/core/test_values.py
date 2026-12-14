"""Contract of the value codec (``aiflow.core.values``): every value of the
closed set comes back equal and of the same type from both its JSON and its
Python-source encoding; any other value raises ``UnsavableValue``."""

import enum
import json
import math
import pathlib
from collections import OrderedDict, namedtuple
from fractions import Fraction

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st
from hypothesis.extra import numpy as hnp

from aiflow.core.values import (
    MAX_ARRAY_SIZE,
    UnsavableValue,
    decode,
    encode,
    to_source,
)


def assert_same(actual, expected):
    """Equal values of the same type, recursively; nan equals nan."""
    assert type(actual) is type(expected), (actual, expected)
    if isinstance(expected, np.ndarray):
        assert actual.dtype == expected.dtype
        assert actual.shape == expected.shape
        np.testing.assert_array_equal(actual, expected)
    elif isinstance(expected, list | tuple):
        assert len(actual) == len(expected)
        for a, e in zip(actual, expected, strict=True):
            assert_same(a, e)
    elif isinstance(expected, dict):
        assert list(actual) == list(expected)
        for key in expected:
            assert_same(actual[key], expected[key])
    elif isinstance(expected, float | np.floating) and math.isnan(expected):
        assert math.isnan(actual)
    elif isinstance(expected, float | np.floating):
        assert actual == expected
        assert math.copysign(1, actual) == math.copysign(1, expected)  # -0.0
    else:
        assert actual == expected


def from_json(value):
    text = json.dumps(encode(value), allow_nan=False)
    return decode(json.loads(text))


def from_source(value):
    expression, imports = to_source(value)
    namespace: dict = {}
    for line in sorted(imports):
        exec(line, namespace)
    return eval(expression, namespace)


def short_id(value):
    return repr(value)[:40]


def assert_round_trips(value):
    assert_same(from_json(value), value)
    assert_same(from_source(value), value)


SCALARS = [
    None,
    True,
    False,
    0,
    -(2**70),
    1.5,
    -0.0,
    "",
    "text with 'quotes' and \"more\"\n",
    float("inf"),
    float("-inf"),
    float("nan"),
    (),
    (1,),
    (1, "a", (2.5, None)),
    pathlib.Path("a/b"),
    pathlib.PurePath("a/b"),
    pathlib.PurePosixPath("/abs/b c"),
    pathlib.PureWindowsPath(r"C:\data\x.txt"),
    np.bool_(True),
    np.int8(-3),
    np.int64(0),
    np.uint64(2**64 - 1),
    np.longlong(-1),
    np.ulonglong(1),
    np.float16(0.1),
    np.float32(0.1),
    np.float64(float("nan")),
    np.float64(-np.inf),
    np.array(3.5),
    np.array(7, dtype="int16"),
    np.array([], dtype="float64"),
    np.zeros((0, 3), dtype="uint8"),
    np.array([[1.0, np.nan], [np.inf, -np.inf]], dtype="float32"),
    np.array([True, False]),
    np.arange(24, dtype=">i4").reshape(2, 3, 4),
    np.arange(MAX_ARRAY_SIZE, dtype="float64"),
    {"$aiflow": "tuple", "items": [1]},
    {"$aiflow": "path", "nested": {"$aiflow": 1}},
]


@pytest.mark.parametrize("value", SCALARS, ids=short_id)
def test_values_of_the_set_round_trip(value):
    assert_round_trips(value)


@pytest.mark.parametrize("value", SCALARS, ids=short_id)
def test_values_round_trip_nested_in_lists_and_dicts(value):
    assert_round_trips([value, {"k": value, "t": (value,)}])


Point = namedtuple("Point", "x y")


class Thing:
    pass


class MyList(list):
    pass


class Colour(enum.IntEnum):
    RED = 1


class MyPath(type(pathlib.Path())):
    pass


UNSAVABLE = [
    Thing(),
    {1, 2},
    {1: "a"},
    {("a",): 1},
    1 + 2j,
    Fraction(1, 3),
    b"bytes",
    Point(1, 2),
    OrderedDict(a=1),
    MyList([1]),
    Colour.RED,
    MyPath("a"),
    np.array([1 + 2j]),
    np.array(["a"]),
    np.array([None], dtype=object),
    np.arange(MAX_ARRAY_SIZE + 1),
    np.complex128(1),
    np.longdouble(1),
    np.str_("a"),
    np.ma.masked_array([1, 2]),
]


@pytest.mark.parametrize("value", UNSAVABLE, ids=lambda v: type(v).__name__)
@pytest.mark.parametrize("nested", [False, True])
@pytest.mark.parametrize("function", [encode, to_source])
def test_other_values_are_refused_naming_where_and_type(function, nested, value):
    outer = {"a": [1, value]} if nested else value
    with pytest.raises(UnsavableValue) as info:
        function(outer, where="node.port")
    message = str(info.value)
    assert "node.port" in message
    assert type(value).__name__ in message
    assert info.value.where == "node.port"


def test_refusal_without_where_names_the_type():
    with pytest.raises(UnsavableValue, match="Thing"):
        encode(Thing())


def test_to_source_imports_are_complete_module_imports():
    assert to_source([float("inf"), pathlib.PurePosixPath("a/b")])[1] == {
        "import pathlib"
    }
    assert to_source(np.int64(0))[1] == {"import numpy as np"}


@pytest.mark.parametrize(
    "data",
    [
        {"$aiflow": "path", "class": "PurePath", "value": "a"},
        {"$aiflow": "path", "class": "__loader__", "value": "a"},
        {"$aiflow": "ndarray", "dtype": "object", "shape": [1], "data": [1]},
        {"$aiflow": "ndarray", "dtype": "complex128", "shape": [1], "data": [1]},
        {"$aiflow": "npscalar", "type": "complex128", "value": 1},
        {"$aiflow": "npscalar", "type": "longdouble", "value": 1},
        {"$aiflow": "npscalar", "type": "array", "value": 1},
        {"$aiflow": "unknown"},
    ],
    ids=short_id,
)
def test_decode_refuses_data_encode_does_not_write(data):
    with pytest.raises(ValueError):
        decode(data)


# ---------------------------------------------------------------------- #
#  Property: nested values of the set                                      #
# ---------------------------------------------------------------------- #

_dtypes = st.sampled_from(
    ["bool", "int8", "int64", "uint16", "uint64", "float16", "float32", "float64"]
)
_arrays = _dtypes.flatmap(
    lambda dtype: hnp.arrays(
        dtype, hnp.array_shapes(min_dims=0, max_dims=3, min_side=0, max_side=4)
    )
)
_numpy_scalars = _dtypes.flatmap(
    lambda dtype: hnp.arrays(dtype, ()).map(lambda a: a[()])
)
_paths = st.sampled_from(
    [pathlib.Path, pathlib.PurePosixPath, pathlib.PureWindowsPath]
).flatmap(lambda cls: st.text(min_size=1).filter(lambda s: "\x00" not in s).map(cls))
_leaves = (
    st.none()
    | st.booleans()
    | st.integers()
    | st.floats()
    | st.text()
    | _paths
    | _arrays
    | _numpy_scalars
)
_values = st.recursive(
    _leaves,
    lambda children: (
        st.lists(children, max_size=4)
        | st.lists(children, max_size=4).map(tuple)
        | st.dictionaries(st.text() | st.just("$aiflow"), children, max_size=4)
    ),
    max_leaves=12,
)


@given(_values)
def test_nested_values_round_trip(value):
    assert_round_trips(value)
