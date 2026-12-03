"""
``X | None`` port types behave like ``Optional[X]``.

On Python 3.11–3.13 ``get_origin(int | None)`` is ``types.UnionType``, not
``typing.Union``; on 3.14 the two are the same object.  ``Literal[...] | None``
is a ``typing.Union`` on every version: only ``|`` between classes builds a
``types.UnionType``.  Old code (node libraries, saved workflows) keeps the
``typing`` spelling, so every test runs with both.
"""

import json
from typing import Literal, Optional, Union, get_args

import pytest

from aiflow.core.node import GroupNode
from aiflow.core.ports import _type_check, is_union

OPTIONAL_INT = [
    pytest.param(Optional[int], id="typing"),  # noqa: UP045 - tests the typing spelling
    pytest.param(int | None, id="pep604"),
]
INT_OR_STR = [
    pytest.param(Union[int, str], id="typing"),  # noqa: UP007 - tests the typing spelling
    pytest.param(int | str, id="pep604"),
]


@pytest.mark.parametrize("tp", OPTIONAL_INT + INT_OR_STR)
def test_is_union(tp):
    assert is_union(tp)


@pytest.mark.parametrize("tp", [int, Literal["a"], list[int], None])
def test_is_union_rejects_non_unions(tp):
    assert not is_union(tp)


@pytest.mark.parametrize("tp", OPTIONAL_INT)
def test_type_check_optional(tp):
    assert _type_check(None, tp)
    assert _type_check(1, tp)
    assert not _type_check("x", tp)


@pytest.mark.parametrize("tp", INT_OR_STR)
def test_type_check_union(tp):
    assert _type_check(1, tp)
    assert _type_check("x", tp)
    assert not _type_check(1.5, tp)


@pytest.mark.parametrize("tp", OPTIONAL_INT)
def test_port_type_survives_serialisation(tp):
    source = GroupNode("source")
    source.inputs.add("x", port_type=tp)
    restored = GroupNode.from_dict(json.loads(json.dumps(source.to_dict())))
    port_type = restored.inputs.ports["x"].type
    assert is_union(port_type)
    assert set(get_args(port_type)) == {int, type(None)}
    assert _type_check(None, port_type)
    assert not _type_check("x", port_type)
