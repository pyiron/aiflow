"""
``X | None`` port types behave like ``Optional[X]``.

On Python 3.11–3.13 ``get_origin(int | None)`` is ``types.UnionType``, not
``typing.Union``; on 3.14 the two are the same object.  ``Literal[...] | None``
is a ``typing.Union`` on every version: only ``|`` between classes builds a
``types.UnionType``.  Old code (node libraries, saved workflows) keeps the
``typing`` spelling, so every test runs with both.
"""

from typing import Literal, Optional, Union

import pytest

from aiflow.core.node import Node, _restore_port_from_dict, _serialise_port
from aiflow.core.ports import _type_check, is_union
from fixtures.extras import needs_gui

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


@needs_gui
@pytest.mark.parametrize("tp", OPTIONAL_INT)
def test_type_to_str_optional(tp):
    from aiflow.gui.gui_utilities import _is_primitive_type, type_to_str

    assert type_to_str(tp) == "Optional[int]"
    assert _is_primitive_type(type_to_str(tp))


@needs_gui
@pytest.mark.parametrize("tp", INT_OR_STR)
def test_type_to_str_union(tp):
    from aiflow.gui.gui_utilities import _is_primitive_type, type_to_str

    assert type_to_str(tp) == "int | str"
    assert _is_primitive_type(type_to_str(tp))


@needs_gui
@pytest.mark.parametrize("tp", OPTIONAL_INT)
def test_port_type_survives_serialisation(tp):
    from aiflow.gui.gui_utilities import type_to_str

    source = Node("source")
    source.inputs.add("x", port_type=tp)
    restored = Node("restored")
    _restore_port_from_dict(
        restored.inputs, "x", _serialise_port(source.inputs.ports["x"])
    )
    port_type = restored.inputs.ports["x"].type
    assert type_to_str(port_type) == "Optional[int]"
    assert _type_check(None, port_type)
    assert not _type_check("x", port_type)
