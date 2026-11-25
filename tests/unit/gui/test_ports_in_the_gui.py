"""How ports reach the canvas: their type strings, the editor they get, and
which ports of a ``PortList`` the GUI shows.

The core behaviour behind each of these (item types, union types, the
declaration and its children) is tested in ``tests/unit/core``; this file
tests only what the GUI makes of it.
"""

from __future__ import annotations

from typing import Literal, Optional, Union

import pytest

from aiflow.core import PortList, Workflow
from aiflow.core.node import as_function_node
from aiflow.gui.gui_utilities import (
    _is_primitive_type,
    _nodes_to_gui,
    gui_data,
    type_to_str,
    validate_gui_consistency,
)
from fixtures.nodes import CombineGroup, JoinValues, SumInts

# ═══════════════════════════════════════════════════════════════════════
#  Union types
# ═══════════════════════════════════════════════════════════════════════

OPTIONAL_INT = [
    pytest.param(Optional[int], id="typing"),  # noqa: UP045 - tests the typing spelling
    pytest.param(int | None, id="pep604"),
]
INT_OR_STR = [
    pytest.param(Union[int, str], id="typing"),  # noqa: UP007 - tests the typing spelling
    pytest.param(int | str, id="pep604"),
]


@pytest.mark.parametrize("tp", OPTIONAL_INT)
def test_type_to_str_optional(tp):
    assert type_to_str(tp) == "Optional[int]"
    assert _is_primitive_type(type_to_str(tp))


@pytest.mark.parametrize("tp", INT_OR_STR)
def test_type_to_str_union(tp):
    assert type_to_str(tp) == "int | str"
    assert _is_primitive_type(type_to_str(tp))


# ═══════════════════════════════════════════════════════════════════════
#  PortList item types
# ═══════════════════════════════════════════════════════════════════════


class TestItemTypeInTheGui:
    """The reason item types exist: they decide which editor a port gets."""

    def _types(self, node):
        return gui_data(node).target_types

    def test_an_untyped_port_list_gets_no_editor(self):
        assert self._types(JoinValues()) == ["NonPrimitive", "NonPrimitive"]

    def test_a_typed_port_list_reports_its_item_type(self):
        assert self._types(SumInts()) == ["int", "int"]

    def test_a_port_added_later_is_typed_too(self):
        node = SumInts()
        node.inputs.add_port_list_port("values")

        assert self._types(node) == ["int", "int", "int"]

    def test_a_literal_item_type_stays_dropdown_eligible(self):
        @as_function_node("result")
        def Choices(picks: PortList = PortList[Literal["a", "b"]](["p"])) -> list:
            result = list(picks.values())
            return result

        assert self._types(Choices()) == ["Literal['a', 'b']"]


# ═══════════════════════════════════════════════════════════════════════
#  PortList on a group node
# ═══════════════════════════════════════════════════════════════════════


@pytest.fixture
def wf():
    """A workflow holding one ``CombineGroup`` with both children valued."""
    w = Workflow("wf")
    w.g = CombineGroup(inputs_list=["a", "b"], a=1, b=2)
    return w


class TestGroupPortListGui:
    def test_gui_data_hides_the_declaration(self, wf):
        wf._graph.add_port_list_port("g", "inputs_list")
        data = gui_data(wf.g)
        assert data.target_labels == ["a", "b", "inputs_list_1"]
        assert data.portlist_names == ["inputs_list"]
        assert data.target_portlist == ["inputs_list"] * 3

    def test_expanding_proxies_the_children_but_not_the_declaration(self, wf):
        g = wf._graph
        g.add_port_list_port("g", "inputs_list")
        g.expand("g")
        ids = [n["id"] for n in _nodes_to_gui(g)]
        assert "g::input::inputs_list" not in ids
        for child in ("a", "b", "inputs_list_1"):
            assert f"g::input::{child}" in ids

    def test_a_mutated_group_stays_gui_consistent(self, wf):
        g = wf._graph
        g.add_port_list_port("g", "inputs_list")
        g.rename_port("g", "a", "alpha")
        g.remove_port_list_port("g", "inputs_list_1")
        assert validate_gui_consistency(g) == []
