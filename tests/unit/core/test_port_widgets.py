"""A widget declared with ``Annotated`` belongs to the port, not to its type.

The port keeps the bare type (so type checks, ``is_union`` and the GUI's type
strings see what they always saw), carries the widget for the GUI to draw, and
refuses a value the widget would not offer.  The widget is never part of a
node's hash.
"""

from typing import Annotated, Optional

import pytest

from aiflow.core import Workflow, get_hash
from aiflow.core.groups import group_node
from aiflow.core.node import as_function_node
from aiflow.core.ports import is_union
from aiflow.core.widgets import Choice, Slider


@as_function_node("out")
def Scaled(x: Annotated[float, Slider(0, 1)] = 0.5) -> float:
    out = x * 2
    return out


@as_function_node("out")
def MaybeScaled(
    a: Optional[Annotated[int, Slider(0, 10)]] = None,  # noqa: UP045 (the spelling under test)
    b: Annotated[int, Slider(0, 10)] | None = None,
) -> int:
    out = (a or 0) + (b or 0)
    return out


def test_the_port_keeps_the_bare_type_and_carries_the_widget():
    port = Scaled().inputs.ports["x"]
    assert port.type is float
    assert port.widget == Slider(0, 1)


@pytest.mark.parametrize("label", ["a", "b"])
def test_a_widget_inside_an_optional_is_found_in_either_spelling(label):
    port = MaybeScaled().inputs.ports[label]
    assert is_union(port.type)
    assert int in port.type.__args__ and type(None) in port.type.__args__
    assert port.widget == Slider(0, 10)


def test_a_port_without_a_widget_has_none():
    assert Scaled().outputs.ports["out"].widget is None


def test_a_value_the_widget_does_not_offer_is_refused():
    node = Scaled()
    node.inputs.x.value = 1.0
    with pytest.raises(ValueError, match="outside"):
        node.inputs.x.value = 1.5
    assert node.inputs.x.value == 1.0


def test_a_default_the_widget_does_not_offer_is_refused_when_the_node_is_made():
    @as_function_node("out")
    def Bad(x: Annotated[float, Slider(0, 1)] = 5.0) -> float:
        out = x
        return out

    with pytest.raises(ValueError, match="outside"):
        Bad()


def _same_node(widget):
    @as_function_node("out")
    def Same(x: Annotated[float, widget] = 0.5) -> float:
        out = x
        return out

    return Same()


def test_the_widget_is_not_part_of_the_hash():
    assert get_hash(_same_node(Slider(0, 1))) == get_hash(_same_node(Slider(0, 9)))


@as_function_node("out")
def Inner(mode: Annotated[str, Choice(["a", "b"])] = "a") -> str:
    out = mode
    return out


@group_node("out")
def Outer(mode: str = "a"):
    wf = Workflow("inner")
    wf.inner = Inner(mode=mode)
    return wf.inner


def test_a_port_a_group_exposes_keeps_the_widget_of_the_inner_port():
    assert Outer().inputs.ports["mode"].widget == Choice(["a", "b"])


@as_function_node("out")
def Ranged(
    value: Annotated[int, Slider("lo", "hi")] = 5, lo: int = 0, hi: int = 10
) -> int:
    out = value
    return out


def test_a_widget_that_names_other_ports_takes_its_limits_from_their_values():
    node = Ranged()
    port = node.inputs.ports["value"]
    assert port.resolved_widget() == Slider(0, 10)
    node.inputs.hi.value = 20
    assert port.resolved_widget() == Slider(0, 20)
    port.value = 15
    assert port.value == 15


def test_a_value_outside_the_limits_the_other_ports_hold_is_refused_when_the_node_runs():
    node = Ranged()
    node.inputs.value.value = 11  # while being set up, the limits may not be final
    with pytest.raises(ValueError, match="input 'value' of .*outside"):
        node.run()


def test_what_is_accepted_does_not_depend_on_the_order_the_ports_are_set_in():
    assert Ranged(value=15, hi=20).run() == 15
    assert Ranged(hi=20, value=15).run() == 15


def test_limits_that_do_not_make_a_range_leave_the_port_unchecked_and_undrawn():
    node = Ranged()
    node.inputs.lo.value = 10  # lo == hi: no range
    assert node.inputs.ports["value"].resolved_widget() is None
    node.inputs.value.value = 99  # nothing to check against
