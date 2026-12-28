"""What a widget accepts, as a value and as text.

Every host that asks checks the answer with the widget the node asked with, so
this is the one place the rule lives.
"""

import pytest

from aiflow.core.widgets import Checkbox, Choice, Slider, Text

ACCEPTED = [
    (Slider(0, 10), 5, 5),
    (Slider(0, 1.0), 0.25, 0.25),
    (Slider(0, 10), 0, 0),
    (Slider(0, 10), 10, 10),
    (Choice(["a", "b"]), "b", "b"),
    (Choice([1, 2, 3]), 2, 2),
    (Text(), "", ""),
    (Checkbox(), False, False),
]

REJECTED = [
    (Slider(0, 10), 11),
    (Slider(0, 10), -0.1),
    (Slider(0, 10), True),
    (Slider(0, 10), "5"),
    (Slider(0, 10), float("nan")),
    (Choice(["a", "b"]), "c"),
    (Text(), 3),
    (Checkbox(), 1),
    (Checkbox(), "yes"),
]


@pytest.mark.parametrize(("widget", "value", "expected"), ACCEPTED)
def test_a_widget_accepts_the_values_it_offers(widget, value, expected):
    assert widget.validate(value) == expected


@pytest.mark.parametrize(("widget", "value"), REJECTED)
def test_a_widget_rejects_what_it_does_not_offer(widget, value):
    with pytest.raises(ValueError):
        widget.validate(value)


@pytest.mark.parametrize(
    ("widget", "text", "expected"),
    [
        (Slider(0, 10), "7", 7),
        (Slider(0, 10, step=0.5), "7", 7.0),
        (Slider(0.0, 1.0), "1", 1.0),
        (Choice([1, 2, 3]), "2", 2),
        (Checkbox(), "Y", True),
        (Checkbox(), " no ", False),
        (Text(), "hello", "hello"),
    ],
)
def test_a_widget_reads_its_value_from_text(widget, text, expected):
    value = widget.parse(text)
    assert value == expected and type(value) is type(expected)


@pytest.mark.parametrize(
    ("widget", "text"),
    [
        (Slider(0, 10), "eleven"),
        (Slider(0, 10), "11"),
        (Choice([1, 2]), "3"),
        (Checkbox(), "maybe"),
    ],
)
def test_a_widget_refuses_text_that_is_not_a_value(widget, text):
    with pytest.raises(ValueError):
        widget.parse(text)


def test_a_widget_describes_itself_to_the_gui_as_json():
    assert Slider(0, 1, step=0.1).to_dict() == {
        "kind": "slider",
        "min": 0,
        "max": 1,
        "step": 0.1,
        "log": False,
    }
    assert Choice(["a", "b"]).to_dict() == {"kind": "choice", "options": ["a", "b"]}


@pytest.mark.parametrize(
    "bad", [lambda: Slider(1, 1), lambda: Slider(0, 1, log=True), lambda: Choice([])]
)
def test_a_widget_cannot_be_declared_with_an_empty_range(bad):
    with pytest.raises(ValueError):
        bad()


def test_a_widget_can_name_the_ports_its_limits_come_from():
    values = {"lo": 1, "hi": 9, "step": 2, "choices": ["x", "y"]}
    assert Slider("lo", "hi", "step").resolve(values.__getitem__) == Slider(1, 9, 2)
    assert Choice("choices").resolve(values.__getitem__) == Choice(["x", "y"])
    # What names nothing resolves to itself.
    assert Slider(0, 1).resolve(values.__getitem__) == Slider(0, 1)


def test_resolving_checks_the_limits_it_found():
    with pytest.raises(ValueError, match="min < max"):
        Slider("lo", "hi").resolve({"lo": 5, "hi": 5}.__getitem__)


@pytest.mark.parametrize("given", ["a, b ,c", ["a", "b", "c"], ("a", "b", "c")])
def test_options_come_from_text_split_at_commas_or_from_a_list(given):
    assert Choice("choices").resolve({"choices": given}.__getitem__) == Choice(
        ["a", "b", "c"]
    )


def test_a_widget_lists_the_ports_it_depends_on():
    assert Slider("lo", 5, "step").references() == {"lo", "step"}
    assert Choice("choices").references() == {"choices"}
    assert Choice(["a"]).references() == set()
    assert Text().references() == set()
