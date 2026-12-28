"""What the canvas is told about a port's widget: one entry per visible input
port, the widget as JSON with the limits it names already read from the node's
other ports, or ``None`` for an ordinary port."""

from __future__ import annotations

from aiflow.core.stdlib import ComboBox, FloatSlider, IntSlider
from aiflow.gui.gui_utilities import gui_data


def test_target_widgets_is_parallel_to_target_labels():
    data = gui_data(IntSlider(value=3, minimum=1, maximum=9, step=2), "s")
    assert len(data.target_widgets) == len(data.target_labels)
    by_label = dict(zip(data.target_labels, data.target_widgets))
    assert by_label["value"] == {
        "kind": "slider",
        "min": 1,
        "max": 9,
        "step": 2,
        "log": False,
    }
    assert by_label["minimum"] is None


def test_a_slider_follows_the_values_of_the_ports_it_names():
    node = FloatSlider()
    node.inputs.maximum.value = 5.0
    data = gui_data(node, "s")
    widget = dict(zip(data.target_labels, data.target_widgets))["value"]
    assert widget["max"] == 5.0


def test_options_typed_as_text_reach_the_canvas_as_a_list():
    data = gui_data(ComboBox(options="x, y"), "c")
    widget = dict(zip(data.target_labels, data.target_widgets))["value"]
    assert widget == {"kind": "choice", "options": ["x", "y"]}


def test_a_port_whose_widget_has_no_range_is_drawn_without_one():
    node = IntSlider(minimum=4)
    node.inputs.maximum.value = 4
    data = gui_data(node, "s")
    assert dict(zip(data.target_labels, data.target_widgets))["value"] is None
