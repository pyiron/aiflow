"""What the output panel shows after running workflow code in graph mode.

``run()`` returns ``{label: {port: value}}``.  The panel shows a widget that a
node at the end of the graph produced, as a viewer workflow expects, and
otherwise the result itself.

The widget is built with ``__new__`` and the panel's outputs mocked (the run itself
is on a worker thread, which the helper waits for), as in
``test_settings_allow_remote_source.py``.
"""

import json
from unittest.mock import MagicMock

import pytest

from aiflow.gui.flow_widget import PyironFlowWidget

pytest.importorskip("ipywidgets")

_NODES = """
from aiflow.core import Workflow, as_function_node


@as_function_node("value")
def Number(x: float = 1.0) -> float:
    return x


@as_function_node("view")
def View(value: float = 0.0):
    import ipywidgets

    view = ipywidgets.Label(value=f"value={value}")
    return view
"""


def _run(code):
    w = PyironFlowWidget.__new__(PyironFlowWidget)
    w._force_reload = MagicMock(return_value=False)
    for name in (
        "_add_log_entry",
        "_clear_output",
        "_hide_ipy_output",
        "_set_mime_output",
        "_show_widget_in_ipy_output",
        "_push_run_state",
        "_push_app_state",
    ):
        setattr(w, name, MagicMock())
    w._cmd_run_workflow_code(json.dumps({"code": code, "mode": "graph"}))
    w._run_thread.join(30)  # the graph runs on a worker thread
    return w


@pytest.mark.parametrize("upstream_view", [False, True])
def test_the_panel_shows_the_widget_a_sink_produced(upstream_view):
    code = _NODES + "wf = Workflow('viewer')\nwf.number = Number(x=2.0)\n"
    if upstream_view:
        # A widget that feeds another node is not the one to show.
        code += "wf.first = View(value=wf.number)\nwf.other = Number(x=wf.first)\n"
    code += "wf.view = View(value=wf.number)\n"

    w = _run(code)

    (shown,), _ = w._show_widget_in_ipy_output.call_args
    assert shown.value == "value=2.0"


def test_without_a_widget_the_panel_shows_the_result():
    w = _run(_NODES + "wf = Workflow('plain')\nwf.number = Number(x=2.0)\n")

    w._show_widget_in_ipy_output.assert_not_called()
    shown = json.dumps([call.args for call in w._set_mime_output.call_args_list])
    assert "number" in shown and "2.0" in shown
