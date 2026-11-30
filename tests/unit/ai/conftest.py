"""Fixtures for the assistant's tests.

``_no_gui_update_delay`` is a copy of the one in ``tests/unit/gui/conftest.py``,
for the tests that still drive the assistant through a ``PyironFlowWidget``.
It goes, with those tests' GUI imports, when the assistant runs on its own host
(#192); until then ``tests/unit/test_layout.py`` allowlists it.
"""

import pytest


@pytest.fixture(autouse=True)
def _no_gui_update_delay(monkeypatch):
    """Skip the 0.2 s pause ``update_gui`` takes before every canvas push."""
    try:
        from aiflow.gui.flow_widget import PyironFlowWidget
    except ImportError:
        return
    update_gui = PyironFlowWidget.update_gui

    def without_delay(self, *args, sleep_time=0.2, **kwargs):
        return update_gui(self, *args, sleep_time=0, **kwargs)

    monkeypatch.setattr(PyironFlowWidget, "update_gui", without_delay)
