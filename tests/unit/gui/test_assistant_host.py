"""``PyironFlowWidget`` as an assistant host: today it is not one (#192)."""

import pytest

from contracts.assistant_host import *  # noqa: F403  (the suite, run on this host)
from fixtures.extras import needs_gui

pytestmark = [
    needs_gui,
    pytest.mark.xfail(strict=True, reason="#192"),
]


@pytest.fixture
def make_host():
    def make(directory):
        from aiflow.gui.flow_widget import PyironFlowWidget
        from aiflow.gui.reactflow import ReactFlowWidget

        return PyironFlowWidget(
            workflow_path=str(directory), nodes_path=None, flow_widget=ReactFlowWidget()
        )

    return make
