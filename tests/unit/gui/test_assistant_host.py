"""``PyironFlowWidget`` as an assistant host."""

import pytest

from contracts.assistant_host import *  # noqa: F403  (the suite, run on this host)
from fixtures.extras import needs_gui

pytestmark = needs_gui


@pytest.fixture
def make_host():
    def make(directory):
        from aiflow.gui.flow_widget import PyironFlowWidget
        from aiflow.gui.reactflow import ReactFlowWidget

        return PyironFlowWidget(
            workflow_path=str(directory), nodes_path=None, flow_widget=ReactFlowWidget()
        )

    return make


@pytest.fixture
def start_run():
    """Run a node as the Run button does."""
    return lambda host, label: host._dispatch_node_command("run", label)
