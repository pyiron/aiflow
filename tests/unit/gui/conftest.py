"""Shared fixtures for the GUI tests: widgets over a node package or a chain.

The throwaway node package (``node_package``) comes from ``tests/unit/conftest.py``.
"""

import pytest

from aiflow.core import Workflow
from aiflow.discovery import catalog_client
from fixtures.nodes import Add, Mul


@pytest.fixture
def widget(tmp_path, node_package, monkeypatch):
    """A widget over *node_package*, with its index already built."""
    from aiflow.gui.flow_widget import PyironFlowWidget
    from aiflow.gui.reactflow import ReactFlowWidget

    monkeypatch.delenv(catalog_client.ENV_VAR, raising=False)
    wf_root = tmp_path / "wf"
    wf_root.mkdir()

    wf = Workflow("chain")
    wf.a = Add(x=1, y=2)

    w = PyironFlowWidget(
        workflow_path=str(wf_root),
        nodes_path=str(node_package),
        wf=wf,
        flow_widget=ReactFlowWidget(),
    )
    w._refresh_tree_data()
    w._node_index()._build_thread.join()
    return w


@pytest.fixture
def chain_widget(tmp_path):
    """A widget over ``a -> b -> c``, a straight three-node chain."""
    from aiflow.gui.flow_widget import PyironFlowWidget
    from aiflow.gui.reactflow import ReactFlowWidget

    wf = Workflow("chain")
    wf.a = Add(x=1, y=2)
    wf.b = Mul(x=wf.a, y=10)
    wf.c = Add(x=wf.b, y=1)

    return PyironFlowWidget(
        workflow_path=str(tmp_path),
        nodes_path="pyiron_nodes",
        wf=wf,
        flow_widget=ReactFlowWidget(),
    )


@pytest.fixture(autouse=True)
def _no_gui_update_delay(monkeypatch):
    """Skip the 0.2 s pause ``update_gui`` takes before every canvas push.

    The pause is for the live frontend; in a test it only adds up, and it
    sits behind almost every widget command.
    """
    from aiflow.gui.flow_widget import PyironFlowWidget

    update_gui = PyironFlowWidget.update_gui

    def without_delay(self, *args, sleep_time=0.2, **kwargs):
        return update_gui(self, *args, sleep_time=0, **kwargs)

    monkeypatch.setattr(PyironFlowWidget, "update_gui", without_delay)
