"""Shared fixtures for the GUI tests: widgets over node libraries or a chain.

The sidebar learns which node libraries exist from ``aiflow.discovery``: the
installed plugins and the ``discovery`` settings.  Every GUI test starts with
no plugin registered, so what a widget lists is what the test set up, never
what happens to be installed.  The throwaway node package (``node_package``)
comes from ``tests/unit/conftest.py``.
"""

import pytest

from aiflow.core import Workflow
from aiflow.discovery import DiscoveryConfig, catalog_client
from fixtures.nodes import Add, Mul


@pytest.fixture(autouse=True)
def _no_installed_node_libraries(register_node_libraries):
    register_node_libraries()


def _configure(widget, **config) -> None:
    DiscoveryConfig(**config).save()
    widget._refresh_tree_data()
    widget._index_state["done"].wait(timeout=120)


@pytest.fixture
def configure_discovery():
    """``configure_discovery(widget, **config)`` saves *config* as the
    ``discovery`` settings and lets *widget* index the libraries it names, as
    the sidebar does on its first refresh."""
    return _configure


@pytest.fixture
def widget(tmp_path, node_package, monkeypatch):
    """A widget whose custom package is *node_package*, already indexed."""
    from aiflow.gui.flow_widget import PyironFlowWidget
    from aiflow.gui.reactflow import ReactFlowWidget

    monkeypatch.delenv(catalog_client.ENV_VAR, raising=False)
    wf_root = tmp_path / "wf"
    wf_root.mkdir()

    wf = Workflow("chain")
    wf.a = Add(x=1, y=2)

    w = PyironFlowWidget(
        workflow_path=str(wf_root),
        nodes_path="pyiron_nodes",
        wf=wf,
        flow_widget=ReactFlowWidget(),
    )
    _configure(w, custom_nodes=node_package.name)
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


#: A node module for the installed libraries of ``library_widget``.
_LIBRARY_NODE = """
from aiflow.core import as_function_node


@as_function_node
def {name}(x: float = 1.0):
    scaled = 2.0 * x
    return scaled
"""


@pytest.fixture
def library_widget(tmp_path, monkeypatch, node_package, register_node_libraries):
    """A widget over two installed libraries and the custom package.

    The libraries are packages in ``tmp_path/site`` (on ``sys.path``),
    registered as plugins; *node_package* is the custom package.  The widget's
    ``nodes_path`` is the site folder, so a check against ``nodes_path``
    would take the installed libraries for writable.  Returns the widget and
    the libraries' names.
    """
    import importlib
    import sys
    import uuid

    from aiflow.gui.flow_widget import PyironFlowWidget
    from aiflow.gui.reactflow import ReactFlowWidget

    site = tmp_path / "site"
    names = []
    for files in (
        {"ops.py": "Double", "sub/__init__.py": None, "sub/more.py": "Triple"},
        {"nodes.py": "Quadruple"},
    ):
        name = f"installed_{uuid.uuid4().hex[:8]}"
        names.append(name)
        root = site / name
        root.mkdir(parents=True)
        (root / "__init__.py").write_text("")
        for rel, node in files.items():
            (root / rel).parent.mkdir(parents=True, exist_ok=True)
            (root / rel).write_text(
                "" if node is None else _LIBRARY_NODE.format(name=node)
            )
    monkeypatch.syspath_prepend(str(site))
    importlib.invalidate_caches()
    register_node_libraries(*names)

    wf_root = tmp_path / "wf"
    wf_root.mkdir()
    w = PyironFlowWidget(
        workflow_path=str(wf_root),
        nodes_path=str(site),
        wf=Workflow("empty"),
        flow_widget=ReactFlowWidget(),
    )
    _configure(w, custom_nodes=node_package.name)
    yield w, names
    for module in [m for m in sys.modules if m.split(".")[0] in names]:
        del sys.modules[module]
