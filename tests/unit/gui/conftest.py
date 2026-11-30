"""Shared fixtures for the sidebar's node index and its two query modes.

A throwaway, importable node package is built on disk per test so the index
has real modules to import and parse — the sim-atlas ``aiflow`` parser works
off live objects, not source text, so there is no faking it.
"""

import sys
import uuid

import pytest

from aiflow.core import Workflow
from aiflow.gui import node_catalog_client
from aiflow.gui.sim_atlas_index import NodeIndex
from fixtures.nodes import Add, Mul

OPS = """
from aiflow.core import as_function_node, as_inp_dataclass_node


@as_function_node
def Multiply(x: float = 1.0, y: float = 2.0):
    product = x * y
    return product


@as_function_node
def Negate(x: float = 1.0):
    negated = -x
    return negated


@as_inp_dataclass_node
class Settings:
    cutoff: float = 1.0


def not_a_node(x):
    return x
"""

#: A CamelCase node beside a snake_case one of the same words.  sim-atlas
#: tokenises on ``[a-z0-9]+`` after lowercasing, so the CamelCase name is a
#: single token — which is exactly where ``filter`` and ``search`` part ways.
STRUCTURE = """
from aiflow.core import as_function_node


@as_function_node
def BuildMgGrainBoundary(size: int = 1):
    structure = size
    return structure


@as_function_node
def build_mg_grain_boundary(size: int = 2):
    structure = size
    return structure
"""

REEXPORT = """
from {pkg}.ops import Multiply
"""

BROKEN = """
import a_module_that_does_not_exist
"""


@pytest.fixture
def ops_source():
    """The body of ``ops.py``, for tests that append to it and re-save."""
    return OPS


@pytest.fixture
def package(tmp_path, monkeypatch):
    """A throwaway node package ``<pkg>`` below ``tmp_path``, importable."""
    name = f"atlas_nodes_{uuid.uuid4().hex[:8]}"
    root = tmp_path / name
    root.mkdir()
    (root / "__init__.py").write_text("")
    (root / "ops.py").write_text(OPS)
    (root / "structure.py").write_text(STRUCTURE)
    (root / "reexport.py").write_text(REEXPORT.format(pkg=name))
    (root / "broken.py").write_text(BROKEN)
    (root / "_private.py").write_text(OPS)
    monkeypatch.syspath_prepend(str(tmp_path))
    yield root
    for mod in [m for m in sys.modules if m == name or m.startswith(name + ".")]:
        del sys.modules[mod]


@pytest.fixture
def index(package):
    idx = NodeIndex(package)
    idx.build()
    return idx


@pytest.fixture
def widget(tmp_path, package, monkeypatch):
    """A widget over *package*, with its index already built."""
    from aiflow.gui.flow_widget import PyironFlowWidget
    from aiflow.gui.reactflow import ReactFlowWidget

    monkeypatch.delenv(node_catalog_client.ENV_VAR, raising=False)
    wf_root = tmp_path / "wf"
    wf_root.mkdir()

    wf = Workflow("chain")
    wf.a = Add(x=1, y=2)

    w = PyironFlowWidget(
        workflow_path=str(wf_root),
        nodes_path=str(package),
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
