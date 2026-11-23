"""
tests/conftest.py
─────────────────
Pytest configuration and shared fixtures.

Adds the tests/ directory to sys.path so that test modules can import
from tests.fixtures without needing an installed package.
"""

import pathlib
import sys

# Make `tests/` importable as a package root so that
# `from tests.fixtures.nodes import Add` works in all test files.
TEST_ROOT = pathlib.Path(__file__).parent
if str(TEST_ROOT) not in sys.path:
    sys.path.insert(0, str(TEST_ROOT.parent))

# Also make the tests/ directory itself importable for direct imports
# like `from fixtures.nodes import Add` (shorter form).
if str(TEST_ROOT) not in sys.path:
    sys.path.insert(0, str(TEST_ROOT))


import os
import shutil

import pytest


@pytest.fixture
def toy_library(tmp_path, monkeypatch):
    """A private copy of ``fixtures/toy_nodes``, importable as ``toy_nodes``.

    Copied so that a test writing a node into the library cannot touch the
    fixture itself, and put on ``PYTHONPATH`` as well as ``sys.path`` because
    the validation ladder imports workflows in a child process.
    """
    parent = tmp_path / "node_libraries"
    root = parent / "toy_nodes"
    shutil.copytree(TEST_ROOT / "fixtures" / "toy_nodes", root)
    monkeypatch.syspath_prepend(str(parent))
    monkeypatch.setenv(
        "PYTHONPATH",
        os.pathsep.join(filter(None, [str(parent), os.environ.get("PYTHONPATH", "")])),
    )
    for name in [
        m for m in sys.modules if m == "toy_nodes" or m.startswith("toy_nodes.")
    ]:
        del sys.modules[name]
    yield root
    for name in [
        m for m in sys.modules if m == "toy_nodes" or m.startswith("toy_nodes.")
    ]:
        del sys.modules[name]


@pytest.fixture(autouse=True)
def _close_widgets():
    """Close every ipywidget a test created.

    ipywidgets keeps each widget in a global registry until it is closed, and
    every ``ReactFlowWidget`` holds the 6 MB frontend bundle — left open, the
    GUI tests grow the process by ~12 MB each, to several GB in total.

    Looked up in :data:`sys.modules` rather than imported, so a test that never
    loaded ipywidgets is not made to load it.
    """
    yield
    ipywidgets = sys.modules.get("ipywidgets")
    if ipywidgets is not None:
        ipywidgets.Widget.close_all()


@pytest.fixture(autouse=True)
def _no_gui_update_delay(monkeypatch):
    """Skip the 0.2 s pause ``update_gui`` takes before every canvas push.

    The pause is for the live frontend; in a test it only adds up, and it
    sits behind almost every widget command.
    """
    try:
        from aiflow.gui.flow_widget import PyironFlowWidget
    except ImportError:
        return
    update_gui = PyironFlowWidget.update_gui

    def without_delay(self, *args, sleep_time=0.2, **kwargs):
        return update_gui(self, *args, sleep_time=0, **kwargs)

    monkeypatch.setattr(PyironFlowWidget, "update_gui", without_delay)


class _EntryPoint:
    def __init__(self, obj):
        self._obj = obj

    def load(self):
        if isinstance(self._obj, Exception):
            raise self._obj
        return self._obj


@pytest.fixture
def register_node_libraries(monkeypatch):
    """Pretend exactly the given objects are registered as node-library plugins.

    ``register_node_libraries(*objects, legacy=())`` registers *objects* under
    the ``aiflow.node_libraries`` entry point and *legacy* under the group's
    pre-aiflow name.  An object is what the entry point loads: a
    ``NodeLibrary``, a callable returning one, or an exception to raise.
    """
    import importlib.metadata

    from aiflow.ai.node_library import ENTRY_POINT_GROUP, LEGACY_ENTRY_POINT_GROUP

    def register(*objects, legacy=()):
        groups = {ENTRY_POINT_GROUP: objects, LEGACY_ENTRY_POINT_GROUP: legacy}

        def entry_points(group=None):
            return [_EntryPoint(o) for o in groups.get(group, ())]

        monkeypatch.setattr(importlib.metadata, "entry_points", entry_points)

    return register
