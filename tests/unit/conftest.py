"""
tests/unit/conftest.py
──────────────────────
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


import importlib
import os
import shutil

import pytest

#: Variables through which a test could pick up the developer's credentials,
#: endpoints or tool configuration instead of what the test set up.
_USER_SETTINGS_ENV_VARS = (
    "OPENAI_API_KEY",
    "OPENAI_API_BASE",
    "ANTHROPIC_API_KEY",
    "PGPASSWORD",
    "SIM_ATLAS_API_URL",
    "CLAUDE_CONFIG_DIR",
)


@pytest.fixture(autouse=True)
def _isolated_settings(tmp_path_factory, monkeypatch):
    """Keep every test away from the developer's settings, secrets and data.

    ``HOME`` points at an empty directory, so the config file and anything else
    found through ``~`` are the test's own; the keyring is one that stores
    nothing; credential variables are unset; and the storage paths point into
    the same ``HOME``.  Defined first so that it runs before the other autouse
    fixtures, one of which imports ``aiflow.gui``.
    """
    home = tmp_path_factory.mktemp("home")
    monkeypatch.setenv("HOME", str(home))
    for name in _USER_SETTINGS_ENV_VARS:
        monkeypatch.delenv(name, raising=False)

    monkeypatch.setenv("PYTHON_KEYRING_BACKEND", "keyring.backends.fail.Keyring")
    try:
        import keyring.backends.fail
        import keyring.core
    except ImportError:
        pass
    else:
        # The module attribute set_keyring() assigns; patching it restores
        # exactly the previous state, including "not initialised yet".
        monkeypatch.setattr(
            keyring.core, "_keyring_backend", keyring.backends.fail.Keyring()
        )

    # Storage paths and the copies made of them at import time.  These lines
    # go away when `aiflow.core.config` does (#147, #142).
    config = importlib.import_module("aiflow.core.config")
    root = home / "pyiron_core_data"
    locations = {
        "PYIRON_CORE_ROOT": root,
        "WORKFLOW_STORAGE": root / "workflows",
        "DATA_STORAGE": root / ".storage",
        "AI_STORAGE": root / "ai_storage",
    }
    for name, path in locations.items():
        path.mkdir(parents=True, exist_ok=True)
        monkeypatch.setattr(config.paths, name, path)

    node = sys.modules.get("aiflow.database.instance_database.node")
    if node is not None:
        for function in (node.store_node_outputs, node.restore_node_outputs):
            defaults = tuple(
                locations["DATA_STORAGE"] if value is node.DATA_STORAGE else value
                for value in function.__defaults__
            )
            monkeypatch.setattr(function, "__defaults__", defaults)
        monkeypatch.setattr(node, "PYIRON_CORE_ROOT", root)
        monkeypatch.setattr(node, "DATA_STORAGE", locations["DATA_STORAGE"])

    llm_settings = sys.modules.get("aiflow.ai.llm_settings")
    if llm_settings is not None:
        monkeypatch.setattr(
            llm_settings, "_CONFIG_PATH", home / ".pyiron_aiflow_config.json"
        )

    from aiflow.core import secrets

    secrets.clear_session()
    yield home
    secrets.clear_session()


@pytest.fixture
def configured_storage_root(tmp_path):
    """Storage paths configured with their root in a temporary directory.

    Writes the ``core`` section the way a user configures it, with ``root``
    only, and returns the resulting :func:`aiflow.core.settings.storage_paths`.
    """
    from aiflow.core import settings

    settings.save_section("core", {"root": str(tmp_path / "storage_root")})
    return settings.storage_paths()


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
