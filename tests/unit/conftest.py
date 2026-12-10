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


import os
import shutil
import uuid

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
    found through ``~`` are the test's own, and so are the storage paths, which
    default to a directory under it; the keyring is one that stores nothing; and
    credential variables are unset.  Defined first so that it runs before the
    other autouse fixtures, including those of the package directories, such as
    the one in ``gui/conftest.py`` that imports ``aiflow.gui``.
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


class _EntryPoint:
    """An entry point of the pre-``aiflow.discovery`` form, loading *obj*.

    Named like a real one, so that discovery, which reads entry points
    without loading them, finds a package it cannot locate and skips it.
    """

    name = "object_plugin"
    value = "object_plugin:library"
    module = "object_plugin"

    def __init__(self, obj):
        self._obj = obj

    def load(self):
        if isinstance(self._obj, Exception):
            raise self._obj
        return self._obj


@pytest.fixture(autouse=True)
def _no_installed_node_libraries(monkeypatch):
    """Show every test only the node libraries it registers or configures.

    A node library installed in the developer's environment would make what
    the assistant and the sidebar list depend on the machine, and listing its
    nodes imports all of it.  ``register_node_libraries`` replaces this.
    """
    import importlib.metadata

    installed = importlib.metadata.entry_points

    # Literal names: core's tests must not import aiflow.discovery.
    def entry_points(**params):
        if params.get("group") in ("aiflow.node_libraries", "pyiron_ai.node_libraries"):
            return importlib.metadata.EntryPoints(())
        return installed(**params)

    monkeypatch.setattr(importlib.metadata, "entry_points", entry_points)


@pytest.fixture
def register_node_libraries(monkeypatch):
    """Pretend exactly the given plugins are registered as node libraries.

    Entry points of every other group are left as installed.

    ``register_node_libraries(*plugins, legacy=())`` registers *plugins* under
    the ``aiflow.node_libraries`` entry point and *legacy* under the group's
    pre-aiflow name.  A string is a real entry point's value (``"my_nodes"``,
    ``"my_nodes.plugin:library"``), which is imported only when loaded; any
    other object is what the entry point loads: a ``NodeLibrary``, a callable
    returning one, or an exception to raise.
    """
    import importlib.metadata

    from aiflow.discovery import ENTRY_POINT_GROUP

    real_entry_points = importlib.metadata.entry_points

    def entry_point(plugin, group):
        if isinstance(plugin, str):
            name = plugin.partition(":")[0]
            return importlib.metadata.EntryPoint(name, plugin, group)
        return _EntryPoint(plugin)

    def register(*plugins, legacy=()):
        groups = {
            group: [entry_point(p, group) for p in members]
            for group, members in (
                (ENTRY_POINT_GROUP, plugins),
                ("pyiron_ai.node_libraries", legacy),
            )
        }

        def entry_points(group=None, **kwargs):
            # Other groups (sim-atlas's parsers, say) stay as installed.
            if group in groups:
                return list(groups[group])
            if group is not None:
                kwargs["group"] = group
            return real_entry_points(**kwargs)

        monkeypatch.setattr(importlib.metadata, "entry_points", entry_points)

    return register


@pytest.fixture(params=["sequential", "ThreadPoolExecutor"])
def run_executor(request):
    """The run-level ``executor`` of a run: none, or an in-process pool.

    A test of the engine's behaviour takes it so it holds with and without a
    run-level executor: there is one engine, and the executor only changes
    which thread a node's own work runs on.
    """
    if request.param == "sequential":
        yield None
        return
    import concurrent.futures

    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as executor:
        yield executor


# --------------------------------------------------------------------------- #
#  A throwaway node package                                                    #
# --------------------------------------------------------------------------- #
#
# Built on disk per test so the node index (``aiflow.discovery.index``) has real
# modules to import and parse: the sim-atlas ``aiflow`` parser works off live
# objects, not source text, so there is no faking it.  Used by the discovery
# tests and by the GUI's widget fixture.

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
def node_package(tmp_path, monkeypatch):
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
