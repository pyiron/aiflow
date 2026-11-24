"""How ``~/.pyiron_aiflow_config.json`` sets the storage paths, observed where
stored results and the assistant's files land.  Stored results follow the
``core`` section (``aiflow.core.settings.storage_paths()``); the assistant
still reads the old top-level keys through ``aiflow.core.config`` (#143).

Characterization for #137, including behaviour known to be wrong (#45),
marked ``KNOWN WRONG`` with the stage that fixes it.

The config file is read by calling ``aiflow.core.config._load_paths()`` with
``HOME`` pointing at the test's own directory (``tests/unit/conftest.py``),
not by re-importing the module: a re-import leaves the rest of aiflow holding
the old ``paths`` (#88 §3).  The private call is acceptable because the module
is deleted in #147, together with these tests' need for it.
"""

import json
import pathlib

from aiflow.core import Workflow
from aiflow.core.settings import StoragePaths, save_section, storage_paths
from fixtures.nodes import Add

_PATH_NAMES = ("PYIRON_CORE_ROOT", "WORKFLOW_STORAGE", "DATA_STORAGE", "AI_STORAGE")


def load_paths(monkeypatch, config=None):
    """Write *config* (unless ``None``) to the config file and read it into
    ``paths``, which *monkeypatch* restores after the test."""
    from aiflow.core.config import _load_paths, paths

    if config is not None:
        config_file().write_text(json.dumps(config))
    for name in _PATH_NAMES:
        monkeypatch.setattr(paths, name, getattr(paths, name))
    _load_paths()
    return paths


def config_file():
    return pathlib.Path.home() / ".pyiron_aiflow_config.json"


def stored_results():
    """Every stored result anywhere in the test's ``HOME``."""
    return sorted(pathlib.Path.home().rglob("*.hdf5"))


def run_stored_node():
    wf = Workflow("configured")
    wf.a = Add(x=1, y=2, store=True)
    wf.run()


def save_conversation():
    from aiflow.ai import workflow_assistant

    return workflow_assistant.save_conversation("chat", [{"content": "hi"}])


def test_without_a_config_file_the_defaults_are_written_and_used(monkeypatch):
    home = pathlib.Path.home()
    root = home / "pyiron_core_data"
    # The first import of ``aiflow.core.config`` writes the file into the
    # ``HOME`` of whichever test triggers it (#147 removes that).
    config_file().unlink(missing_ok=True)

    paths = load_paths(monkeypatch)

    assert json.loads(config_file().read_text()) == {
        name: str(getattr(paths, name)) for name in _PATH_NAMES
    }
    assert paths.PYIRON_CORE_ROOT == root
    assert paths.WORKFLOW_STORAGE == root / "workflows"
    run_stored_node()
    assert [p.parent for p in stored_results()] == [root / ".storage"]

    # The assistant resolves its storage through ``storage_paths()`` (#143),
    # whose default no longer doubles ``pyiron_core_data``.
    assert save_conversation().parent == root / "ai_storage" / "conversations"


def test_a_config_file_sets_every_path(monkeypatch):
    custom = pathlib.Path.home() / "custom_root"
    core = {
        "root": str(custom),
        "workflows": str(custom / "custom_workflows"),
        "data": str(custom / ".custom_storage"),
        "ai": str(custom / "custom_ai"),
    }
    # The assistant reads the old top-level key until #143.
    config = {"core": core, "AI_STORAGE": core["ai"]}

    load_paths(monkeypatch, config)

    assert storage_paths() == StoragePaths(
        **{name: pathlib.Path(path) for name, path in core.items()}
    )
    assert json.loads(config_file().read_text()) == config, "the file was rewritten"
    run_stored_node()
    assert [p.parent for p in stored_results()] == [custom / ".custom_storage"]
    # The assistant reads the ``core`` section instead (#143); the old
    # top-level ``AI_STORAGE`` is ignored.
    assert save_conversation().parent == (
        pathlib.Path.home() / "pyiron_core_data" / "ai_storage" / "conversations"
    )


def test_a_configured_root_moves_the_paths_under_it(monkeypatch, tmp_path):
    home = pathlib.Path.home()
    # Were ``~/data`` left unexpanded, it would be relative: keep anything
    # written there out of the checkout.
    monkeypatch.chdir(tmp_path)

    save_section("core", {"root": "~/data"})

    run_stored_node()
    assert [p.parent for p in stored_results()] == [home / "data" / ".storage"]
