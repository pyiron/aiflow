"""How ``~/.pyiron_aiflow_config.json`` sets the storage paths, observed where
stored results and the assistant's files land.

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

    # KNOWN WRONG (#45, #136): fixed by #143.  Should be ``root / "ai_storage"``.
    doubled = root / "pyiron_core_data" / "ai_storage"
    assert paths.AI_STORAGE == doubled
    assert save_conversation().parent == doubled / "conversations"


def test_a_config_file_sets_every_path(monkeypatch):
    custom = pathlib.Path.home() / "custom_root"
    config = {
        "PYIRON_CORE_ROOT": str(custom),
        "WORKFLOW_STORAGE": str(custom / "custom_workflows"),
        "DATA_STORAGE": str(custom / ".custom_storage"),
        "AI_STORAGE": str(custom / "custom_ai"),
    }

    paths = load_paths(monkeypatch, config)

    assert {name: str(getattr(paths, name)) for name in _PATH_NAMES} == config
    assert json.loads(config_file().read_text()) == config, "the file was rewritten"
    run_stored_node()
    assert [p.parent for p in stored_results()] == [custom / ".custom_storage"]
    assert save_conversation().parent == custom / "custom_ai" / "conversations"


def test_a_configured_root_does_not_move_the_paths_under_it(monkeypatch, tmp_path):
    home = pathlib.Path.home()
    # An unexpanded ``~/data`` is relative: keep anything written there out of
    # the checkout.
    monkeypatch.chdir(tmp_path)

    paths = load_paths(monkeypatch, {"PYIRON_CORE_ROOT": "~/data"})

    # KNOWN WRONG (#45, #136): fixed by #141.  ``~`` is not expanded, and
    # ``DATA_STORAGE`` stays at the default instead of following the root, so
    # results should land in ``home / "data" / ".storage"``.
    assert paths.PYIRON_CORE_ROOT == pathlib.Path("~/data")
    run_stored_node()
    assert [p.parent for p in stored_results()] == [
        home / "pyiron_core_data" / ".storage"
    ]
