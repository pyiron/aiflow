"""How ``~/.pyiron_aiflow_config.json`` sets the storage paths, observed where
stored results and the assistant's files land.  Both follow the ``core``
section (``aiflow.core.settings.storage_paths()``), read when they are used.
"""

import json
import pathlib

from aiflow.core import Workflow
from aiflow.core.settings import StoragePaths, save_section, storage_paths

from .fixtures.nodes import Add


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


def test_without_a_config_file_the_defaults_are_used_and_nothing_is_written():
    root = pathlib.Path.home() / "pyiron_core_data"

    run_stored_node()
    assert [p.parent for p in stored_results()] == [root / ".storage"]
    assert save_conversation().parent == root / "ai_storage" / "conversations"
    assert not config_file().exists()


def test_a_config_file_sets_every_path():
    custom = pathlib.Path.home() / "custom_root"
    core = {
        "root": str(custom),
        "workflows": str(custom / "custom_workflows"),
        "data": str(custom / ".custom_storage"),
        "ai": str(custom / "custom_ai"),
    }
    config = {"core": core}

    config_file().write_text(json.dumps(config))

    assert storage_paths() == StoragePaths(
        **{name: pathlib.Path(path) for name, path in core.items()}
    )
    assert json.loads(config_file().read_text()) == config, "the file was rewritten"
    run_stored_node()
    assert [p.parent for p in stored_results()] == [custom / ".custom_storage"]
    assert save_conversation().parent == custom / "custom_ai" / "conversations"


def test_a_configured_root_moves_the_paths_under_it(monkeypatch, tmp_path):
    home = pathlib.Path.home()
    # Were ``~/data`` left unexpanded, it would be relative: keep anything
    # written there out of the checkout.
    monkeypatch.chdir(tmp_path)

    save_section("core", {"root": "~/data"})

    run_stored_node()
    assert [p.parent for p in stored_results()] == [home / "data" / ".storage"]
