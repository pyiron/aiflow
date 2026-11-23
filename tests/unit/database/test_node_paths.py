import pathlib
import sys


def reload_modules(monkeypatch):
    """
    Remove the relevant modules from ``sys.modules`` and import them again.
    This forces the configuration loading logic to run.

    Removed through *monkeypatch* so the original modules come back after the
    test: every other module still holds objects from them, and the isolation
    fixture in ``tests/unit/conftest.py`` patches what ``sys.modules`` holds.
    """
    for mod in [
        "aiflow.core.config",
        "aiflow.database.instance_database.node",
    ]:
        monkeypatch.delitem(sys.modules, mod, raising=False)


def test_storage_directories_created(monkeypatch, tmp_path):
    """
    Verify that the storage directories defined in the configuration (or the
    fallback defaults) are created automatically on import.
    """
    # Patch ``Path.home()`` to point to a temporary directory.
    monkeypatch.setattr(pathlib.Path, "home", lambda: tmp_path)

    # Ensure any previous config file is removed.
    config_file = tmp_path / ".pyiron_aiflow_config.json"
    if config_file.is_file():
        config_file.unlink()

    # Reload the modules to trigger configuration loading.
    reload_modules(monkeypatch)
    import aiflow.core.config  # noqa: F401  (triggers creation of the config file)
    import aiflow.database.instance_database.node as node_mod  # noqa: F401

    # Expected paths based on the configuration (or defaults).
    expected_root = pathlib.Path(tmp_path) / "pyiron_core_data"
    expected_workflow = expected_root / "workflows"
    expected_storage = expected_root / ".storage"

    # The config module should have created the directories.
    for p in (expected_root, expected_workflow, expected_storage):
        assert p.is_dir(), f"Directory {p} was not created"

    # The database node module should expose the same paths.
    assert pathlib.Path(node_mod.PYIRON_CORE_ROOT) == expected_root
    assert pathlib.Path(node_mod.DATA_STORAGE) == expected_storage
