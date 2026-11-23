import importlib
import json
import pathlib
import sys


def reload_config_module(monkeypatch):
    """
    Remove the module from ``sys.modules`` and import it again.
    This forces the module‑level code (including the configuration loading) to run.

    Removed through *monkeypatch* so the original module comes back after the
    test: other modules still hold its ``paths``, and the isolation fixture in
    ``tests/unit/conftest.py`` patches what ``sys.modules`` holds.
    """
    monkeypatch.delitem(sys.modules, "aiflow.core.config", raising=False)
    return importlib.import_module("aiflow.core.config")


def test_default_config_creation(monkeypatch, tmp_path):
    """
    When no configuration file exists, importing ``aiflow.core.config`` should create a
    ``.pyiron_aiflow_config.json`` file in the user's home directory (patched to ``tmp_path``)
    and leave the default path values untouched.
    """
    # Patch ``Path.home()`` to point to the temporary directory.
    monkeypatch.setattr(pathlib.Path, "home", lambda: tmp_path)

    config_file = tmp_path / ".pyiron_aiflow_config.json"
    # Ensure the file does not exist before import.
    if config_file.is_file():
        config_file.unlink()

    config = reload_config_module(monkeypatch)

    # The configuration file must have been created.
    assert config_file.is_file(), "Configuration file was not created"

    # Its contents should match the defaults.
    data = json.loads(config_file.read_text())
    expected_root = str(tmp_path / "pyiron_core_data")
    expected_workflow = str(tmp_path / "pyiron_core_data" / "workflows")
    expected_storage = str(tmp_path / "pyiron_core_data" / ".storage")

    assert data["PYIRON_CORE_ROOT"] == expected_root
    assert data["WORKFLOW_STORAGE"] == expected_workflow
    assert data["DATA_STORAGE"] == expected_storage

    # The ``paths`` dataclass should reflect the same default values.
    assert config.paths.PYIRON_CORE_ROOT == pathlib.Path(expected_root)
    assert config.paths.WORKFLOW_STORAGE == pathlib.Path(expected_workflow)
    assert config.paths.DATA_STORAGE == pathlib.Path(expected_storage)


def test_load_custom_config(monkeypatch, tmp_path):
    """
    If a configuration file already exists, importing ``aiflow.core.config`` must read the
    stored values and overwrite the defaults.
    """
    # Patch ``Path.home()`` to the temporary directory.
    monkeypatch.setattr(pathlib.Path, "home", lambda: tmp_path)

    config_file = tmp_path / ".pyiron_aiflow_config.json"

    # Prepare a custom configuration.
    custom_root = tmp_path / "custom_root"
    custom_workflow = custom_root / "custom_workflows"
    custom_storage = custom_root / ".custom_storage"

    custom_config = {
        "PYIRON_CORE_ROOT": str(custom_root),
        "WORKFLOW_STORAGE": str(custom_workflow),
        "DATA_STORAGE": str(custom_storage),
    }

    # Write the custom configuration to disk.
    config_file.write_text(json.dumps(custom_config, indent=2))

    # Reload the module – it should now read the custom values.
    config = reload_config_module(monkeypatch)

    # Verify that the ``paths`` dataclass reflects the custom configuration.
    assert config.paths.PYIRON_CORE_ROOT == custom_root
    assert config.paths.WORKFLOW_STORAGE == custom_workflow
    assert config.paths.DATA_STORAGE == custom_storage

    # Also ensure the file on disk was not altered by the import (i.e., values stay the same).
    data = json.loads(config_file.read_text())
    assert data == custom_config
