"""Configuration module for pyiron_core.

This module defines the ``paths`` dataclass for storage locations along with
helper functions to persist configuration to a JSON file in the user's home
directory.  GUI-specific configuration is handled by the ``aiflow.gui.gui_config``
module.  Upon import this module loads any existing configuration and ensures
that required storage directories exist.
"""

from __future__ import annotations

import json
import pathlib
import warnings
from dataclasses import dataclass

from aiflow.core import settings


@dataclass
class paths:
    """Default storage paths used throughout the library.

    The paths are mutable – loading a configuration file updates the class
    attributes in‑place, allowing the rest of the codebase to reference the
    current locations directly via ``paths.PYIRON_CORE_ROOT`` etc.
    """

    PYIRON_CORE_ROOT: pathlib.Path = pathlib.Path.home() / "pyiron_core_data"
    WORKFLOW_STORAGE: pathlib.Path = PYIRON_CORE_ROOT / "workflows"
    DATA_STORAGE: pathlib.Path = PYIRON_CORE_ROOT / ".storage"
    AI_STORAGE: pathlib.Path = PYIRON_CORE_ROOT / "pyiron_core_data" / "ai_storage"


# Configuration handling for paths – stored in a hidden JSON file in the home
# directory.
def _get_config_path() -> pathlib.Path:
    """Return the path to the configuration file in the current home directory.

    The function is evaluated each time it is called so that tests that monkey
    patch ``Path.home`` see the updated location.
    """

    return pathlib.Path.home() / ".pyiron_aiflow_config.json"


def _save_default_paths() -> None:
    """Write the current default paths to the config file.

    This is used when no configuration file exists.  Errors are emitted as
    warnings so that import does not fail.
    """
    defaults = {
        "PYIRON_CORE_ROOT": str(paths.PYIRON_CORE_ROOT),
        "WORKFLOW_STORAGE": str(paths.WORKFLOW_STORAGE),
        "DATA_STORAGE": str(paths.DATA_STORAGE),
        "AI_STORAGE": str(paths.AI_STORAGE),
    }
    try:
        # Only called when there is no config file, so this writes exactly
        # these keys, through the one writer of the file.  The old layout keeps
        # a string, not a dict, under each key; this goes away with the module
        # (#147).
        for key, value in defaults.items():
            settings.save_section(key, value)
    except Exception as e:  # pragma: no cover – defensive
        warnings.warn(f"Failed to write default paths config: {e}")


def _load_paths() -> None:
    """Load path values from the config file.

    If the configuration file does not exist, it is created with the default
    values.  Individual keys are optional – missing entries are ignored.
    """
    config_path = _get_config_path()
    if not config_path.is_file():
        # No configuration file – compute fresh defaults based on the current home.
        default_root = pathlib.Path.home() / "pyiron_core_data"
        paths.PYIRON_CORE_ROOT = default_root
        paths.WORKFLOW_STORAGE = default_root / "workflows"
        paths.DATA_STORAGE = default_root / ".storage"
        paths.AI_STORAGE = default_root / "pyiron_core_data" / "ai_storage"
        _save_default_paths()
        return
    try:
        with open(config_path) as f:
            data = json.load(f)
        if "PYIRON_CORE_ROOT" in data:
            paths.PYIRON_CORE_ROOT = pathlib.Path(data["PYIRON_CORE_ROOT"])
        if "WORKFLOW_STORAGE" in data:
            paths.WORKFLOW_STORAGE = pathlib.Path(data["WORKFLOW_STORAGE"])
        if "DATA_STORAGE" in data:
            paths.DATA_STORAGE = pathlib.Path(data["DATA_STORAGE"])
        if "AI_STORAGE" in data:
            paths.AI_STORAGE = pathlib.Path(data["AI_STORAGE"])
    except Exception as e:  # pragma: no cover – defensive
        warnings.warn(f"Failed to load paths config: {e}")


# Initialise configuration on import.
_load_paths()

# Ensure that the storage directories exist.  ``pathlib.Path(...).mkdir`` is
# safe to call repeatedly because ``exist_ok=True``.
for _p in (
    paths.PYIRON_CORE_ROOT,
    paths.WORKFLOW_STORAGE,
    paths.DATA_STORAGE,
    paths.AI_STORAGE,
):
    pathlib.Path(_p).mkdir(parents=True, exist_ok=True)
