"""GUI-specific configuration module for aiflow.gui.

This module defines the ``GUILayout`` dataclass and helper functions for
persisting GUI layout dimensions. The general path configuration remains in
``aiflow.core.config`` to avoid creating dependencies from non-GUI modules.
"""

from __future__ import annotations

import json
import pathlib
import warnings
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from aiflow.core.config import paths as Paths


@dataclass
class GUILayout:
    """Simple container for GUI layout dimensions.

    The values are populated from the configuration file on import via
    :func:`_load_gui_layout`.  They can be overridden by the user at runtime
    and are written back to the configuration when defaults are saved.
    """

    flow_widget_width: int = 1200
    flow_widget_height: int = 800
    output_widget_width: int = 400


# Configuration handling for GUI layout – stored in the same JSON file as paths
# directory.
def _get_config_path() -> pathlib.Path:
    """Return the path to the configuration file in the current home directory.

    The function is evaluated each time it is called so that tests that monkey
    patch ``Path.home`` see the updated location.
    """

    return pathlib.Path.home() / ".pyiron_aiflow_config.json"


def _save_gui_layout_defaults() -> None:
    """Write the current default GUI layout to the config file.

    This is used when no configuration file exists or when GUI layout needs to
    be saved separately.  Errors are emitted as warnings so that import does
    not fail.
    """
    try:
        config_path = _get_config_path()
        if config_path.is_file():
            # Read existing config and update GUI_LAYOUT section
            with open(config_path, "r") as f:
                data = json.load(f)
        else:
            # Create new config with just GUI layout
            data = {}

        data["GUI_LAYOUT"] = {
            "flow_widget_width": GUILayout.flow_widget_width,
            "flow_widget_height": GUILayout.flow_widget_height,
            "output_widget_width": GUILayout.output_widget_width,
        }

        with open(config_path, "w") as f:
            json.dump(data, f, indent=2)
    except Exception as e:  # pragma: no cover – defensive
        warnings.warn(f"Failed to write GUI layout config: {e}")


def _load_gui_layout() -> None:
    """Load GUI layout values from the config file.

    If the configuration file does not exist or has no GUI_LAYOUT section,
    default values are used.  The configuration file is created if it doesn't
    exist.
    """
    config_path = _get_config_path()
    if not config_path.is_file():
        # No configuration file – use defaults and save them
        _save_gui_layout_defaults()
        return

    try:
        with open(config_path) as f:
            data = json.load(f)

        # Load GUI layout defaults if present
        if "GUI_LAYOUT" in data:
            layout_cfg = data["GUI_LAYOUT"]
            GUILayout.flow_widget_width = layout_cfg.get(
                "flow_widget_width", GUILayout.flow_widget_width
            )
            GUILayout.flow_widget_height = layout_cfg.get(
                "flow_widget_height", GUILayout.flow_widget_height
            )
            GUILayout.output_widget_width = layout_cfg.get(
                "output_widget_width", GUILayout.output_widget_width
            )
        else:
            # Config exists but has no GUI layout – save defaults
            _save_gui_layout_defaults()
    except Exception as e:  # pragma: no cover – defensive
        warnings.warn(f"Failed to load GUI layout config: {e}")


# Initialise GUI layout configuration on import.
_load_gui_layout()
