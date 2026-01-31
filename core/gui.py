# Re-export the GUI components from the project_directory package.
# This file allows imports like `from core.gui import GuiGraph, _nodes_to_gui`
# to work even though the actual implementation lives in
# `project_directory/core/gui.py`.

import sys
import pathlib

# Ensure the `project_directory` package (which contains `pyironflow`) is on the import path.
# This allows the re-exported GUI module to access subpackages like `pyironflow`.
# The `core` directory is a sibling of `project_directory`, so we need to go up one level.
_project_dir = pathlib.Path(__file__).resolve().parent.parent / "project_directory"
if str(_project_dir) not in sys.path:
    sys.path.append(str(_project_dir))

from project_directory.core.gui import (
    GuiGraph,
    _nodes_to_gui,
    _edges_to_gui,
    GuiData,
    GuiNode,
    GuiStyle,
    GuiData,
    GUILayout,
    _NodesGUIResult,
    gui_data,
    validate_gui_consistency,
)

__all__ = [
    "GuiGraph",
    "_nodes_to_gui",
    "_edges_to_gui",
    "GuiData",
    "GuiNode",
    "GuiStyle",
    "GUILayout",
    "_NodesGUIResult",
    "gui_data",
    "validate_gui_consistency",
]
