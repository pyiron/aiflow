# Re-export the GUI components from the src package.
# This file allows imports like `from core.gui import GuiGraph, _nodes_to_gui`
# to work even though the actual implementation lives in
# `src/core/gui.py`.

import sys
import pathlib

# Ensure the `src` directory (which contains the `src.core.gui` implementation) is on the import path.
# This allows the re-exported GUI module to access subpackages like `pyironflow`.
# The `core` directory is a sibling of `src`, so we need to go up one level.
_src_dir = pathlib.Path(__file__).resolve().parent.parent / "src"
if str(_src_dir) not in sys.path:
    sys.path.append(str(_src_dir))

from src.core.gui import (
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
    PyironFlow,
    PyironFlowWidget,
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
    "PyironFlow",
    "PyironFlowWidget",
]
