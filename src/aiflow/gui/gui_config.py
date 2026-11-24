"""GUI layout: the ``layout`` entry of the GUI's section of the config file.

Nothing is read or written at import; :func:`load_layout` reads the saved
layout when a :class:`~aiflow.gui.gui.PyironFlow` builds its own.
"""

from __future__ import annotations

from dataclasses import dataclass, fields

from aiflow.core import settings

from .settings_manager import SECTION


@dataclass
class GUILayout:
    """Simple container for GUI layout dimensions."""

    flow_widget_width: int = 1200
    flow_widget_height: int = 800
    output_widget_width: int = 400


def load_layout() -> GUILayout:
    """The saved layout, with the default for each dimension not saved."""
    saved = settings.load_section(SECTION).get("layout")
    if not isinstance(saved, dict):
        return GUILayout()
    names = {f.name for f in fields(GUILayout)}
    return GUILayout(**{k: v for k, v in saved.items() if k in names})
