__author__ = "Joerg Neugebauer"
__copyright__ = (
    "Copyright 2024, Max-Planck-Institut for Sustainable Materials GmbH - "
    "Computational Materials Design (CM) Department"
)
__version__ = "0.2"
__maintainer__ = ""
__email__ = ""
__status__ = "development"
__date__ = "Aug 1, 2024"

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    pass

import pathlib

try:
    import anywidget
except ImportError:  # pragma: no cover
    class _DummyAnyWidget:
        """Fallback AnyWidget stub used when the anywidget package is unavailable."""
        pass

    anywidget = type("anywidget", (), {"AnyWidget": _DummyAnyWidget})
import traitlets


class ReactFlowWidget(anywidget.AnyWidget):
    path = pathlib.Path(__file__).parent / "static"
    _esm = path / "widget.js"
    _css = path / "widget.css"
    nodes = traitlets.Unicode("[]").tag(sync=True)
    edges = traitlets.Unicode("[]").tag(sync=True)
    graph = traitlets.Unicode("[]").tag(
        sync=True
    )  # graph for automated layout using ELK
    mydata = traitlets.Unicode("[]").tag(
        sync=True
    )  # dictionary containing nodes, edges, and graph
    commands = traitlets.Unicode("[]").tag(sync=True)
    
    # New traitlets for JavaScript UI components (Phase 0: placeholders, gradually populated)
    tree_data = traitlets.Unicode("[]").tag(
        sync=True
    )  # JSON tree structure for file browser
    output_data = traitlets.Unicode("").tag(
        sync=True
    )  # Text output from node execution
    log_data = traitlets.Unicode("[]").tag(
        sync=True
    )  # JSON array of log entries
    ai_data = traitlets.Unicode("[]").tag(
        sync=True
    )  # JSON array of AI chat messages
    available_nodes = traitlets.Unicode("[]").tag(
        sync=True
    )  # JSON array of available node library items
