# pyironflow/reactflow.py

import anywidget
import traitlets
import pathlib

_BUNDLE = pathlib.Path(__file__).parent / "static" / "widget.js"
_CSS    = pathlib.Path(__file__).parent / "static" / "widget.css"


class ReactFlowWidget(anywidget.AnyWidget):

    _esm = traitlets.Unicode("").tag(sync=True)
    _css = traitlets.Unicode("").tag(sync=True)

    def __init__(self, **kwargs):
        if _BUNDLE.exists():
            self._esm = _BUNDLE.read_text(encoding="utf-8")
        if _CSS.exists():
            self._css = _CSS.read_text(encoding="utf-8")
        super().__init__(**kwargs)

    # Graph data
    mydata          = traitlets.Unicode("{}").tag(sync=True)

    # Sidebar
    tree_data       = traitlets.Unicode("[]").tag(sync=True)

    # Plain-text output (legacy fallback)
    output_data     = traitlets.Unicode("").tag(sync=True)

    # ✅ MIME output bundle — MUST be present for rich output to work
    # Shape: JSON array of {mime_type, data, metadata} objects
    output_mime     = traitlets.Unicode("[]").tag(sync=True)

    # Log / AI / app state / settings
    log_data        = traitlets.Unicode("[]").tag(sync=True)
    ai_data         = traitlets.Unicode("[]").tag(sync=True)
    app_state       = traitlets.Unicode("{}").tag(sync=True)
    settings_data   = traitlets.Unicode("{}").tag(sync=True)
    db_data         = traitlets.Unicode("{}").tag(sync=True)

    # ReactFlow mirrors
    nodes           = traitlets.Unicode("[]").tag(sync=True)
    edges           = traitlets.Unicode("[]").tag(sync=True)

    # Command channel JS → Python
    commands        = traitlets.Unicode("").tag(sync=True)

    available_nodes = traitlets.Unicode("[]").tag(sync=True)
