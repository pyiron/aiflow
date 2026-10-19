# aiflow/gui/reactflow.py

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

    # Per-node run status: JSON {label: status} — pushed incrementally while a
    # run is in flight so the canvas can light up live.  Deliberately separate
    # from `mydata`, which triggers a full ELK re-layout on the frontend and is
    # therefore unusable for progress ticks.
    node_status     = traitlets.Unicode("{}").tag(sync=True)

    # Sidebar
    tree_data       = traitlets.Unicode("[]").tag(sync=True)
    #: The same tree before any sidebar filter narrowed it.  Panels that
    #: browse the library in their own right — the Migrate node picker — read
    #: this, so typing in the sidebar never shortens their list.
    tree_data_full  = traitlets.Unicode("[]").tag(sync=True)

    # Plain-text output (legacy fallback)
    output_data     = traitlets.Unicode("").tag(sync=True)

    # ✅ MIME output bundle — MUST be present for rich output to work
    # Shape: JSON array of {mime_type, data, metadata} objects
    output_mime     = traitlets.Unicode("[]").tag(sync=True)

    # Log / AI / app state / settings
    log_data        = traitlets.Unicode("[]").tag(sync=True)
    ai_data         = traitlets.Unicode("[]").tag(sync=True)

    # AI assistant status: {running, step, config} — drives the chat's control
    # bar and its Stop button while a run is in flight.
    ai_state        = traitlets.Unicode("{}").tag(sync=True)

    # Node run status: {running, node} — drives the node toolbar's Run/Stop
    # swap and greys out every other Run button while a run is in flight.
    # Separate from `node_status`, which is per-node and changes on every
    # transition; this one changes exactly twice per run.
    run_state       = traitlets.Unicode("{}").tag(sync=True)

    app_state       = traitlets.Unicode("{}").tag(sync=True)
    settings_data   = traitlets.Unicode("{}").tag(sync=True)
    db_data         = traitlets.Unicode("{}").tag(sync=True)

    # One directory listing, for the settings panel's path pickers:
    # {field, path, parent, dirs: [{name, path}], error}
    browse_data     = traitlets.Unicode("{}").tag(sync=True)

    # Answers to settings actions that are not a whole settings push —
    # "Test connection" verdicts, credential save/clear confirmations and path
    # validation warnings: {kind, status, message, ...}.  Carries the *presence*
    # and origin of a secret, never its value.
    settings_status = traitlets.Unicode("{}").tag(sync=True)

    # ReactFlow mirrors
    nodes           = traitlets.Unicode("[]").tag(sync=True)
    edges           = traitlets.Unicode("[]").tag(sync=True)

    # Command channel JS → Python
    commands        = traitlets.Unicode("").tag(sync=True)

    available_nodes = traitlets.Unicode("[]").tag(sync=True)
