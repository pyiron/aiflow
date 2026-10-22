# BSD 3-Clause License
#
# Copyright (c) 2025, Jörg Neugebauer
# All rights reserved.

from __future__ import annotations

import logging
import os
import pathlib
import re
import sys
import warnings
from typing import List

import ipywidgets as ipyw
from IPython.display import display

from aiflow.core import Graph
from aiflow.core.config import paths
from aiflow.gui.gui_config import GUILayout
from aiflow.gui.reactflow import ReactFlowWidget

from .flow_widget import PyironFlowWidget
from .gui_utilities import _run_on_main_thread
from .node_catalog_client import ENV_VAR as _CATALOG_ENV_VAR
from .settings_manager import ControlSettings, load_settings, save_settings


class PyironFlow:
    """
    Top-level coordinator. Owns the single shared ReactFlowWidget,
    the single commands traitlet observer, and the VBox that stacks
    the ReactFlowWidget above the ipywidgets.Output fallback panel.
    No direct print() calls.
    """

    def __init__(
        self,
        wf_list=None,
        hash_nodes=False,
        gui_layout: GUILayout | None = None,
        db=None,
        workflow_path: str | pathlib.Path | None = None,
        nodes_path: str | pathlib.Path | None = None,
        force_module_reload: bool | None = None,
        debug: bool = False,
        extra_workflow_paths: List[str | pathlib.Path] | None = None,
        # Accepted for backwards compatibility only.  Remote catalog search is
        # switched on by the ``node_catalog_url`` setting (Settings → Node
        # catalog), not by this argument.
        node_store_path: str | None = None,
    ):
        # Load settings from config file
        self._settings = load_settings()

        # Use provided parameters if given, otherwise use loaded settings
        if workflow_path is None:
            workflow_path = self._settings.workflow_path or paths.WORKFLOW_STORAGE
        if nodes_path is None:
            nodes_path = self._settings.nodes_path
            if not nodes_path:
                try:
                    import pyiron_nodes

                    nodes_path = pyiron_nodes.__path__[0]
                except ImportError:
                    nodes_path = paths.WORKFLOW_STORAGE

        gui_layout = GUILayout() if gui_layout is None else gui_layout

        if not os.path.exists(workflow_path):
            os.makedirs(workflow_path)

        self.workflow_path = workflow_path
        self.nodes_path = nodes_path
        # Explicit argument wins; otherwise the saved settings supply the extra
        # roots (same precedence as workflow_path / nodes_path above).
        if extra_workflow_paths is None:
            self.extra_workflow_paths = list(self._settings.extra_workflow_paths)
        else:
            self.extra_workflow_paths = list(extra_workflow_paths)
        self.node_store_path = node_store_path
        self.hash_nodes = (
            hash_nodes if hash_nodes is not False else self._settings.hash_nodes
        )
        # A db passed in code wins.  Otherwise the saved database settings are
        # honoured, so a user who configured a connection in the settings panel
        # gets it back on the next PyironFlow() without a setup cell.
        self.database_config = self._settings.database
        self.db = db if db is not None else self._connect_configured_db()
        db = self.db
        self.gui_layout = gui_layout
        self.force_module_reload = (
            force_module_reload
            if force_module_reload is not None
            else self._settings.force_module_reload
        )
        self.debug = debug if debug is not False else self._settings.debug
        self.allow_remote_source_exec: bool = self._settings.allow_remote_source_exec
        self.recording_enabled: bool = self._settings.recording_enabled
        self.node_catalog_url: str = self._settings.node_catalog_url
        #: The value we last exported, so clearing the setting only removes
        #: our own export and never someone's pre-existing shell variable.
        self._catalog_env_written: str = ""
        self._apply_node_catalog_url()
        self.active_tab_index = 0
        #: Copy/Cut clipboard shared by every tab — see
        #: ``PyironFlowWidget._clipboard_owner``.
        self._clipboard_nodes: dict = {}
        self._clipboard_edges: list = []

        if self.nodes_path is not None:
            abs_parent = str(pathlib.Path(os.path.abspath(str(self.nodes_path))).parent)
            if abs_parent not in sys.path:
                sys.path = [abs_parent] + sys.path

        if wf_list is None:
            wf_list = [Graph(label="Workflow", db=db)]

        # Single shared ReactFlowWidget
        self._shared_flow_widget = ReactFlowWidget(
            layout=ipyw.Layout(
                width="100%",
                height=f"{gui_layout.flow_widget_height}px",
            )
        )

        # Per-tab wrappers
        self.wf_widgets: List[PyironFlowWidget] = []
        for wf in wf_list:
            w = PyironFlowWidget(
                wf=wf,
                gui_layout=gui_layout,
                main_widget=self,
                db=self.db,
                workflow_path=workflow_path,
                nodes_path=self.nodes_path,
                flow_widget=self._shared_flow_widget,
                extra_workflow_paths=self.extra_workflow_paths,
                node_store_path=self.node_store_path,
            )
            w.graph.force_module_reload = self.force_module_reload
            self.wf_widgets.append(w)

        # Single observer on the shared widget
        self._shared_flow_widget.observe(self._on_commands_change, names="commands")

        # ----------------------------------------------------------------
        # VBox layout
        # ----------------------------------------------------------------
        # Row 0: ReactFlowWidget  — always visible, fixed height.
        # Row 1: ipywidgets.Output — starts collapsed (width/height = 0,
        #         visibility = hidden).  Expands automatically when an
        #         interactive widget is routed to it via
        #         _show_widget_in_ipy_output(), and collapses again via
        #         _hide_ipy_output().
        #
        # No fixed height on the VBox so the Output panel can grow
        # below the ReactFlowWidget without clipping.
        # ----------------------------------------------------------------
        self._vbox = ipyw.VBox(
            [
                self._shared_flow_widget,
                self.wf_widgets[self.active_tab_index].ipy_output,
            ],
            layout=ipyw.Layout(width="100%"),
        )

        # Initialise active tab
        self.wf_widgets[self.active_tab_index].initialize()

        # Push initial settings to frontend.  Routed through the widget so the
        # payload carries the same extras the panel gets on every later push
        # (notably whether a database password is stored).
        self.wf_widgets[self.active_tab_index]._cmd_get_settings()

        self.wf_widgets[self.active_tab_index].update_gui(
            export_data=True, sleep_time=0
        )
        self.graph = self.wf_widgets[self.active_tab_index].graph

    # -----------------------------------------------------------------------
    # Command observer
    # -----------------------------------------------------------------------

    def _on_commands_change(self, change):
        raw: str = change.get("new", "")
        if not raw:
            return

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            logging.getLogger("pyiron_log").setLevel(logging.WARNING)

            if ": " not in raw:
                return
            command, rest = raw.split(": ", 1)
            command = command.strip()
            payload = re.sub(r"\s*-\s*\d+\s*$", "", rest).strip()

            if command == "addTab":
                self.add_tab()
                return
            if command == "removeTab":
                self._delete_tab_by_id(payload)
                return
            if command == "switchTab":
                self._switch_tab_by_id(payload)
                return
            # getSettings / updateSettings are deliberately *not* intercepted
            # here.  They fall through to the active widget's dispatch_command,
            # whose _cmd_update_settings calls self.update_settings() and then
            # refreshes the sidebar tree, the canvas and settings_data — which
            # is what makes a changed nodes_path or workflow_path visible
            # without a kernel restart.  Answering them here would skip all of
            # that (and did, until this comment replaced those branches).

            # ------------------------------------------------------------------
            # "run" is always dispatched on the tornado IOLoop (main thread).
            #
            # nglview.NGLWidget opens a ZMQ comm during __init__; this must
            # happen on the thread that owns the kernel's IOLoop.  Traitlet
            # observers can fire on any thread, so we hand off explicitly.
            # ------------------------------------------------------------------
            if command == "run":
                _run_on_main_thread(
                    lambda: self.wf_widgets[self.active_tab_index].dispatch_command(
                        command, payload
                    )
                )
                return

            self.wf_widgets[self.active_tab_index].dispatch_command(
                command,
                payload,
            )

    # -----------------------------------------------------------------------
    # Tab management
    # -----------------------------------------------------------------------

    @property
    def _active_widget(self) -> PyironFlowWidget:
        return self.wf_widgets[self.active_tab_index]

    def _update_vbox(self):
        """
        Rebuild VBox children to point to the current tab's ipy_output.

        Each PyironFlowWidget owns its own Output widget so that switching
        tabs does not destroy an in-progress visualisation in another tab.
        """
        self._vbox.children = [
            self._shared_flow_widget,
            self._active_widget.ipy_output,
        ]

    def add_tab(self, activate: bool = True):
        """Open a new, empty workflow tab.

        *activate* is what the + button does.  A node that returns a ``Graph``
        while running in a tab the user is not watching passes ``False``: its
        new tab appears in the bar, but the canvas in front stays put.
        """
        label = f"Workflow_{len(self.wf_widgets)}"
        new_wf = Graph(
            label=label, force_module_reload=self.force_module_reload, db=self.db
        )
        w = PyironFlowWidget(
            wf=new_wf,
            gui_layout=self.gui_layout,
            main_widget=self,
            db=self.db,
            workflow_path=self.workflow_path,
            nodes_path=self.nodes_path,
            flow_widget=self._shared_flow_widget,
            extra_workflow_paths=self.extra_workflow_paths,
            node_store_path=self.node_store_path,
        )
        w.graph.force_module_reload = self.force_module_reload
        self.wf_widgets.append(w)
        if activate:
            self.active_tab_index = len(self.wf_widgets) - 1
            self.graph = w.graph
            # Before anything is pushed: a fresh tab shows its own empty log
            # and output panel, not the ones belonging to the tab it replaced.
            w.replay_tab_traits()
        self._broadcast_app_state()
        self._update_vbox()
        w.update_gui(export_data=True, sleep_time=0)

    def _delete_tab_by_id(self, tab_id: str):
        idx = next(
            (i for i, w in enumerate(self.wf_widgets) if w.tab_id == tab_id),
            None,
        )
        if idx is None:
            self._active_widget._add_log_entry(
                "warning", f"removeTab: unknown id={tab_id}"
            )
            return
        self._delete_tab_at_index(idx)

    def delete_tab(self, index: int | None = None):
        if index is None:
            index = self.active_tab_index
        self._delete_tab_at_index(index)

    def _delete_tab_at_index(self, index: int):
        if not (0 <= index < len(self.wf_widgets)):
            return
        closing = self.wf_widgets[index]
        note = self._stop_run_for_close(closing)
        del self.wf_widgets[index]
        if not self.wf_widgets:
            default = Graph(
                label="Workflow",
                force_module_reload=self.force_module_reload,
                db=self.db,
            )
            w = PyironFlowWidget(
                wf=default,
                gui_layout=self.gui_layout,
                main_widget=self,
                db=self.db,
                workflow_path=self.workflow_path,
                nodes_path=self.nodes_path,
                flow_widget=self._shared_flow_widget,
                extra_workflow_paths=self.extra_workflow_paths,
                node_store_path=self.node_store_path,
            )
            self.wf_widgets.append(w)
        self.active_tab_index = min(self.active_tab_index, len(self.wf_widgets) - 1)
        self.graph = self.wf_widgets[self.active_tab_index].graph
        self._active_widget.replay_tab_traits()
        if note:
            # Into the tab that survives: the log belonging to the one just
            # closed went with it.
            self._active_widget._add_log_entry("info", note)
        self._broadcast_app_state()
        self._update_vbox()
        self._active_widget.update_gui(export_data=True, sleep_time=0)

    def _stop_run_for_close(self, widget) -> str:
        """End the run in a tab being closed.  Returns what to report, if any.

        A run waiting on a cluster job is *detached*: the driver thread lets
        go, and the job stays in the queue, check-pointed in the database and
        recoverable from the database panel.  Killing someone's allocation
        because they tidied up a tab would be the wrong trade by a long way.

        Anything else is cancelled outright — there is nowhere for it to carry
        on.  The tab bar asks before closing that one (see ``TabStrip``), so by
        the time this runs the user has already agreed to lose the work.
        """
        if not widget._run_active:
            return ""
        label = widget._run_label
        if widget._run_on_queue():
            widget._cmd_stop_run(detach=True)
            return (
                f"Closed '{widget.graph.label}' while '{label}' was waiting on "
                f"the queue. The submitted job was left running — recover it "
                f"from the database panel."
            )
        widget._cmd_stop_run()
        return f"Closed '{widget.graph.label}' — stopping its run of '{label}'."

    def _switch_tab_by_id(self, tab_id: str):
        idx = next(
            (i for i, w in enumerate(self.wf_widgets) if w.tab_id == tab_id),
            None,
        )
        if idx is None:
            self._active_widget._add_log_entry(
                "warning", f"switchTab: unknown id={tab_id}"
            )
            return
        self.switch_tab(idx)

    def switch_tab(self, index: int):
        if not (0 <= index < len(self.wf_widgets)):
            return
        self.active_tab_index = index
        self.graph = self.wf_widgets[index].graph
        # The shared ReactFlowWidget shows one tab at a time; this is what
        # makes it show this one — its canvas, its node badges, its Run/Stop
        # state, its output panel, its log — including while another tab's
        # workflow carries on running behind it.
        self._active_widget.replay_tab_traits()
        self._broadcast_app_state()
        self._update_vbox()
        self._active_widget.update_gui(export_data=True, sleep_time=0)

    def _broadcast_app_state(self):
        self._active_widget._push_app_state()

    # -----------------------------------------------------------------------
    # Settings management
    # -----------------------------------------------------------------------

    def get_settings(self) -> ControlSettings:
        """Return current control settings as a ControlSettings object."""
        return ControlSettings(
            debug=self.debug,
            force_module_reload=self.force_module_reload,
            hash_nodes=self.hash_nodes,
            workflow_path=str(self.workflow_path),
            nodes_path=str(self.nodes_path),
            extra_workflow_paths=[str(p) for p in self.extra_workflow_paths],
            database=self.database_config,
            allow_remote_source_exec=self.allow_remote_source_exec,
            recording_enabled=self.recording_enabled,
            node_catalog_url=self.node_catalog_url,
        )

    # -- node catalog -------------------------------------------------------

    def _apply_node_catalog_url(self) -> None:
        """Export the configured catalog URL as ``SIM_ATLAS_API_URL``.

        :mod:`aiflow.gui.node_catalog_client` reads that variable on every
        call, so this is all it takes for the sidebar's catalog search to
        start working — the equivalent of the ``os.environ[...] = ...`` line
        a notebook would otherwise need before importing.

        A variable that was already set in the environment wins over an empty
        setting: someone who exports it in their shell or their JupyterHub
        profile should not have it erased by a settings panel they never
        filled in.  A non-empty setting does override it, because that is the
        user typing a URL and pressing Save.
        """
        url = (self.node_catalog_url or "").strip()
        if url:
            os.environ[_CATALOG_ENV_VAR] = url
        else:
            # Only clear what we ourselves put there.
            if os.environ.get(_CATALOG_ENV_VAR) == self._catalog_env_written:
                os.environ.pop(_CATALOG_ENV_VAR, None)
        self._catalog_env_written = url

    # -- database -----------------------------------------------------------

    def _connect_configured_db(self):
        """The database the saved settings ask for, or ``None``.

        Called from ``__init__``, where there is no widget to log into yet and
        no user waiting on an answer — a connection that cannot be made must
        not stop the GUI from opening, so it degrades to "no database" with a
        warning.
        """
        cfg = self.database_config
        if cfg is None or not cfg.enabled:
            return None
        try:
            from .credentials import get_db_password
            from .database_connect import connect

            password, _ = get_db_password(cfg.secret_key())
            return connect(cfg, password)
        except Exception as e:
            logging.warning(f"Configured database unavailable: {e}")
            return None

    def _apply_database_config(self, cfg) -> tuple[bool, str]:
        """Attach the database *cfg* describes to every tab.

        Returns ``(ok, message)``.  On failure the previous *connection* is
        kept — a typo in the host field should not silently detach a working
        database and lose the recording target mid-session — but ``cfg`` is
        still recorded as the configuration, so what the user typed is what
        gets saved and shown back to them.  Those are different things: a
        connection that could not be opened is no reason to throw away the
        form, which would otherwise come back empty after a restart.
        """
        from .credentials import get_db_password
        from .database_connect import DatabaseConnectError, connect, describe

        if cfg is None or not cfg.enabled:
            self.database_config = cfg
            self._attach_db(None)
            return True, "Database disconnected."

        try:
            password, _ = get_db_password(cfg.secret_key())
            db = connect(cfg, password)
        except DatabaseConnectError as e:
            self.database_config = cfg
            return False, str(e)
        except Exception as e:  # pragma: no cover - driver-specific
            self.database_config = cfg
            return False, f"Could not connect: {e}"

        self.database_config = cfg
        self._attach_db(db)
        return True, f"Connected to {describe(cfg)}."

    def _attach_db(self, db) -> None:
        """Point this GUI and every open tab at *db* (which may be ``None``)."""
        self.db = db
        for widget in self.wf_widgets:
            widget.db = db
            widget.graph._db = db

    def update_settings(self, settings: ControlSettings) -> tuple[bool, str]:
        """Update control parameters from a ControlSettings object.

        This updates all instance variables and propagates changes to all
        workflow tabs. Settings are also saved to the configuration file.

        Returns ``(ok, message)`` describing the database part of the update —
        everything else either applies or is reported as a validation warning.
        A failed database connect leaves the rest of the settings applied and
        the previous database in place.
        """
        self.debug = settings.debug
        self.force_module_reload = settings.force_module_reload
        self.hash_nodes = settings.hash_nodes
        self.workflow_path = settings.workflow_path
        self.nodes_path = settings.nodes_path
        self.extra_workflow_paths = list(settings.extra_workflow_paths)
        self.allow_remote_source_exec = settings.allow_remote_source_exec
        self.recording_enabled = settings.recording_enabled
        self.node_catalog_url = settings.node_catalog_url
        # node_catalog_client reads the environment on every call, so the new
        # URL is live for the next catalog search — no kernel restart.
        self._apply_node_catalog_url()

        # Ensure workflow path exists
        if self.workflow_path and not os.path.exists(self.workflow_path):
            try:
                os.makedirs(self.workflow_path)
            except Exception as e:
                logging.warning(
                    f"Failed to create workflow_path {self.workflow_path}: {e}"
                )

        # Update nodes_path in sys.path if needed
        if self.nodes_path:
            abs_parent = str(pathlib.Path(os.path.abspath(str(self.nodes_path))).parent)
            if abs_parent not in sys.path:
                sys.path = [abs_parent] + sys.path

        # Propagate to all workflow tabs
        for widget in self.wf_widgets:
            widget.workflow_path = self.workflow_path
            widget.nodes_path = self.nodes_path
            # PyironFlowWidget keeps these as Path objects, not strings.
            widget.extra_workflow_paths = [
                pathlib.Path(p) for p in self.extra_workflow_paths
            ]
            widget.graph.force_module_reload = self.force_module_reload
            # `_recording_enabled` is deliberately *not* pushed here.  Storage
            # is a per-graph switch owned by the toolbar toggle, and saving an
            # unrelated setting must not silently re-arm recording on a tab the
            # user switched off.  `self.recording_enabled` stays the default
            # that newly created or freshly loaded graphs start from.

            # A Save directory picked from the tab bar can be orphaned by a
            # path change here.  Dropping it falls back to the new
            # workflow_path, where leaving it would keep writing into a
            # directory the user has just removed from the configuration.
            save_root = getattr(widget, "_save_root", None)
            if save_root is not None and not any(
                save_root.is_relative_to(root)
                for root in widget._allowed_workflow_roots()
            ):
                widget._save_root = None

        # Reconnect only when the connection actually changed; the database
        # class is a singleton per connection string, but init() still touches
        # the server and the storage directory on every call.  The exception is
        # a config that is configured but not attached — a previous attempt
        # failed, or the password only arrived afterwards — where pressing Save
        # again has to mean "try that once more" rather than "nothing to do".
        db = settings.database
        needs_retry = db is not None and db.enabled and self.db is None
        db_ok, db_message = True, ""
        if db != self.database_config or needs_retry:
            db_ok, db_message = self._apply_database_config(db)

        # Save to config file
        save_settings(self.get_settings())

        # The workflow roots and the database may both have changed, and the
        # toolbar's storage indicator and the Save-directory dropdown read both
        # off app_state.
        self._broadcast_app_state()

        logging.info(
            f"Settings updated: debug={self.debug}, force_module_reload={self.force_module_reload}"
        )
        return db_ok, db_message

    # -----------------------------------------------------------------------
    # Display
    # -----------------------------------------------------------------------

    def _repr_html_(self):
        self._active_widget.update_gui(export_data=True, sleep_time=0.2)
        # Display the persistent VBox:
        #   row 0 — ReactFlowWidget  (always visible, full height)
        #   row 1 — ipywidgets.Output (hidden until a widget is routed to it,
        #            then expands below the GUI with explicit dimensions set
        #            before display() is called — required for WebGL widgets)
        display(self._vbox)
