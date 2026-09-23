# BSD 3-Clause License
# 
# Copyright (c) 2025, Jörg Neugebauer
# All rights reserved.

from __future__ import annotations

import json
import logging
import os
import pathlib
import re
import sys
import warnings
from typing import Optional, List

import ipywidgets as ipyw
from IPython.display import display

from core import Graph, Workflow
from pyironflow.reactflow import ReactFlowWidget
from core.config import paths
from pyironflow.gui_config import GUILayout

from .gui_utilities import _run_on_main_thread
from .flow_widget import PyironFlowWidget
from .settings_manager import load_settings, save_settings, ControlSettings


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
        workflow_path: str | pathlib.Path = None,
        nodes_path: Optional[str | pathlib.Path] = None,
        force_module_reload: bool | None = None,
        debug: bool = False,
        extra_workflow_paths: Optional[List[str | pathlib.Path]] = None,
        node_store_path: Optional[str] = None,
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
        self.extra_workflow_paths = list(extra_workflow_paths or [])
        self.node_store_path = node_store_path
        self.hash_nodes = hash_nodes if hash_nodes is not False else self._settings.hash_nodes
        self.db = db
        self.gui_layout = gui_layout
        self.force_module_reload = force_module_reload if force_module_reload is not None else self._settings.force_module_reload
        self.debug = debug if debug is not False else self._settings.debug
        self.allow_remote_source_exec: bool = self._settings.allow_remote_source_exec
        self.recording_enabled: bool = self._settings.recording_enabled
        self.active_tab_index = 0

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
        
        # Push initial settings to frontend
        settings = self.get_settings()
        self._shared_flow_widget.settings_data = json.dumps(settings.to_dict())
        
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
            if command == "getSettings":
                # Send current settings to frontend
                settings = self.get_settings()
                self._active_widget.flow_widget.settings_data = json.dumps(settings.to_dict())
                return
            if command == "updateSettings":
                # Update settings from frontend
                try:
                    settings_dict = json.loads(payload)
                    settings = ControlSettings.from_dict(settings_dict)
                    self.update_settings(settings)
                except Exception as e:
                    self._active_widget._add_log_entry("error", f"updateSettings: {e}")
                return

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

    def add_tab(self):
        label = f"Workflow_{len(self.wf_widgets)}"
        new_wf = Graph(label=label, force_module_reload=self.force_module_reload, db=self.db)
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
        self.active_tab_index = len(self.wf_widgets) - 1
        self.graph = w.graph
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

    def delete_tab(self, index: int = None):
        if index is None:
            index = self.active_tab_index
        self._delete_tab_at_index(index)

    def _delete_tab_at_index(self, index: int):
        if not (0 <= index < len(self.wf_widgets)):
            return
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
        self._broadcast_app_state()
        self._update_vbox()
        self._active_widget.update_gui(export_data=True, sleep_time=0)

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
            database=None,  # TODO: Add database configuration support if needed
            allow_remote_source_exec=self.allow_remote_source_exec,
            recording_enabled=self.recording_enabled,
        )

    def update_settings(self, settings: ControlSettings):
        """Update control parameters from a ControlSettings object.
        
        This updates all instance variables and propagates changes to all
        workflow tabs. Settings are also saved to the configuration file.
        """
        self.debug = settings.debug
        self.force_module_reload = settings.force_module_reload
        self.hash_nodes = settings.hash_nodes
        self.workflow_path = settings.workflow_path
        self.nodes_path = settings.nodes_path
        self.allow_remote_source_exec = settings.allow_remote_source_exec
        self.recording_enabled = settings.recording_enabled
        # database = settings.database  # TODO: Add database configuration support if needed
        
        # Ensure workflow path exists
        if self.workflow_path and not os.path.exists(self.workflow_path):
            try:
                os.makedirs(self.workflow_path)
            except Exception as e:
                logging.warning(f"Failed to create workflow_path {self.workflow_path}: {e}")
        
        # Update nodes_path in sys.path if needed
        if self.nodes_path:
            abs_parent = str(pathlib.Path(os.path.abspath(str(self.nodes_path))).parent)
            if abs_parent not in sys.path:
                sys.path = [abs_parent] + sys.path
        
        # Propagate to all workflow tabs
        for widget in self.wf_widgets:
            widget.workflow_path = self.workflow_path
            widget.nodes_path = self.nodes_path
            widget.graph.force_module_reload = self.force_module_reload
            widget.graph._recording_enabled = self.recording_enabled
        
        # Save to config file
        save_settings(self.get_settings())
        
        logging.info(f"Settings updated: debug={self.debug}, force_module_reload={self.force_module_reload}")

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