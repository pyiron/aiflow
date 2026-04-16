from __future__ import annotations

import contextlib
import datetime
import io
import json
import pathlib
import re
import sys
import threading
import time
import traceback
import uuid
from typing import Any, Union, List, Optional, get_origin, get_args

import ipywidgets as ipyw
import pygments
import pygments.lexers
import pygments.formatters

from core import Edge, GroupNode, Node, get_node_from_path, Graph, Workflow
from core.config import paths
from pyironflow.reactflow import ReactFlowWidget
from pyironflow import backend_api
from pyironflow.gui_config import GUILayout

from .gui_utilities import (
    NotData,
    _nodes_to_gui,
    _edges_to_gui,
    validate_gui_consistency,
    _is_ipywidget,
    _capture_rich_output,
    _try_widget_repr,
)


class PyironFlowWidget:
    """
    Manages a single workflow tab.

    OUTPUT POLICY
    -------------
    All user-visible messages MUST go through self._add_log_entry().
    Direct print() calls are FORBIDDEN — they appear above the widget.
    """

    def __init__(
        self,
        workflow_path: str,
        nodes_path: str,
        wf: Optional[Union[Workflow, Graph]] = None,
        gui_layout: GUILayout | None = None,
        main_widget: Optional["PyironFlow"] = None,
        db=None,
        flow_widget: ReactFlowWidget = None,
    ):
        gui_layout = GUILayout() if gui_layout is None else gui_layout

        if wf is None:
            graph = Graph("Workflow")
        elif isinstance(wf, Workflow):
            graph = wf._graph.copy()
        elif isinstance(wf, Graph):
            graph = wf.copy()
        else:
            raise ValueError("wf must be a Workflow or Graph object")

        self.graph = graph
        self.main_widget = main_widget
        self.db = db
        self.workflow_path = workflow_path
        self.nodes_path = nodes_path
        self._counter = 0
        self._selected_nodes: List[str] = []
        self.tab_id = str(uuid.uuid4())

        if flow_widget is None:
            raise ValueError("flow_widget must be provided — pass the shared instance.")
        self.flow_widget = flow_widget

        # ----------------------------------------------------------------
        # ipywidgets.Output fallback panel
        # ----------------------------------------------------------------
        # Used exclusively for interactive widgets (e.g. nglview.NGLWidget)
        # that require a live ZMQ comm channel and cannot be serialised into
        # the React MIME output panel.
        #
        # CRITICAL — NGLWidget / Three.js requirement:
        #   The Output container MUST have non-zero dimensions and be
        #   visible in the DOM *before* display() is called.  Three.js
        #   queries getBoundingClientRect() during initialisation; a
        #   zero-size container yields a zero-size WebGL canvas that
        #   renders nothing even after the layout is later expanded.
        #
        # Strategy:
        #   • Starts fully collapsed (width/height = 0, hidden).
        #   • _show_widget_in_ipy_output() expands it BEFORE display().
        #   • _hide_ipy_output() collapses it again and clears content.
        # ----------------------------------------------------------------
        self.ipy_output = ipyw.Output(
            layout=ipyw.Layout(
                width="0px",
                height="0px",
                min_width="0px",
                min_height="0px",
                visibility="hidden",
                overflow="auto",
                border="none",
            )
        )

    # -----------------------------------------------------------------------
    # Initialisation
    # -----------------------------------------------------------------------

    def initialize(self):
        """Push all initial data to the frontend."""
        self.flow_widget.output_data = ""
        self.flow_widget.output_mime = "[]"
        self.flow_widget.log_data = json.dumps([])
        self.flow_widget.settings_data = json.dumps({})
        self.flow_widget.ai_data = json.dumps(
            [
                {
                    "id": str(datetime.datetime.now().timestamp()),
                    "role": "assistant",
                    "content": (
                        "Hello! I'm your AI workflow assistant. "
                        "Ask me anything about building or optimising your workflows."
                    ),
                    "timestamp": datetime.datetime.now().isoformat(),
                }
            ]
        )
        self._log_diagnostics()
        self._refresh_tree_data()
        self._push_app_state()

    # -----------------------------------------------------------------------
    # Diagnostics
    # -----------------------------------------------------------------------

    def _log_diagnostics(self):
        """Startup diagnostics → log_data traitlet only. No print()."""
        wp = pathlib.Path(self.workflow_path)
        np_ = pathlib.Path(self.nodes_path)

        def _e(level, msg):
            return {
                "timestamp": datetime.datetime.now().isoformat(),
                "level": level,
                "message": msg,
            }

        entries = []
        entries.append(_e("info", "─── PyironFlow startup diagnostics ───"))
        entries.append(_e("info", f"workflow_path : {wp.resolve()}"))
        entries.append(_e("info", f"  exists      : {wp.exists()}"))
        entries.append(_e("info", f"  is_dir      : {wp.is_dir()}"))

        if wp.is_dir():
            json_files = list(wp.glob("*.json"))
            entries.append(_e("info", f"  .json files : {len(json_files)}"))
            for f in json_files[:5]:
                entries.append(_e("info", f"    {f.name}"))
            if len(json_files) > 5:
                entries.append(_e("info", f"    ... and {len(json_files) - 5} more"))
        else:
            entries.append(
                _e("warning", "  ⚠ workflow_path does not exist or is not a directory")
            )

        entries.append(_e("info", f"nodes_path    : {np_.resolve()}"))
        entries.append(_e("info", f"  exists      : {np_.exists()}"))
        entries.append(_e("info", f"  is_dir      : {np_.is_dir()}"))

        if np_.is_dir():
            py_files = list(np_.rglob("*.py"))
            entries.append(_e("info", f"  .py files   : {len(py_files)}"))
            for f in py_files[:5]:
                try:
                    entries.append(_e("info", f"    {f.relative_to(np_)}"))
                except ValueError:
                    entries.append(_e("info", f"    {f.name}"))
            if len(py_files) > 5:
                entries.append(_e("info", f"    ... and {len(py_files) - 5} more"))
        else:
            entries.append(
                _e("warning", "  ⚠ nodes_path does not exist or is not a directory")
            )

        has_fn = hasattr(backend_api, "get_file_tree")
        entries.append(
            _e("info", f"backend_api   : {getattr(backend_api, '__file__', 'unknown')}")
        )
        entries.append(_e("info", f"  get_file_tree available: {has_fn}"))
        if not has_fn:
            entries.append(
                _e("warning", "  ⚠ get_file_tree missing — tree will use fallback")
            )

        self.flow_widget.log_data = json.dumps(entries)

    # -----------------------------------------------------------------------
    # Log / output helpers
    # -----------------------------------------------------------------------

    def _add_log_entry(self, level: str, message: str):
        """Append to log_data traitlet. No print()."""
        try:
            existing = (
                json.loads(self.flow_widget.log_data)
                if self.flow_widget.log_data
                else []
            )
            existing.append(
                {
                    "timestamp": datetime.datetime.now().isoformat(),
                    "level": level,
                    "message": message,
                }
            )
            self.flow_widget.log_data = json.dumps(existing)
        except Exception as e:
            print(f"[PyironFlow log error] {e}: {message}", file=sys.stderr)

    def _set_mime_output(self, parts: list):
        """
        Push MIME bundles to output_mime traitlet.
        Also populates legacy output_data with any plain-text parts.
        """
        self.flow_widget.output_mime = json.dumps(parts)
        text_parts = [p["data"] for p in parts if p.get("mime_type") == "text/plain"]
        if text_parts:
            self.flow_widget.output_data = "\n".join(text_parts)

    def _show_widget_in_ipy_output(self, widget):
        """
        Display an interactive widget in the ipywidgets.Output fallback panel.

        Order of operations
        -------------------
        1. Expand the Output container to its target size and make it
           visible *before* calling display().  This is mandatory for
           Three.js / WebGL widgets (e.g. nglview.NGLWidget): the engine
           calls getBoundingClientRect() during initialisation and will
           produce a zero-size canvas — and therefore render nothing —
           if the container has width=0 or visibility=hidden at that moment.
        2. Clear any previous content (wait=True prevents a flash).
        3. Display the new widget into the now-visible, correctly-sized
           container.
        """
        # Step 1 — expand FIRST so the DOM element has real dimensions
        self.ipy_output.layout.visibility = "visible"
        self.ipy_output.layout.width = "100%"
        self.ipy_output.layout.min_width = "400px"
        self.ipy_output.layout.height = "400px"
        self.ipy_output.layout.min_height = "400px"
        self.ipy_output.layout.border = "1px solid #e2e8f0"

        # Step 2 — clear stale content without a visible flash
        self.ipy_output.clear_output(wait=True)

        # Step 3 — render into the live, visible container
        with self.ipy_output:
            from IPython.display import display as ipy_display

            ipy_display(widget)

    def _hide_ipy_output(self):
        """
        Collapse the ipywidgets.Output fallback panel and clear its content.
        """
        self.ipy_output.clear_output(wait=True)
        self.ipy_output.layout.visibility = "hidden"
        self.ipy_output.layout.width = "0px"
        self.ipy_output.layout.min_width = "0px"
        self.ipy_output.layout.height = "0px"
        self.ipy_output.layout.min_height = "0px"
        self.ipy_output.layout.border = "none"

    def _capture_and_display(self, callable_fn):
        """
        Run callable_fn(), capture output, push to traitlets.

        Routing logic
        -------------
        • Non-widget results → capture MIME → push to React GUI panel.
                               Collapse the ipywidgets.Output fallback.
        • Widget results     → expand Output panel BEFORE display(),
                               then route widget into it.
                               Clear the React GUI MIME panel.
        """
        try:
            parts, result = _capture_rich_output(callable_fn)

            self._add_log_entry(
                "info",
                f"[output] captured {len(parts)} MIME part(s): "
                + (", ".join(p["mime_type"] for p in parts) if parts else "none"),
            )

            if parts:
                self._set_mime_output(parts)
                self._hide_ipy_output()

            elif result is not None and _is_ipywidget(result):
                self.flow_widget.output_mime = "[]"
                self.flow_widget.output_data = ""
                self._show_widget_in_ipy_output(result)
                self._add_log_entry(
                    "info",
                    f"[output] widget ({type(result).__name__}) "
                    "displayed in ipywidgets.Output panel.",
                )

            else:
                self.flow_widget.output_mime = "[]"
                self.flow_widget.output_data = ""
                self._hide_ipy_output()
                self._add_log_entry(
                    "warning",
                    "[output] no MIME output captured — "
                    "the node may not have called display() or "
                    "returned a value with a repr.",
                )

        except Exception as e:
            msg = f"Output capture error: {e}"
            self._add_log_entry("error", msg)
            self._add_log_entry("error", traceback.format_exc()[:800])
            self._hide_ipy_output()
            self._set_mime_output(
                [
                    {
                        "mime_type": "text/plain",
                        "data": f"{msg}\n{traceback.format_exc()}",
                        "metadata": {"error": True},
                    }
                ]
            )

    # -----------------------------------------------------------------------
    # App state
    # -----------------------------------------------------------------------

    def _push_app_state(self):
        if self.main_widget is None:
            state = {
                "tabs": [{"id": self.tab_id, "label": self.graph.label}],
                "activeTabIndex": 0,
            }
        else:
            state = {
                "tabs": [
                    {"id": w.tab_id, "label": w.graph.label}
                    for w in self.main_widget.wf_widgets
                ],
                "activeTabIndex": self.main_widget.active_tab_index,
            }
        self.flow_widget.app_state = json.dumps(state)

    # -----------------------------------------------------------------------
    # Tree data
    # -----------------------------------------------------------------------

    def _refresh_tree_data(self):
        """Rebuild tree_data from filesystem. No print()."""
        workflow_tree: list = []
        node_tree: list = []

        wp = pathlib.Path(self.workflow_path)
        np_ = pathlib.Path(self.nodes_path)

        if not wp.exists():
            self._add_log_entry(
                "warning", f"[tree] workflow_path missing: {wp.resolve()}"
            )
        elif not wp.is_dir():
            self._add_log_entry(
                "warning", f"[tree] workflow_path not a dir: {wp.resolve()}"
            )
        else:
            if hasattr(backend_api, "get_file_tree"):
                try:
                    workflow_tree = backend_api.get_file_tree(
                        str(wp), extensions=[".json"]
                    )
                    self._add_log_entry(
                        "info", f"[tree] workflows: {len(workflow_tree)} items"
                    )
                except Exception as e:
                    self._add_log_entry("error", f"[tree] get_file_tree(workflow): {e}")
                    workflow_tree = self._manual_file_tree(wp, [".json"])
            else:
                self._add_log_entry(
                    "warning", "[tree] get_file_tree unavailable — using fallback"
                )
                workflow_tree = self._manual_file_tree(wp, [".json"])

        if not np_.exists():
            self._add_log_entry(
                "warning", f"[tree] nodes_path missing: {np_.resolve()}"
            )
        elif not np_.is_dir():
            self._add_log_entry(
                "warning", f"[tree] nodes_path not a dir: {np_.resolve()}"
            )
        else:
            if hasattr(backend_api, "get_file_tree"):
                try:
                    node_tree = backend_api.get_file_tree(str(np_), extensions=[".py"])
                    self._add_log_entry("info", f"[tree] nodes: {len(node_tree)} items")
                except Exception as e:
                    self._add_log_entry("error", f"[tree] get_file_tree(nodes): {e}")
                    node_tree = self._manual_file_tree(np_, [".py"])
            else:
                node_tree = self._manual_file_tree(np_, [".py"])

        combined = [
            {
                "name": "Workflows",
                "path": str(wp.resolve()),
                "type": "directory",
                "children": workflow_tree,
            },
            {
                "name": "Nodes",
                "path": str(np_.resolve()),
                "type": "directory",
                "children": node_tree,
            },
        ]
        self._add_log_entry(
            "info",
            f"[tree] combined: {len(workflow_tree)} workflows, "
            f"{len(node_tree)} nodes",
        )
        self.flow_widget.tree_data = json.dumps(combined)

    @staticmethod
    def _manual_file_tree(
        root: pathlib.Path,
        extensions: List[str],
        max_depth: int = 4,
        _depth: int = 0,
    ) -> list:
        if _depth > max_depth:
            return []
        items = []
        try:
            entries = sorted(root.iterdir(), key=lambda p: (p.is_file(), p.name))
        except PermissionError:
            return []
        for entry in entries:
            if entry.name.startswith((".", "__")):
                continue
            if entry.is_dir():
                children = PyironFlowWidget._manual_file_tree(
                    entry, extensions, max_depth, _depth + 1
                )
                if children:
                    items.append(
                        {
                            "name": entry.name,
                            "path": str(entry.resolve()),
                            "type": "directory",
                            "children": children,
                        }
                    )
            elif entry.is_file() and entry.suffix in extensions:
                # Skip files starting with "_" (e.g., __init__.py)
                if entry.stem.startswith("_"):
                    continue
                items.append(
                    {
                        "name": entry.stem,
                        "path": str(entry.resolve()),
                        "type": "file",
                    }
                )
        return items

    # -----------------------------------------------------------------------
    # Edge parsing
    # -----------------------------------------------------------------------

    def _parse_edge_string(self, s: str) -> Edge:
        src, tgt = s.split(">")
        src, src_h = src.split("/")
        tgt, tgt_h = tgt.split("/")
        return Edge(
            source=src.strip(),
            target=tgt.strip(),
            sourceHandle=src_h.strip(),
            targetHandle=tgt_h.strip(),
        )

    # -----------------------------------------------------------------------
    # Command dispatcher
    # -----------------------------------------------------------------------

    def dispatch_command(self, command: str, payload: str):
        """Route commands to handlers. No print()."""
        self._add_log_entry("info", f"[cmd] '{command}' | '{payload[:80]}'")

        try:
            if command == "refreshGraphView":
                self.update_gui()

            elif command == "saveFlow":
                self._cmd_save_flow()
            elif command == "restoreFlow":
                self._cmd_restore_flow()
            elif command == "loadWorkflow":
                self._cmd_load_workflow(payload)
            elif command == "loadWorkflowFile:":
                self._add_log_entry(
                    "info", f"[cmd] loadWorkflowFile: received: '{payload}'"
                )
                self._cmd_load_workflow(payload)
            elif command == "clearFlow":
                self._cmd_clear_flow()

            elif command == "saveWorkflowName":
                self.graph.label = payload
                self.main_widget._broadcast_app_state()
                self.update_gui()

            elif command == "renameNode":
                try:
                    d = json.loads(payload)
                    self.graph.rename_node(d["oldLabel"], d["newLabel"])
                    self.update_gui()
                except Exception as e:
                    self._add_log_entry("error", f"renameNode: {e}")

            elif command == "selected_nodes":
                self._selected_nodes = [
                    s.strip() for s in payload.split(",") if s.strip()
                ]

            elif command == "groupSelectedNodes":
                # Strip purely-visual proxy node ids (contain "::") before grouping.
                # These represent group boundary ports in the frontend and have no
                # corresponding Python Node object in the graph.
                real_nodes = [n for n in self._selected_nodes if "::" not in n]
                self._add_log_entry(
                    "info",
                    f"groupSelectedNodes: raw={self._selected_nodes} "
                    f"filtered={real_nodes}",
                )
                if real_nodes:
                    try:
                        self.graph.group_nodes(real_nodes)
                    except Exception as e:
                        self._add_log_entry("error", f"group_nodes failed: {e}")
                self.update_gui()

            elif command == "add_node":
                self.add_node(payload, payload)

            elif command == "get_module_functions":
                self._cmd_get_module_functions(payload)

            elif command == "add_edge":
                try:
                    self.graph.add_edge(self._parse_edge_string(payload))
                    self.update_gui()
                except Exception as e:
                    self._add_log_entry("error", f"add_edge: {e}")

            elif command == "delete_node":
                try:
                    # Proxy node ids (contain "::") are purely visual — ignore them.
                    if "::" in payload:
                        self._add_log_entry(
                            "info", f"delete_node: ignoring proxy node id '{payload}'"
                        )
                    else:
                        self.graph.remove_node(payload)
                        self.update_gui()
                except Exception as e:
                    self._add_log_entry("error", f"delete_node: {e}")

            elif command == "delete_edge":
                try:
                    self.graph.remove_edge(self._parse_edge_string(payload))
                    self.update_gui()
                except Exception as e:
                    self._add_log_entry("error", f"delete_edge: {e}")

            elif command == "change_node_value":
                try:
                    d = json.loads(payload)
                    self.graph.change_node_input(
                        node_label=d["label"],
                        input_port_label=d["handle"],
                        value=d["value"],
                    )
                except Exception as e:
                    self._add_log_entry("error", f"change_node_value: {e}")

            elif command == "convert_to_code":
                self._cmd_convert_to_code()

            elif command == "regenerate_code_with_options":
                self._cmd_regenerate_code_with_options(payload)

            elif command == "clearOutput":
                self.flow_widget.output_data = ""
                self.flow_widget.output_mime = "[]"
                self._hide_ipy_output()
            elif command == "clearLog":
                self.flow_widget.log_data = json.dumps([])
            elif command == "clearAI":
                self.flow_widget.ai_data = json.dumps([])

            elif command == "ai_send":
                self._cmd_ai_send(payload)

            elif command == "getSettings":
                self._cmd_get_settings()

            elif command == "updateSettings":
                self._cmd_update_settings(payload)

            else:
                # Check top-level nodes first, then search nested subgraphs
                # (needed for commands on child nodes of expanded groups)
                from core.graph_utils import _find_node_and_graph

                found_node, _ = _find_node_and_graph(self.graph, payload)
                if found_node is not None:
                    self._dispatch_node_command(command, payload)
                else:
                    self._add_log_entry(
                        "warning", f"Unhandled: '{command}' / '{payload[:60]}'"
                    )

        except Exception as e:
            self._add_log_entry("error", f"Command '{command}' failed: {e}")
            self._add_log_entry("error", traceback.format_exc()[:600])

    def _force_reload(self) -> bool | None:
        return getattr(self.main_widget, "force_module_reload", None)

    # -----------------------------------------------------------------------
    # Settings commands
    # -----------------------------------------------------------------------

    def _cmd_get_settings(self):
        """Send current settings to frontend."""
        if self.main_widget is None:
            self._add_log_entry("warning", "No main widget available for settings")
            return

        try:
            settings = self.main_widget.get_settings()
            settings_dict = settings.to_dict()
            self.flow_widget.settings_data = json.dumps(settings_dict)
            self._add_log_entry(
                "info",
                f"Settings retrieved: debug={settings.debug}, "
                f"force_module_reload={settings.force_module_reload}",
            )
        except Exception as e:
            self._add_log_entry("error", f"Failed to get settings: {e}")

    def _cmd_update_settings(self, payload: str):
        """Update settings from frontend."""
        if self.main_widget is None:
            self._add_log_entry("warning", "No main widget available for settings")
            return

        try:
            from .settings_manager import ControlSettings

            settings_dict = json.loads(payload)
            settings = ControlSettings.from_dict(settings_dict)
            self.main_widget.update_settings(settings)
            self._add_log_entry("info", "Settings updated successfully")
        except Exception as e:
            self._add_log_entry("error", f"Failed to update settings: {e}")
            self._add_log_entry("error", traceback.format_exc()[:600])

    # -----------------------------------------------------------------------
    # Helpers
    # -----------------------------------------------------------------------

    def _force_reload(self) -> bool | None:
        return getattr(self.main_widget, "force_module_reload", None)

    # -----------------------------------------------------------------------
    # Per-node commands
    # -----------------------------------------------------------------------

    def _dispatch_node_command(self, command: str, node_name: str):
        from core.graph_utils import _find_node_and_graph

        # Find the node at any nesting level (handles nested expanded groups)
        target_node, _ = _find_node_and_graph(self.graph, node_name)

        if target_node is None:
            self._add_log_entry(
                "error", f"_dispatch_node_command: node '{node_name}' not found"
            )
            return

        # Use target_node for state checks, but keep node_name as the string
        # label for commands that need it.
        node = self.graph.nodes.get(node_name) or target_node

        if command == "source":
            if isinstance(node, GroupNode):
                # Generate equivalent Python code for the group's subgraph
                try:
                    from core.graph_to_workflow import graph_to_workflow_code

                    code = graph_to_workflow_code(
                        node.subgraph,
                        workflow_name=node.label,
                    )
                    self._add_log_entry(
                        "info",
                        f"Generated source for GroupNode '{node.label}'."
                    )
                except Exception as e:
                    # Fallback: describe the group structure as a comment block
                    lines = [
                        f"# GroupNode: {node.label}",
                        "#",
                        "# Input ports:",
                    ]
                    for port_name, bp in getattr(
                        node, "_input_boundaries", {}
                    ).items():
                        lines.append(
                            f"#   {port_name}  →  "
                            f"{bp.internal_node_label}.{bp.internal_port_name}"
                        )
                    lines.append("#")
                    lines.append("# Output ports:")
                    for port_name, bp in getattr(
                        node, "_output_boundaries", {}
                    ).items():
                        lines.append(
                            f"#   {port_name}  ←  "
                            f"{bp.internal_node_label}.{bp.internal_port_name}"
                        )
                    lines.append("#")
                    lines.append("# Child nodes:")
                    for child_label, child_node in node.subgraph.nodes.items():
                        module_path = getattr(
                            child_node, "_module_path",
                            f"{child_node.__class__.__module__}."
                            f"{child_node.__class__.__name__}",
                        )
                        lines.append(f"#   {child_label}  ({module_path})")
                    lines.append("#")
                    lines.append("# Internal edges:")
                    for edge in node.subgraph.edges:
                        lines.append(
                            f"#   {edge.source}.{edge.sourceHandle}"
                            f"  →  {edge.target}.{edge.targetHandle}"
                        )
                    code = "\n".join(lines)
                    self._add_log_entry(
                        "warning",
                        f"graph_to_workflow_code failed for '{node.label}': {e}. "
                        "Showing structural description instead."
                    )
            else:
                code = f"# {node._module_path}\n{node._source}"

            highlighted = pygments.highlight(
                code,
                pygments.lexers.PythonLexer(),
                pygments.formatters.HtmlFormatter(
                    style="friendly",
                    noclasses=True,
                    prestyles=(
                        "margin:0;padding:10px;font-size:12px;"
                        "font-family:'JetBrains Mono','Fira Code',monospace;"
                        "border-radius:6px;overflow-x:auto;"
                    ),
                ),
            )
            self._set_mime_output(
                [{"mime_type": "text/html", "data": highlighted, "metadata": {}}]
            )
            self._hide_ipy_output()

        elif command == "run":
            self._add_log_entry("info", f"Running: {node.label}")
            try:
                out_dict = self.graph.pull_node(node.label)
                out = (
                    tuple(p for p in out_dict.values())
                    if len(out_dict) > 1
                    else list(out_dict.values())[0]
                )
                self._add_log_entry(
                    "info", f"'{node.label}' returned: {type(out).__name__}"
                )
                if _is_ipywidget(out):
                    self.flow_widget.output_mime = "[]"
                    self.flow_widget.output_data = ""
                    self._show_widget_in_ipy_output(out)
                    self._add_log_entry(
                        "info",
                        f"[output] widget ({type(out).__name__}) "
                        "displayed in ipywidgets.Output panel.",
                    )
                else:
                    self._capture_and_display(lambda: out)
                self._add_log_entry("info", f"'{node.label}' completed.")

            except Exception as e:
                tb = traceback.format_exc()
                msg = f"Error running '{node.label}': {type(e).__name__}: {e}"
                self._add_log_entry("error", msg)
                for line in tb.splitlines():
                    self._add_log_entry("error", line)
                self._hide_ipy_output()
                self._set_mime_output(
                    [
                        {
                            "mime_type": "text/plain",
                            "data": f"{msg}\n{tb}",
                            "metadata": {"error": True},
                        }
                    ]
                )

        elif command in ("expand", "collapse"):
            if target_node.expanded:
                self.graph.collapse(node_name)
            else:
                self.graph.expand(node_name)
            self.update_gui()

        elif command == "ungroup":
            self.graph.ungroup_node(node_name)
            self.update_gui()

    # -----------------------------------------------------------------------
    # Command implementations
    # -----------------------------------------------------------------------

    def _cmd_save_flow(self):
        p = pathlib.Path(self.workflow_path) / f"{self.graph.label}.json"
        try:
            self.graph.save(str(p))
            self._add_log_entry("info", f"Saved → {p}")
            self._refresh_tree_data()
        except Exception as e:
            self._add_log_entry("error", f"Save failed: {e}")

    def _cmd_restore_flow(self):
        p = pathlib.Path(self.workflow_path) / f"{self.graph.label}.json"
        if p.is_file():
            try:
                self.graph = Graph.load(
                    str(p), force_module_reload=self._force_reload()
                )
                self._add_log_entry("info", f"Restored ← {p}")
            except Exception as e:
                self._add_log_entry("error", f"Restore failed: {e}")
        else:
            self._add_log_entry("warning", f"No file at {p}")
        self.update_gui()

    def _cmd_load_workflow(self, filename: str):
        p = pathlib.Path(self.workflow_path) / filename
        self._add_log_entry("info", f"[load_workflow] Attempting to load: {p}")

        if not p.is_file():
            p = pathlib.Path(self.workflow_path) / f"{filename}.json"
            self._add_log_entry(
                "info", f"[load_workflow] Trying with .json extension: {p}"
            )

        if p.is_file():
            try:
                self.graph = Graph.load(
                    str(p), force_module_reload=self._force_reload()
                )
                self._add_log_entry(
                    "info", f"[load_workflow] Successfully loaded workflow: {p.name}"
                )
                self._add_log_entry(
                    "info",
                    f"[load_workflow] Graph contains {len(self.graph.nodes)} nodes and {len(self.graph.edges)} edges",
                )
                self.main_widget._broadcast_app_state()
            except Exception as e:
                self._add_log_entry(
                    "error", f"[load_workflow] Load failed for {p.name}: {e}"
                )
                self._add_log_entry("error", traceback.format_exc()[:600])
        else:
            self._add_log_entry("warning", f"[load_workflow] File not found: {p}")
        self.update_gui()

    def _cmd_clear_flow(self):
        self.graph = Graph(label=self.graph.label)
        self.main_widget._broadcast_app_state()
        self.update_gui()

    def _cmd_convert_to_code(self):
        try:
            from core.graph_to_workflow import graph_to_workflow_code

            code = graph_to_workflow_code(self.graph, workflow_name=self.graph.label)
            highlighted = pygments.highlight(
                code,
                pygments.lexers.PythonLexer(),
                pygments.formatters.HtmlFormatter(
                    style="friendly",
                    noclasses=True,
                    prestyles=(
                        "margin:0;padding:10px;font-size:12px;"
                        "font-family:'JetBrains Mono','Fira Code',monospace;"
                        "border-radius:6px;overflow-x:auto;"
                    ),
                ),
            )
            self._set_mime_output(
                [
                    {
                        "mime_type": "text/html",
                        "data": highlighted,
                        "metadata": {},
                    }
                ]
            )
            self._hide_ipy_output()
            self._add_log_entry("info", "Converted to Python code.")
        except Exception as e:
            self._add_log_entry("error", f"convert_to_code: {e}")

    def _cmd_regenerate_code_with_options(self, payload: str):
        """Regenerate code with custom group_style and inline_local_nodes options."""
        try:
            from core.graph_to_workflow import graph_to_workflow_code

            # Parse the options from payload
            options = json.loads(payload)
            group_style = options.get("groupStyle", "decorator")
            inline_local_nodes = options.get("inlineLocalNodes", True)

            self._add_log_entry(
                "info",
                f"Regenerating code with group_style={group_style}, "
                f"inline_local_nodes={inline_local_nodes}",
            )

            code = graph_to_workflow_code(
                self.graph,
                workflow_name=self.graph.label,
                group_style=group_style,
                inline_local_nodes=inline_local_nodes,
            )
            highlighted = pygments.highlight(
                code,
                pygments.lexers.PythonLexer(),
                pygments.formatters.HtmlFormatter(
                    style="friendly",
                    noclasses=True,
                    prestyles=(
                        "margin:0;padding:10px;font-size:12px;"
                        "font-family:'JetBrains Mono','Fira Code',monospace;"
                        "border-radius:6px;overflow-x:auto;"
                    ),
                ),
            )
            self._set_mime_output(
                [
                    {
                        "mime_type": "text/html",
                        "data": highlighted,
                        "metadata": {},
                    }
                ]
            )
            self._hide_ipy_output()
            self._add_log_entry(
                "info",
                f"Code regenerated with group_style={group_style}, "
                f"inline_local_nodes={inline_local_nodes}",
            )
        except Exception as e:
            self._add_log_entry("error", f"regenerate_code_with_options: {e}")
            self._add_log_entry("error", traceback.format_exc()[:600])

    def _cmd_ai_send(self, message: str):
        try:
            mp = pathlib.Path(paths.AI_STORAGE) / "node_store.py"
            if mp.is_file():
                import importlib.util

                spec = importlib.util.spec_from_file_location("node_store_ai", mp)
                mod = importlib.util.module_from_spec(spec)
                sys.modules["node_store_ai"] = mod
                spec.loader.exec_module(mod)  # type: ignore
                handle = getattr(mod, "handle_ai_send")
            else:
                from pyiron_ai.node_store import handle_ai_send as handle
        except Exception:
            try:
                from pyiron_ai.node_store import handle_ai_send as handle
            except Exception as e:
                self._add_log_entry("error", f"AI handler not found: {e}")
                return

        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            handle(self)
        response = buf.getvalue()
        if response.strip():
            try:
                msgs = (
                    json.loads(self.flow_widget.ai_data)
                    if self.flow_widget.ai_data
                    else []
                )
                msgs.append(
                    {
                        "id": str(datetime.datetime.now().timestamp()),
                        "role": "assistant",
                        "content": response,
                        "timestamp": datetime.datetime.now().isoformat(),
                    }
                )
                self.flow_widget.ai_data = json.dumps(msgs)
            except Exception as e:
                self._add_log_entry("error", f"AI write: {e}")

    def _cmd_get_module_functions(self, module_path: str):
        """
        Parse a Python module and return its functions/classes.

        Parameters
        ----------
        module_path : str
            File path to the .py module
        """
        try:
            functions = backend_api.list_module_functions(module_path, self.nodes_path)

            # Check for errors
            has_error = any(f.get("error") for f in functions)

            if has_error:
                # Log errors
                for func in functions:
                    if func.get("error"):
                        self._add_log_entry(
                            "error",
                            f"Module parsing error in {module_path}: {func['error']}",
                        )

            # Convert functions to TreeNode format
            function_nodes = []
            for func in functions:
                if func.get("error"):
                    # Create an error node marker
                    function_nodes.append(
                        {
                            "name": func["name"],
                            "path": module_path,
                            "type": "function",
                            "nodeType": "error",
                            "error": func["error"],
                        }
                    )
                else:
                    # Create a function node
                    function_nodes.append(
                        {
                            "name": func["name"],
                            "path": module_path,
                            "type": "function",
                            "nodeType": func["type"],  # "function" or "class"
                            "importPath": func["import_path"],
                            "decorator": func["decorator"],
                        }
                    )

            # Update tree_data with the function list
            current_tree = (
                json.loads(self.flow_widget.tree_data)
                if self.flow_widget.tree_data
                else []
            )

            # Find and update the module node
            def update_module_with_functions(nodes):
                for node in nodes:
                    if node.get("path") == module_path and node.get("type") == "file":
                        node["functions"] = function_nodes
                        node["expanded"] = True
                        if has_error:
                            node["hasError"] = True
                            node["errorMessage"] = "See log for details"
                        return True
                    if "children" in node:
                        if update_module_with_functions(node["children"]):
                            return True
                return False

            if update_module_with_functions(current_tree):
                self.flow_widget.tree_data = json.dumps(current_tree)
                self._add_log_entry(
                    "info",
                    f"Loaded {len(function_nodes)} node(s) from {pathlib.Path(module_path).name}",
                )
            else:
                self._add_log_entry(
                    "warning", f"Could not find module node {module_path} in tree"
                )

        except Exception as e:
            self._add_log_entry(
                "error", f"Failed to get module functions for {module_path}: {e}"
            )
            self._add_log_entry("error", traceback.format_exc()[:600])

    # -----------------------------------------------------------------------
    # Helpers
    # -----------------------------------------------------------------------

    def _force_reload(self) -> bool | None:
        return getattr(self.main_widget, "force_module_reload", None)

    # -----------------------------------------------------------------------
    # GUI update
    # -----------------------------------------------------------------------

    def update_gui(self, export_data=True, sleep_time=0.2):
        data = {
            "nodes": _nodes_to_gui(self.graph),
            "edges": _edges_to_gui(
                self.graph,
                # _log=self._add_log_entry,   # ← uncomment to get debug info
            ),
            "date": str(self._counter),
        }
        self._counter += 1

        errors = validate_gui_consistency(self.graph)
        if errors:
            for err in errors:
                self._add_log_entry("warning", f"GUI: {err}")
            return data

        time.sleep(sleep_time)
        if export_data:
            self.flow_widget.mydata = json.dumps(data)
            self._push_app_state()
        return data

    def update_graph_view(self, sleep_time=0.2):
        if not hasattr(self, "_thread") or not self._thread.is_alive():
            self._thread = threading.Thread(
                target=self.update_gui,
                kwargs={"export_data": True, "sleep_time": sleep_time},
            )
            self._thread.start()

    # -----------------------------------------------------------------------
    # Add node
    # -----------------------------------------------------------------------

    def add_node(self, node_path: str, label: str):
        debug = getattr(self.main_widget, "debug", False)
        node = None

        # Handle format "import_path:label" from the new tree view
        if ":" in node_path:
            node_path, label = node_path.split(":", 1)

        try:
            node = get_node_from_path(
                node_path, log=None, graph=self.graph, debug=debug
            )
        except Exception:
            node = None

        if node is None:
            try:
                import importlib

                force = getattr(self.graph, "force_module_reload", False) or False
                if force and node_path in sys.modules:
                    module = importlib.reload(sys.modules[node_path])
                else:
                    module = importlib.import_module(node_path)
                candidate = getattr(module, label, None) or getattr(
                    module, label.capitalize(), None
                )
                if candidate is None:
                    raise ImportError(f"'{label}' not found in '{node_path}'")
                node = candidate() if isinstance(candidate, type) else candidate
            except Exception as e:
                self._add_log_entry("error", f"Failed to load node '{node_path}': {e}")
                return

        try:
            node.label = label
            self.graph.add_node(node)
            self._add_log_entry("info", f"Node '{label}' added.")
        except Exception as e:
            self._add_log_entry("error", f"Error adding node: {e}")
            return

        self.update_gui()
