# BSD 3-Clause License
#
# Copyright (c) 2025, Jörg Neugebauer
# All rights reserved.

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
from typing import Optional, Union, List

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
    _is_nglview_widget,
    _nglview_to_html,
    _capture_rich_output,
    _try_widget_repr,
)


#: Variable names ``workflow_code_to_graph`` looks for when extracting a graph.
_WORKFLOW_VARIABLE_NAMES = frozenset({"wf", "graph", "workflow", "g"})


def _looks_like_workflow_source(source: str) -> bool:
    """
    Return True if *source* binds a module-level ``wf``/``graph``/``workflow``/``g``.

    A cheap pre-check for ``backend_api.load_workflow``, which has to *exec* the
    file to find out.  Plain Python that merely happens to live in a ``.py``
    file — a from-scratch benchmark solution, say — is rejected here and shown
    as source instead of being executed.
    """
    import ast

    try:
        tree = ast.parse(source)
    except SyntaxError:
        return False
    for stmt in tree.body:
        targets = []
        if isinstance(stmt, ast.Assign):
            targets = stmt.targets
        elif isinstance(stmt, (ast.AnnAssign, ast.AugAssign)):
            targets = [stmt.target]
        for target in targets:
            if isinstance(target, ast.Name) and target.id in _WORKFLOW_VARIABLE_NAMES:
                return True
    return False


def _merge_graph_into_target(source: Graph, target: Graph) -> None:
    """Merge all nodes and edges from *source* into *target*.

    Nodes whose labels already exist in *target* are silently renamed by
    :meth:`Graph.add_node` (appends ``_1``, ``_2``, …).  Edges are
    translated to use the renamed labels so internal connectivity is
    preserved.
    """
    source_copy = source.copy()
    label_map: dict[str, str] = {}
    for old_label in list(source_copy.nodes.keys()):
        node = source_copy.nodes[old_label]
        target.add_node(node)
        label_map[old_label] = node.label

    for edge in source_copy.edges:
        new_src = label_map.get(edge.source, edge.source)
        new_tgt = label_map.get(edge.target, edge.target)
        try:
            target.add_edge(Edge(new_src, edge.sourceHandle, new_tgt, edge.targetHandle))
        except (ValueError, KeyError):
            pass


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
        extra_workflow_paths: Optional[List[str | pathlib.Path]] = None,
    ):
        gui_layout = GUILayout() if gui_layout is None else gui_layout

        self.main_widget = main_widget
        self.db = db
        self.workflow_path = workflow_path
        self.nodes_path = nodes_path
        self.extra_workflow_paths = [pathlib.Path(p) for p in (extra_workflow_paths or [])]
        self._loaded_from_path: Optional[pathlib.Path] = None
        self._counter = 0
        self._selected_nodes: List[str] = []
        self.tab_id = str(uuid.uuid4())
        if flow_widget is None:
            raise ValueError("flow_widget must be provided — pass the shared instance.")
        self.flow_widget = flow_widget

        if wf is None:
            self.graph = Graph("Workflow", db=db)
        elif isinstance(wf, Workflow):
            self.graph = wf._graph.copy()
        elif isinstance(wf, Graph):
            self.graph = wf.copy()
        elif isinstance(wf, str):
            self._cmd_load_workflow(wf)
        else:
            raise ValueError("wf must be a Workflow or Graph object")

        # Sync _db onto the graph.  Graph.copy() only preserves _db when the
        # source graph already had it; a plain user-created Workflow has _db=None
        # even when the caller passes db= here.  Always inject it explicitly.
        if hasattr(self, "graph"):
            self.graph._db = db

        # ----------------------------------------------------------------
        # ipywidgets.Output fallback panel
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
                        "Ask me anything about building or optimising "
                        "your workflows."
                    ),
                    "timestamp": datetime.datetime.now().isoformat(),
                }
            ]
        )
        self._log_diagnostics()
        self._attach_log_handler()
        self._refresh_tree_data()
        self._push_app_state()

    # -----------------------------------------------------------------------
    # Diagnostics
    # -----------------------------------------------------------------------

    def _attach_log_handler(self):
        """
        Attach a logging.Handler that routes WARNING+ records to the GUI
        log panel (log_data traitlet).

        Only attaches once per widget instance.
        """
        import logging

        if getattr(self, "_log_handler_attached", False):
            return

        widget_ref = self  # avoid circular reference via closure

        class _GUILogHandler(logging.Handler):
            def emit(self, record: logging.LogRecord):
                try:
                    level = record.levelname.lower()  # "warning", "error", etc.
                    msg = self.format(record)
                    widget_ref._add_log_entry(level, msg)
                except Exception:
                    pass  # never let the handler crash the node

        handler = _GUILogHandler(level=logging.WARNING)
        handler.setFormatter(logging.Formatter("%(name)s: %(message)s"))
        logging.getLogger().addHandler(handler)
        self._log_handler_attached = True
        self._gui_log_handler = handler  # keep reference to allow removal

    def _log_diagnostics(self):
        """Startup diagnostics → log_data traitlet only."""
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
            _e(
                "info",
                f"backend_api   : "
                f"{getattr(backend_api, '__file__', 'unknown')}",
            )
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
        """Append to log_data traitlet."""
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
            print(
                f"[PyironFlow log error] {e}: {message}",
                file=sys.stderr,
            )

    def _set_mime_output(self, parts: list):
        """
        Push MIME bundles to output_mime traitlet.

        A ``run_id`` timestamp is injected into the first part's metadata
        so that React's useEffect always sees a changed value even when
        two consecutive runs produce identical output.
        """
        import time as _time

        if parts:
            first = dict(parts[0])
            meta = dict(first.get("metadata") or {})
            meta["run_id"] = _time.time()
            first["metadata"] = meta
            parts = [first] + list(parts[1:])

        self.flow_widget.output_mime = json.dumps(parts)
        text_parts = [p["data"] for p in parts if p.get("mime_type") == "text/plain"]
        if text_parts:
            self.flow_widget.output_data = "\n".join(text_parts)

    def _show_widget_in_ipy_output(self, widget):
        """Display an interactive widget in the ipywidgets.Output panel."""
        self.ipy_output.layout.visibility = "visible"
        self.ipy_output.layout.width = "100%"
        self.ipy_output.layout.min_width = "400px"
        self.ipy_output.layout.height = "400px"
        self.ipy_output.layout.min_height = "400px"
        self.ipy_output.layout.border = "1px solid #e2e8f0"
        self.ipy_output.clear_output(wait=True)
        with self.ipy_output:
            from IPython.display import display as ipy_display

            ipy_display(widget)

    def _hide_ipy_output(self):
        """Collapse the ipywidgets.Output fallback panel."""
        self.ipy_output.clear_output(wait=True)
        self.ipy_output.layout.visibility = "hidden"
        self.ipy_output.layout.width = "0px"
        self.ipy_output.layout.min_width = "0px"
        self.ipy_output.layout.height = "0px"
        self.ipy_output.layout.min_height = "0px"
        self.ipy_output.layout.border = "none"

    def _capture_and_display(self, callable_fn):
        """Run callable_fn(), capture output, push to traitlets."""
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
                    "[output] no MIME output captured.",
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

    @staticmethod
    def _tag_workflow_nodes(nodes: list) -> None:
        """Recursively mark every file node in the Workflows tree as a workflow."""
        for node in nodes:
            if node.get("type") == "file":
                node["fileType"] = "workflow"
            elif node.get("type") == "directory":
                PyironFlowWidget._tag_workflow_nodes(node.get("children", []))

    def _refresh_tree_data(self):
        """Rebuild tree_data from filesystem."""
        workflow_tree: list = []
        node_tree: list = []

        _WORKFLOW_EXTS = [".json", ".py"]
        wp = pathlib.Path(self.workflow_path)
        np_ = pathlib.Path(self.nodes_path)

        if wp.exists() and wp.is_dir():
            if hasattr(backend_api, "get_file_tree"):
                try:
                    workflow_tree = backend_api.get_file_tree(
                        str(wp), extensions=_WORKFLOW_EXTS
                    )
                except Exception as e:
                    self._add_log_entry("error", f"[tree] get_file_tree(workflow): {e}")
                    workflow_tree = self._manual_file_tree(wp, _WORKFLOW_EXTS)
            else:
                workflow_tree = self._manual_file_tree(wp, _WORKFLOW_EXTS)
            self._tag_workflow_nodes(workflow_tree)
        else:
            self._add_log_entry(
                "warning",
                f"[tree] workflow_path missing: {wp.resolve()}",
            )

        if np_.exists() and np_.is_dir():
            if hasattr(backend_api, "get_file_tree"):
                try:
                    node_tree = backend_api.get_file_tree(str(np_), extensions=[".py"])
                except Exception as e:
                    self._add_log_entry("error", f"[tree] get_file_tree(nodes): {e}")
                    node_tree = self._manual_file_tree(np_, [".py"])
            else:
                node_tree = self._manual_file_tree(np_, [".py"])
        else:
            self._add_log_entry(
                "warning",
                f"[tree] nodes_path missing: {np_.resolve()}",
            )

        combined = [
            {
                "name": "Workflows",
                "path": str(wp.resolve()),
                "type": "directory",
                "children": workflow_tree,
            },
        ]

        for ep in self.extra_workflow_paths:
            if ep.exists() and ep.is_dir():
                if hasattr(backend_api, "get_file_tree"):
                    try:
                        extra_tree = backend_api.get_file_tree(
                            str(ep), extensions=_WORKFLOW_EXTS
                        )
                    except Exception as e:
                        self._add_log_entry(
                            "error", f"[tree] get_file_tree({ep.name}): {e}"
                        )
                        extra_tree = self._manual_file_tree(ep, _WORKFLOW_EXTS)
                else:
                    extra_tree = self._manual_file_tree(ep, _WORKFLOW_EXTS)
                self._tag_workflow_nodes(extra_tree)
                combined.append(
                    {
                        "name": ep.name,
                        "path": str(ep.resolve()),
                        "type": "directory",
                        "children": extra_tree,
                    }
                )
            else:
                self._add_log_entry(
                    "warning",
                    f"[tree] extra_workflow_path missing: {ep.resolve()}",
                )

        combined.append(
            {
                "name": "Nodes",
                "path": str(np_.resolve()),
                "type": "directory",
                "children": node_tree,
            }
        )
        self.flow_widget.tree_data = json.dumps(combined)

    def _reload_file_functions_in_tree(self, file_path: str):
        """
        After saving a node source file, immediately reload its function
        list and inject it into the current tree_data so the new node
        appears without requiring the user to click the file again.
        """
        try:
            target = str(pathlib.Path(file_path).resolve())
            nodes_root = pathlib.Path(self.nodes_path).resolve()

            try:
                rel = pathlib.Path(file_path).resolve().relative_to(nodes_root.parent)
                fqn = str(rel.with_suffix("")).replace("/", ".").replace("\\", ".")
            except ValueError:
                fqn = pathlib.Path(file_path).stem

            functions = backend_api.list_module_functions(file_path, self.nodes_path)

            function_nodes = []
            for f in functions:
                if f.get("error"):
                    continue
                raw_import = f.get("import_path", "")
                import_path = raw_import if raw_import else f"{fqn}.{f['name']}"
                function_nodes.append(
                    {
                        "name": f["name"],
                        "path": file_path,
                        "type": "function",
                        "nodeType": f.get("type", "function"),
                        "importPath": import_path,
                        "decorator": f.get("decorator", ""),
                    }
                )

            if not function_nodes:
                self._add_log_entry(
                    "warning",
                    f"_reload_file_functions_in_tree: no functions in "
                    f"'{pathlib.Path(file_path).name}'",
                )
                return

            current_tree = (
                json.loads(self.flow_widget.tree_data)
                if self.flow_widget.tree_data
                else []
            )

            def _inject(nodes) -> bool:
                for node in nodes:
                    node_resolved = str(pathlib.Path(node.get("path", "")).resolve())
                    if node_resolved == target and node.get("type") == "file":
                        node["functions"] = function_nodes
                        node["expanded"] = True
                        return True
                    if "children" in node and _inject(node["children"]):
                        return True
                return False

            found = _inject(current_tree)
            if not found:
                self._add_log_entry(
                    "warning",
                    f"_reload_file_functions_in_tree: "
                    f"'{file_path}' not found in tree",
                )

            self.flow_widget.tree_data = json.dumps(current_tree)
            self._add_log_entry(
                "info",
                f"Tree updated: {len(function_nodes)} function(s) in "
                f"{pathlib.Path(file_path).name}",
            )

        except Exception as e:
            self._add_log_entry(
                "warning",
                f"_reload_file_functions_in_tree: {e}",
            )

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
    # Database panel helpers
    # -----------------------------------------------------------------------

    def _push_db_data(
        self,
        qualname: str = "",
        module: str = "",
        user: str = "",
        has_output: bool = False,
        is_terminal: bool = False,
    ):
        """Fetch rows from self.db (with optional filters) and push to db_data traitlet."""
        if self.db is None:
            self.flow_widget.db_data = json.dumps({"status": "no_db", "rows": []})
            return
        try:
            import pandas as pd
            from sqlalchemy.orm import sessionmaker

            Session = sessionmaker(bind=self.db.engine)
            session = Session()
            df = pd.read_sql(session.query(self.db.table).statement, session.bind)
            session.close()

            if qualname:
                df = df[df["qualname"] == qualname]
            if module:
                df = df[df["module"] == module]
            if user:
                df = df[df["user"] == user]
            if has_output:
                df = df[df["output_path"].notna()]
            if is_terminal:
                df = df[df["is_terminal"] == True]

            rows = []
            for i, row in df.iterrows():
                h = str(row.get("hash", "") or "")
                st = row.get("start_time", None)
                rows.append(
                    {
                        "id": int(i),
                        "hash": h[:16] + ("..." if len(h) > 16 else ""),
                        "hash_full": h,
                        "qualname": str(row.get("qualname", "") or ""),
                        "module": str(row.get("module", "") or ""),
                        "version": str(row.get("version", "") or ""),
                        "user": str(row.get("user", "") or ""),
                        "start_time": st.isoformat() if hasattr(st, "isoformat") else str(st or ""),
                        "cpu_time": 0.0 if pd.isna(row.get("cpu_time")) else float(row.get("cpu_time")),
                        "has_output": bool(row.get("output_path")),
                        "is_terminal": bool(row.get("is_terminal", False)),
                    }
                )
            self.flow_widget.db_data = json.dumps({"status": "ok", "rows": rows})
        except Exception as e:
            self._add_log_entry("error", f"_push_db_data: {e}")
            self.flow_widget.db_data = json.dumps({"status": "no_db", "rows": []})

    def _cmd_db_open_workflow(self, node_index_str: str):
        """Restore the upstream workflow for the node at the given table index and open it in a new tab."""
        if self.db is None:
            self._add_log_entry("error", "db_open_workflow: no database connected.")
            return
        try:
            import pandas as pd
            from sqlalchemy.orm import sessionmaker
            import pyiron_database

            node_index = int(node_index_str)
            Session = sessionmaker(bind=self.db.engine)
            session = Session()
            df = pd.read_sql(session.query(self.db.table).statement, session.bind)
            session.close()

            if node_index >= len(df):
                self._add_log_entry(
                    "error",
                    f"db_open_workflow: index {node_index} out of range ({len(df)} rows).",
                )
                return

            node_hash = df["hash"].iloc[node_index]
            _, graph = pyiron_database.restore_node_from_database(
                db=self.db, node_hash=node_hash
            )
            if not graph.label:
                graph.label = f"Upstream_{node_index}"

            self._open_graph_in_new_tab(graph)
        except Exception as e:
            self._add_log_entry("error", f"db_open_workflow: {e}")

    def _open_graph_in_new_tab(self, graph, label: Optional[str] = None) -> None:
        """
        Add *graph* as a new canvas tab, or replace this widget's graph when
        there is no tabbed parent GUI.

        Shared by every "open a graph the user just produced" path: the
        database panel's upstream restore, a node that returns a Graph, and the
        results-table workflow links.  *label* names the tab when the graph
        itself carries no label, and is what the log line reports.
        """
        if label and not graph.label:
            graph.label = label

        if self.main_widget is None:
            self.graph = graph.copy()
            self.update_gui()
            return

        main_gui = self.main_widget
        main_gui.add_tab()
        main_gui.wf_widgets[-1].graph = graph.copy()
        main_gui.wf_widgets[-1].graph.force_module_reload = (
            main_gui.force_module_reload
        )
        main_gui.graph = main_gui.wf_widgets[-1].graph
        self.flow_widget.output_mime = "[]"
        self.flow_widget.output_data = ""
        self._hide_ipy_output()
        main_gui.wf_widgets[-1].update_gui(export_data=True, sleep_time=0)
        main_gui._broadcast_app_state()
        self._add_log_entry(
            "info", f"Graph added as new tab: {label or graph.label}"
        )

    def _cmd_open_workflow_file(self, path_str: str):
        """
        Open the ``.py`` file at *path_str* — as a new canvas tab when it builds
        a workflow, otherwise in the Output panel's source editor.

        Reached from a workflow link in a rendered DataFrame (see
        ``_dataframe_html_with_links`` in ``gui_utilities``), which is how the
        agentic benchmark's results table exposes the code its agents wrote.
        Generated code comes in both flavours: an aiflow ``workflow.py`` becomes
        a graph, a from-scratch ``solution.py`` only has source to show.
        """
        try:
            path = pathlib.Path(path_str.strip()).expanduser()
            try:
                path = path.resolve()
            except OSError:
                pass
            if not path.is_file() or path.suffix != ".py":
                self._add_log_entry(
                    "error", f"open_workflow_file: not a .py file: {path}"
                )
                return

            source = path.read_text(encoding="utf-8")
            if not _looks_like_workflow_source(source):
                self._add_log_entry(
                    "info",
                    f"open_workflow_file: {path.name} defines no workflow, "
                    "showing its source.",
                )
                self._show_file_source(path)
                return

            self._add_log_entry("info", f"open_workflow_file: loading {path.name} …")
            graph = backend_api.load_workflow(
                path, force_module_reload=self._force_reload()
            )
            graph._db = self.db
            if not graph.label:
                graph.label = path.parent.name
            self._open_graph_in_new_tab(graph)
        except Exception as e:
            self._add_log_entry("warning", f"open_workflow_file: {e}")
            try:
                self._show_file_source(pathlib.Path(path_str.strip()).expanduser())
            except Exception as inner:
                self._add_log_entry("error", f"open_workflow_file: {inner}")

    def _show_file_source(self, path: pathlib.Path) -> None:
        """Show the source of *path* in the Output panel's (locked) editor."""
        self._cmd_edit_module_file(json.dumps({"file_path": str(path)}))

    def _inject_remote_section(self, header_name: str, items: list) -> None:
        """
        Replace the top-level "🔍 Remote Results" section in ``tree_data``
        with one titled *header_name* and containing *items*.

        The section directory is tagged ``nodeType: "remote"`` so the React
        sidebar's search filter always keeps it — even when *items* is empty
        (error / no-match states) whose header would otherwise be dropped for
        not matching the query string.
        """
        remote_section = {
            "name": header_name,
            "path": "remote::results",
            "type": "directory",
            "nodeType": "remote",
            "children": items,
        }
        try:
            existing_tree = (
                json.loads(self.flow_widget.tree_data)
                if self.flow_widget.tree_data
                else []
            )
        except (json.JSONDecodeError, AttributeError):
            existing_tree = []

        # Remove any previously injected remote results section
        existing_tree = [
            node for node in existing_tree
            if node.get("path") != "remote::results"
        ]
        existing_tree.append(remote_section)
        self.flow_widget.tree_data = json.dumps(existing_tree)

    def _cmd_search_catalog(self, query: str) -> None:
        """
        Handle the ``search_catalog`` command sent from the React sidebar.

        Calls the Simulation Atlas catalog backend with *query*, maps the
        function-artifact results to tree-data dicts, and injects them as a
        top-level "🔍 Remote Results" section into ``tree_data``.

        The section is *always* injected so the outcome is visible in the
        sidebar: a warning header on network/HTTP failure or when the client
        is unavailable, a "no matches" header on an empty result set, and the
        ranked hits on success.  Details also go to the log.
        """
        try:
            from pyironflow import node_catalog_client
        except ImportError:
            self._add_log_entry(
                "error", "search_catalog: node_catalog_client not available."
            )
            self._inject_remote_section(
                "⚠ Remote Results — catalog client unavailable", []
            )
            return

        catalog_url = node_catalog_client.get_base_url() or "unknown source"

        try:
            artifacts = node_catalog_client.search(query)
        except node_catalog_client.CatalogError as exc:
            self._add_log_entry("error", f"search_catalog: catalog error: {exc}")
            self._inject_remote_section(
                f"⚠ Remote Results — search failed: {exc}", []
            )
            return

        # Map artifacts to the tree-data dict format understood by the JS TreeView
        remote_items = []
        for art in artifacts:
            if not art.python_import:
                continue
            name = art.name or art.python_import.rsplit(".", 1)[-1]
            item: dict = {
                "name": name,
                "path": f"remote::{art.artifact_id}",
                "type": "function",
                "nodeType": "remote",
                "importPath": art.python_import,
                "decorator": "as_function_node",
            }
            if getattr(art, "source", ""):
                item["source"] = art.source
            remote_items.append(item)

        if not remote_items:
            self._add_log_entry(
                "info", f"search_catalog: no results for '{query}'"
            )
            self._inject_remote_section(
                f"🔍 Remote Results — no matches for '{query}' ({catalog_url})",
                [],
            )
            return

        self._inject_remote_section(
            f"🔍 Remote Results ({catalog_url})", remote_items
        )
        self._add_log_entry(
            "info",
            f"search_catalog: {len(remote_items)} remote result(s) for '{query}'",
        )

    # -----------------------------------------------------------------------
    # Command dispatcher
    # -----------------------------------------------------------------------

    def dispatch_command(self, command: str, payload: str):
        """Route commands to handlers."""
        self._add_log_entry("info", f"[cmd] '{command}' | '{payload[:80]}'")

        try:
            if command == "refreshGraphView":
                self.update_gui()

            elif command == "refreshTree":
                self._refresh_tree_data()

            elif command == "saveFlow":
                self._cmd_save_flow()
            elif command == "restoreFlow":
                self._cmd_restore_flow()
            elif command == "loadWorkflow":
                self._cmd_load_workflow(payload)
            elif command == "loadWorkflowFile:":
                self._cmd_load_workflow(payload)
            elif command == "clearFlow":
                self._cmd_clear_flow()
            elif command == "saveWorkflowName":
                self.graph.label = payload
                self._add_log_entry("info", f"Workflow renamed to '{payload}'")
                if self.main_widget is not None:
                    self.main_widget._broadcast_app_state()
                else:
                    self._push_app_state()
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
                        self._add_log_entry("error", f"group_nodes: {e}")
                self.update_gui()

            elif command == "add_node":
                self.add_node(payload, payload)

            elif command.startswith("toggle_reserved_port:"):
                self._cmd_toggle_reserved_port(command, payload)

            elif command.startswith("add_portlist_port:"):
                self._cmd_add_portlist_port(command.split(":", 1)[1], payload)

            elif command.startswith("remove_portlist_port:"):
                self._cmd_remove_portlist_port(command.split(":", 1)[1], payload)

            elif command == "renamePort":
                # JSON, not the ":"-delimited scheme: both the old and the new
                # port name are user-supplied and may contain anything.
                try:
                    d = json.loads(payload)
                    self._cmd_rename_port(
                        d["label"], d["oldPort"], d["newPort"]
                    )
                except Exception as e:
                    self._add_log_entry("error", f"renamePort: {e}")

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
                    if "::" in payload:
                        self._add_log_entry(
                            "info",
                            f"delete_node: ignoring proxy id '{payload}'",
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

            elif command == "pasteNodes":
                self._cmd_paste_nodes(payload)

            elif command == "cutNodes":
                self._cmd_cut_nodes(payload)

            elif command == "copyNodes":
                self._cmd_copy_nodes(payload)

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

            # ── Code editor commands ──────────────────────────────────
            elif command == "applyWorkflowCode":
                self._cmd_apply_workflow_code(payload)

            elif command == "runWorkflowCode":
                self._cmd_run_workflow_code(payload)

            elif command == "validateCode":
                self._cmd_validate_code(payload)

            elif command == "dropNode":
                self._cmd_drop_node(payload)

            elif command == "showNodeError":
                self._cmd_show_node_error(payload)

            elif command == "saveNodeSource":
                self._cmd_save_node_source(payload)

            elif command == "newNodeTemplate":
                self._cmd_new_node_template(payload)

            elif command == "newNodeInFile":
                self._cmd_new_node_in_file(payload)

            elif command == "editModuleFile":
                self._cmd_edit_module_file(payload)

            elif command == "deleteNodeFromFile":
                self._cmd_delete_node_from_file(payload)

            elif command == "createNodeDirectory":
                self._cmd_create_node_directory(payload)

            elif command == "createNodeModule":
                self._cmd_create_node_module(payload)

            elif command == "deleteTreeItem":
                self._cmd_delete_tree_item(payload)

            elif command == "renameTreeItem":
                self._cmd_rename_tree_item(payload)

            elif command == "editNodeSource":
                if payload in self.graph.nodes:
                    self._dispatch_node_command("source", payload)
                else:
                    from core.graph_utils import _find_node_and_graph

                    found, _ = _find_node_and_graph(self.graph, payload)
                    if found:
                        self._dispatch_node_command("source", payload)
                    else:
                        self._add_log_entry(
                            "warning",
                            f"editNodeSource: '{payload}' not found",
                        )

            # ── Panel helpers ─────────────────────────────────────────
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

            elif command == "db_refresh":
                self._push_db_data()

            elif command == "db_filter":
                f = json.loads(payload)
                self._push_db_data(
                    qualname=f.get("qualname", ""),
                    module=f.get("module", ""),
                    user=f.get("user", ""),
                    has_output=bool(f.get("has_output", False)),
                    is_terminal=bool(f.get("is_terminal", False)),
                )

            elif command == "db_open_workflow":
                self._cmd_db_open_workflow(payload)

            elif command == "open_workflow_file":
                self._cmd_open_workflow_file(payload)

            elif command == "search_catalog":
                self._cmd_search_catalog(payload)

            else:
                from core.graph_utils import _find_node_and_graph

                found_node, _ = _find_node_and_graph(self.graph, payload)
                if found_node is not None:
                    self._dispatch_node_command(command, payload)
                else:
                    self._add_log_entry(
                        "warning",
                        f"Unhandled: '{command}' / '{payload[:60]}'",
                    )

        except Exception as e:
            self._add_log_entry("error", f"Command '{command}' failed: {e}")
            self._add_log_entry("error", traceback.format_exc()[:600])

    # -----------------------------------------------------------------------
    # Settings commands
    # -----------------------------------------------------------------------

    def _cmd_get_settings(self):
        if self.main_widget is None:
            return
        try:
            settings = self.main_widget.get_settings()
            self.flow_widget.settings_data = json.dumps(settings.to_dict())
        except Exception as e:
            self._add_log_entry("error", f"Failed to get settings: {e}")

    def _cmd_update_settings(self, payload: str):
        if self.main_widget is None:
            return
        try:
            from .settings_manager import ControlSettings

            settings = ControlSettings.from_dict(json.loads(payload))
            self.main_widget.update_settings(settings)
            self._cmd_get_settings()
        except Exception as e:
            self._add_log_entry("error", f"Failed to update settings: {e}")

    # -----------------------------------------------------------------------
    # Code editor command implementations
    # -----------------------------------------------------------------------

    def _cmd_apply_workflow_code(self, code: str):
        try:
            from core.workflow_to_graph import workflow_code_to_graph

            new_graph = workflow_code_to_graph(
                code,
                force_module_reload=self._force_reload(),
            )
            new_graph.label = self.graph.label
            self.graph = new_graph
            self.graph._db = self.db
            if self.main_widget is not None:
                self.main_widget.graph = new_graph
                self.main_widget._broadcast_app_state()

            self._add_log_entry("info", "Workflow code applied successfully.")
            self.flow_widget.output_mime = "[]"
            self.flow_widget.output_data = ""
            self.update_gui()

        except Exception as e:
            tb = traceback.format_exc()
            msg = f"applyWorkflowCode failed: {e}"
            self._add_log_entry("error", msg)
            self._set_mime_output(
                [
                    {
                        "mime_type": "text/plain",
                        "data": f"Parse error: {e}\n\n{tb}",
                        "metadata": {"error": True},
                    }
                ]
            )

    def _cmd_run_workflow_code(self, payload: str):
        try:
            opts = json.loads(payload)
            code = opts.get("code", "")
            mode = opts.get("mode", "graph")

            if not code.strip():
                self._add_log_entry("warning", "runWorkflowCode: empty code")
                return

            if mode == "graph":
                from core.workflow_to_graph import (
                    workflow_code_to_graph,
                    workflow_code_to_graph_and_run,
                )

                self.flow_widget.output_data = ""
                self.flow_widget.output_mime = "[]"
                self._hide_ipy_output()
                self._set_mime_output(
                    [
                        {
                            "mime_type": "text/html",
                            "data": (
                                '<div style="display: flex; align-items: center; gap: 10px;">'
                                "<style>@keyframes spin { 0% { transform: rotate(0deg); } 100% { transform: rotate(360deg); } }</style>"
                                '<svg width="24" height="24" viewBox="0 0 24 24" xmlns="http://www.w3.org/2000/svg" style="animation: spin 1s linear infinite;">'
                                '<circle cx="12" cy="12" r="10" stroke="#3b82f6" stroke-width="3" fill="none" stroke-dasharray="50 15"/>'
                                "</svg>"
                                "<span>Workflow executing...</span>"
                                "</div>"
                            ),
                            "metadata": {"running": True},
                        }
                    ]
                )

                start_time = time.time()

                try:
                    graph, run_result, stdout_output = workflow_code_to_graph_and_run(
                        code,
                        force_module_reload=self._force_reload(),
                    )
                except Exception as e:
                    tb = traceback.format_exc()
                    msg = f"Execution failed: {e}"
                    self._add_log_entry("error", msg)
                    self._set_mime_output(
                        [
                            {
                                "mime_type": "text/plain",
                                "data": f"{msg}\n\n{tb}",
                                "metadata": {"error": True},
                            }
                        ]
                    )
                    return

                execution_time = time.time() - start_time

                self._add_log_entry(
                    "info",
                    f"runWorkflowCode(graph): "
                    f"{len(graph.nodes)} nodes, "
                    f"result type={type(run_result).__name__}",
                )

                parts = []
                if stdout_output.strip():
                    parts.append(
                        {
                            "mime_type": "text/plain",
                            "data": stdout_output,
                            "metadata": {},
                        }
                    )

                if run_result is not None:
                    if _is_nglview_widget(run_result):
                        html, err = _nglview_to_html(run_result)
                        if html:
                            self._add_log_entry("info", "[nglview] HTML export succeeded, rendering in Output panel.")
                            if parts:
                                self._set_mime_output(parts)
                            self._set_mime_output(
                                [{"mime_type": "application/x-widget-html", "data": html, "metadata": {}}]
                            )
                            self._hide_ipy_output()
                            return
                        else:
                            self._add_log_entry("warning", f"[nglview] HTML export failed, falling back to ipy_output: {err}")
                            if parts:
                                self._set_mime_output(parts)
                            self._show_widget_in_ipy_output(run_result)
                            return
                    elif _is_ipywidget(run_result):
                        if parts:
                            self._set_mime_output(parts)
                        self._show_widget_in_ipy_output(run_result)
                        return
                    else:
                        result_parts, _ = _capture_rich_output(lambda: run_result)
                        parts.extend(result_parts)

                if parts:
                    exec_time_str = f"\n\n⏱️ Execution time: {execution_time:.2f}s"
                    if parts[-1].get("mime_type") == "text/plain":
                        parts[-1]["data"] += exec_time_str
                    else:
                        parts.append(
                            {
                                "mime_type": "text/plain",
                                "data": exec_time_str,
                                "metadata": {},
                            }
                        )
                    self._set_mime_output(parts)
                    self._hide_ipy_output()
                else:
                    self._set_mime_output(
                        [
                            {
                                "mime_type": "text/plain",
                                "data": (
                                    f"✓ Workflow '{graph.label}' executed.\n"
                                    f"  Nodes : {len(graph.nodes)}\n"
                                    f"  Edges : {len(graph.edges)}\n"
                                    f"  Result: {run_result!r}\n"
                                    f"⏱️ Execution time: {execution_time:.2f}s"
                                ),
                                "metadata": {},
                            }
                        ]
                    )
                    self._hide_ipy_output()

            else:  # script mode
                self.flow_widget.output_data = ""
                self.flow_widget.output_mime = "[]"
                self._hide_ipy_output()
                self._set_mime_output(
                    [
                        {
                            "mime_type": "text/html",
                            "data": (
                                '<div style="display: flex; align-items: center; gap: 10px;">'
                                "<style>@keyframes spin { 0% { transform: rotate(0deg); } 100% { transform: rotate(360deg); } }</style>"
                                '<svg width="24" height="24" viewBox="0 0 24 24" xmlns="http://www.w3.org/2000/svg" style="animation: spin 1s linear infinite;">'
                                '<circle cx="12" cy="12" r="10" stroke="#3b82f6" stroke-width="3" fill="none" stroke-dasharray="50 15"/>'
                                "</svg>"
                                "<span>Script executing...</span>"
                                "</div>"
                            ),
                            "metadata": {"running": True},
                        }
                    ]
                )

                start_time = time.time()

                namespace: dict = {}
                buf = io.StringIO()
                try:
                    with contextlib.redirect_stdout(buf):
                        exec(code, namespace)  # noqa: S102
                except Exception as e:
                    tb = traceback.format_exc()
                    msg = f"Script execution failed: {e}"
                    self._add_log_entry("error", msg)
                    self._set_mime_output(
                        [
                            {
                                "mime_type": "text/plain",
                                "data": f"{msg}\n\n{tb}",
                                "metadata": {"error": True},
                            }
                        ]
                    )
                    return

                execution_time = time.time() - start_time

                stdout_output = buf.getvalue()
                result = namespace.get("result") or namespace.get("out")

                parts = []
                if stdout_output.strip():
                    parts.append(
                        {
                            "mime_type": "text/plain",
                            "data": stdout_output,
                            "metadata": {},
                        }
                    )
                if result is not None:
                    if _is_nglview_widget(result):
                        html, err = _nglview_to_html(result)
                        if html:
                            self._add_log_entry("info", "[nglview] HTML export succeeded, rendering in Output panel.")
                            if parts:
                                self._set_mime_output(parts)
                            self._set_mime_output(
                                [{"mime_type": "application/x-widget-html", "data": html, "metadata": {}}]
                            )
                            self._hide_ipy_output()
                            return
                        else:
                            self._add_log_entry("warning", f"[nglview] HTML export failed, falling back to ipy_output: {err}")
                            if parts:
                                self._set_mime_output(parts)
                            self._show_widget_in_ipy_output(result)
                            return
                    elif _is_ipywidget(result):
                        if parts:
                            self._set_mime_output(parts)
                        self._show_widget_in_ipy_output(result)
                        return
                    result_parts, _ = _capture_rich_output(lambda: result)
                    parts.extend(result_parts)

                if parts:
                    exec_time_str = f"\n\n⏱️ Execution time: {execution_time:.2f}s"
                    if parts[-1].get("mime_type") == "text/plain":
                        parts[-1]["data"] += exec_time_str
                    else:
                        parts.append(
                            {
                                "mime_type": "text/plain",
                                "data": exec_time_str,
                                "metadata": {},
                            }
                        )
                    self._set_mime_output(parts)
                    self._hide_ipy_output()
                else:
                    self._set_mime_output(
                        [
                            {
                                "mime_type": "text/plain",
                                "data": (
                                    f"✓ Script executed. No output captured.\n"
                                    f"⏱️ Execution time: {execution_time:.2f}s"
                                ),
                                "metadata": {},
                            }
                        ]
                    )
                    self._hide_ipy_output()

        except Exception as e:
            tb = traceback.format_exc()
            msg = f"runWorkflowCode failed: {e}"
            self._add_log_entry("error", msg)
            self._hide_ipy_output()
            self._set_mime_output(
                [
                    {
                        "mime_type": "text/plain",
                        "data": f"{msg}\n\n{tb}",
                        "metadata": {"error": True},
                    }
                ]
            )

    def _cmd_validate_code(self, code: str):
        try:
            from core.workflow_to_graph import workflow_code_to_graph

            workflow_code_to_graph(code)
            result = {"valid": True, "error": None}
        except SyntaxError as e:
            result = {
                "valid": False,
                "error": f"SyntaxError on line {e.lineno}: {e.msg}",
                "lineno": e.lineno,
            }
        except Exception as e:
            result = {"valid": False, "error": str(e)}

        self.flow_widget.output_data = json.dumps({"validate_result": result})

    def _cmd_show_node_error(self, payload: str):
        try:
            opts = json.loads(payload)
            name = opts.get("name", "unknown")
            path = opts.get("path", "")
            error = opts.get("error", "Unknown error")

            msg = (
                f"Node: {name}\n"
                f"File: {path}\n"
                f"\nError:\n{error}\n"
                f"\nFix: Rename the parameter(s) listed above in your "
                f"function definition to avoid reserved names (label, name)."
            )

            self._set_mime_output(
                [
                    {
                        "mime_type": "text/plain",
                        "data": msg,
                        "metadata": {"error": True},
                    }
                ]
            )
            self._add_log_entry("info", f"showNodeError: {name} — {error}")
        except Exception as e:
            self._add_log_entry("error", f"showNodeError: {e}")

    def _cmd_save_node_source(self, payload: str):
        try:
            opts = json.loads(payload)
            code = opts["code"]
            file_path = pathlib.Path(opts["file_path"])
            node_name = opts.get("node_name", "")
            add_to_g = opts.get("add_to_graph", False)

            nodes_root = pathlib.Path(self.nodes_path).resolve()
            if not file_path.resolve().is_relative_to(nodes_root):
                self._add_log_entry(
                    "error", f"saveNodeSource: '{file_path}' is outside nodes_path"
                )
                return

            file_path.parent.mkdir(parents=True, exist_ok=True)
            file_path.write_text(code, encoding="utf-8")
            self._add_log_entry("info", f"saveNodeSource: written → {file_path}")

            try:
                rel = file_path.resolve().relative_to(nodes_root.parent)
                fqn = str(rel.with_suffix("")).replace("/", ".").replace("\\", ".")
            except ValueError:
                fqn = file_path.stem

            self._add_log_entry("info", f"saveNodeSource: fqn='{fqn}'")

            import importlib
            import importlib.util

            try:
                if fqn in sys.modules:
                    module = importlib.reload(sys.modules[fqn])
                    self._add_log_entry("info", f"saveNodeSource: reloaded '{fqn}'")
                else:
                    spec = importlib.util.spec_from_file_location(fqn, file_path)
                    if spec and spec.loader:
                        module = importlib.util.module_from_spec(spec)
                        sys.modules[fqn] = module
                        spec.loader.exec_module(module)
                        self._add_log_entry("info", f"saveNodeSource: loaded '{fqn}'")
                    else:
                        self._add_log_entry(
                            "warning",
                            "saveNodeSource: could not create module spec",
                        )
                        module = None

                if module is not None:
                    sys.modules[file_path.stem] = module

            except Exception as reload_err:
                self._add_log_entry(
                    "error",
                    f"saveNodeSource: hot-reload failed: {reload_err}",
                )

            if add_to_g and node_name:
                import_path = f"{fqn}.{node_name}"
                self._add_log_entry(
                    "info",
                    f"saveNodeSource: adding node '{import_path}'",
                )
                self.add_node(import_path, node_name)

            self._refresh_tree_data()
            self._reload_file_functions_in_tree(str(file_path))

        except Exception as e:
            self._add_log_entry("error", f"saveNodeSource: {e}")
            self._add_log_entry("error", traceback.format_exc()[:600])

    def _cmd_new_node_template(self, payload: str):
        try:
            opts = json.loads(payload) if payload.strip() else {}
            file_path = opts.get("file_path", "")

            template = (
                "from core import as_function_node\n"
                "\n"
                "\n"
                "@as_function_node\n"
                "def my_new_node(x: float, y: float) -> float:\n"
                '    """\n'
                "    Describe what this node does.\n"
                '    """\n'
                "    result = x + y\n"
                "    return result\n"
            )

            self._set_mime_output(
                [
                    {
                        "mime_type": "text/plain",
                        "data": template,
                        "metadata": {
                            "editor_mode": "node",
                            "file_path": file_path,
                            "locked_path": bool(file_path),
                        },
                    }
                ]
            )
        except Exception as e:
            self._add_log_entry("error", f"newNodeTemplate: {e}")

    def _cmd_new_node_in_file(self, payload: str):
        try:
            opts = json.loads(payload)
            file_path = opts.get("file_path", "")

            existing_code = ""
            if file_path and pathlib.Path(file_path).is_file():
                existing_code = pathlib.Path(file_path).read_text(encoding="utf-8")

            new_func_template = (
                "\n\n"
                "@as_function_node\n"
                "def my_new_node(x: float, y: float) -> float:\n"
                '    """\n'
                "    Describe what this node does.\n"
                '    """\n'
                "    result = x + y\n"
                "    return result\n"
            )

            if not existing_code.strip():
                full_code = "from core import as_function_node\n" + new_func_template
            elif "as_function_node" not in existing_code:
                full_code = (
                    existing_code.rstrip()
                    + "\nfrom core import as_function_node\n"
                    + new_func_template
                )
            else:
                full_code = existing_code.rstrip() + new_func_template

            self._set_mime_output(
                [
                    {
                        "mime_type": "text/plain",
                        "data": full_code,
                        "metadata": {
                            "editor_mode": "node",
                            "file_path": file_path,
                            "locked_path": True,
                        },
                    }
                ]
            )
            self._add_log_entry("info", f"newNodeInFile: {file_path}")
        except Exception as e:
            self._add_log_entry("error", f"newNodeInFile: {e}")

    def _cmd_edit_module_file(self, payload: str):
        try:
            opts = json.loads(payload)
            file_path = pathlib.Path(opts["file_path"])
            if not file_path.is_file():
                self._add_log_entry("error", f"editModuleFile: '{file_path}' not found")
                return
            code = file_path.read_text(encoding="utf-8")
            self._set_mime_output(
                [
                    {
                        "mime_type": "text/plain",
                        "data": code,
                        "metadata": {
                            "editor_mode": "node",
                            "file_path": str(file_path),
                            "locked_path": True,
                        },
                    }
                ]
            )
            self._add_log_entry("info", f"editModuleFile: {file_path.name}")
        except Exception as e:
            self._add_log_entry("error", f"editModuleFile: {e}")

    def _cmd_delete_node_from_file(self, payload: str):
        import ast

        try:
            opts = json.loads(payload)
            file_path = pathlib.Path(opts["file_path"])
            node_name = opts["node_name"]

            nodes_root = pathlib.Path(self.nodes_path).resolve()
            if not file_path.resolve().is_relative_to(nodes_root):
                self._add_log_entry(
                    "error",
                    f"deleteNodeFromFile: '{file_path}' is outside nodes_path",
                )
                return

            if not file_path.is_file():
                self._add_log_entry(
                    "error",
                    f"deleteNodeFromFile: '{file_path}' not found",
                )
                return

            source_code = file_path.read_text(encoding="utf-8")
            source_lines = source_code.splitlines(keepends=True)

            try:
                tree = ast.parse(source_code)
            except SyntaxError as e:
                self._add_log_entry(
                    "error",
                    f"deleteNodeFromFile: syntax error in '{file_path.name}': {e}",
                )
                return

            target_node = None
            for ast_node in ast.walk(tree):
                if (
                    isinstance(ast_node, (ast.FunctionDef, ast.AsyncFunctionDef))
                    and ast_node.name == node_name
                ):
                    target_node = ast_node
                    break

            if target_node is None:
                self._add_log_entry(
                    "error",
                    f"deleteNodeFromFile: function '{node_name}' not found "
                    f"in '{file_path.name}'",
                )
                return

            if target_node.decorator_list:
                first_line = target_node.decorator_list[0].lineno
            else:
                first_line = target_node.lineno

            start_idx = first_line - 1

            while start_idx > 0 and source_lines[start_idx - 1].strip() == "":
                start_idx -= 1

            end_line = target_node.end_lineno
            end_idx = end_line

            new_lines = source_lines[:start_idx] + source_lines[end_idx:]
            new_source = "".join(new_lines)

            file_path.write_text(new_source, encoding="utf-8")
            self._add_log_entry(
                "info",
                f"deleteNodeFromFile: removed '{node_name}' from "
                f"'{file_path.name}' (lines {first_line}–{end_line})",
            )

            try:
                nodes_root = pathlib.Path(self.nodes_path).resolve()
                rel = file_path.resolve().relative_to(nodes_root.parent)
                fqn = str(rel.with_suffix("")).replace("/", ".").replace("\\", ".")
                import importlib

                if fqn in sys.modules:
                    importlib.reload(sys.modules[fqn])
                    self._add_log_entry(
                        "info",
                        f"deleteNodeFromFile: reloaded module '{fqn}'",
                    )
            except Exception as reload_err:
                self._add_log_entry(
                    "warning",
                    f"deleteNodeFromFile: reload failed (non-critical): "
                    f"{reload_err}",
                )

            self._refresh_tree_data()
            self._reload_file_functions_in_tree(str(file_path))

        except Exception as e:
            self._add_log_entry("error", f"deleteNodeFromFile: {e}")
            self._add_log_entry("error", traceback.format_exc()[:600])

    def _cmd_create_node_directory(self, payload: str):
        try:
            opts = json.loads(payload)
            parent = pathlib.Path(opts["parent_path"])
            name = opts["name"].strip()
            if not name:
                self._add_log_entry("warning", "createNodeDirectory: empty name")
                return
            new_dir = parent / name
            nodes_root = pathlib.Path(self.nodes_path).resolve()
            if not parent.resolve().is_relative_to(nodes_root):
                self._add_log_entry(
                    "error",
                    f"createNodeDirectory: '{parent}' is outside nodes_path",
                )
                return
            new_dir.mkdir(parents=True, exist_ok=True)
            init = new_dir / "__init__.py"
            if not init.exists():
                init.write_text(
                    f'"""\n{name} — node package.\n"""\n',
                    encoding="utf-8",
                )
            self._add_log_entry("info", f"Created directory: {new_dir}")
            self._refresh_tree_data()
        except Exception as e:
            self._add_log_entry("error", f"createNodeDirectory: {e}")

    def _cmd_create_node_module(self, payload: str):
        try:
            opts = json.loads(payload)
            dir_path = pathlib.Path(opts["dir_path"])
            name = opts["name"].strip().removesuffix(".py")
            nodes_root = pathlib.Path(self.nodes_path).resolve()
            if not dir_path.resolve().is_relative_to(nodes_root):
                self._add_log_entry(
                    "error",
                    f"createNodeModule: '{dir_path}' is outside nodes_path",
                )
                return
            file_path = dir_path / f"{name}.py"
            if file_path.exists():
                self._add_log_entry(
                    "warning",
                    f"createNodeModule: '{file_path.name}' already exists",
                )
                return
            file_path.write_text(
                f'"""\n{name} — node functions.\n"""\n'
                f"from core import as_function_node\n",
                encoding="utf-8",
            )
            self._add_log_entry("info", f"Created module: {file_path}")
            self._refresh_tree_data()
        except Exception as e:
            self._add_log_entry("error", f"createNodeModule: {e}")

    def _cmd_drop_node(self, payload: str):
        try:
            opts = json.loads(payload)
            import_path = opts.get("import_path", "")
            source = opts.get("source", "")
            name = opts.get("name", "")
            x = float(opts.get("x", 100))
            y = float(opts.get("y", 100))

            if not name or (not import_path and not source):
                self._add_log_entry(
                    "warning",
                    "dropNode: missing name or both import_path and source are empty",
                )
                return

            has_source = bool(source)
            has_import = bool(import_path)
            self._add_log_entry(
                "info",
                f"dropNode: '{name}' at ({x:.0f},{y:.0f})"
                f" [source={'yes' if has_source else 'no'}"
                f", import={'yes' if has_import else 'no'}]",
            )

            if not hasattr(self.graph, "_drop_positions"):
                self.graph._drop_positions = {}
            self.graph._drop_positions[name] = {"x": x, "y": y}

            # Check whether remote source execution is enabled before exec()ing
            # untrusted source code received over the network.
            allow_remote_exec = bool(
                getattr(self.main_widget, "allow_remote_source_exec", False)
            )

            # Try source-first when source is available and the user has
            # explicitly opted in to remote source execution.
            node_from_source = None
            src_err = None
            if source and allow_remote_exec:
                from core.node import create_node_from_source
                # `name` may arrive as a fully dotted path (e.g. some catalog
                # entries return "nodes.math.Adder" as-is); exec()'d source
                # only ever defines the bare identifier, so reduce to that.
                qualname = name.rsplit(".", 1)[-1]
                node_from_source, src_err = create_node_from_source(source, qualname)
                if node_from_source is not None:
                    self._add_log_entry("info", f"dropNode: '{name}' created from source")
                    node_from_source.label = qualname
                    self.graph.add_node(node_from_source)
                    self.update_gui()
                    return
                self._add_log_entry(
                    "warning",
                    f"dropNode: source exec failed for '{name}': {src_err}; "
                    f"falling back to import path",
                )
            elif source and not allow_remote_exec:
                self._add_log_entry(
                    "info",
                    f"dropNode: '{name}' has source but remote source execution is disabled "
                    f"(enable via Settings → allow_remote_source_exec); "
                    f"falling back to import path",
                )

            # Fallback: import-path-based creation via self.add_node
            if import_path:
                self.add_node(f"{import_path}:{name}", name)
                return

            # Both failed
            if source and not allow_remote_exec:
                raise RuntimeError(
                    f"Cannot create node '{name}': remote source execution is disabled. "
                    f"Enable 'allow_remote_source_exec' in Settings to use source-based "
                    f"node creation, or ensure an import path is available."
                )
            raise RuntimeError(
                f"Cannot create node '{name}': source exec failed ({src_err}) "
                f"and no import path was provided."
            )

        except Exception as e:
            self._add_log_entry("error", f"dropNode failed: {e}")
            self._add_log_entry("error", traceback.format_exc()[:400])
            self._set_mime_output(
                [
                    {
                        "mime_type": "text/plain",
                        "data": f"Cannot add node '{opts.get('name', '?')}'\n\n{e}",
                        "metadata": {"error": True},
                    }
                ]
            )

    def _clone_node_for_paste(self, node: Node) -> Node:
        """Duplicate ``node`` (type, function/state, and current port
        values) as a standalone ``Node`` not yet attached to any graph.

        GroupNode already has a correct deep-copy in ``GroupNode.copy()``;
        for plain nodes this mirrors ``Node.copy()`` but skips its graph
        duplication, since the caller (paste) adds the clone into the
        *existing* graph rather than a fresh one.
        """
        if isinstance(node, GroupNode):
            return node.copy(name=node.label)

        from core.ports import PortCollection

        cls = node.__class__
        clone = cls.__new__(cls)
        clone.label = node.label
        clone.parent = None
        clone._graph = None
        clone.expanded = getattr(node, "expanded", False)
        for attr in ("func", "state", "_module_path"):
            if hasattr(node, attr):
                setattr(clone, attr, getattr(node, attr))

        clone.inputs = PortCollection(clone)
        for name, port in node.inputs.ports.items():
            clone.inputs.add(
                name,
                port.type,
                port.default,
                port.value,
                has_explicit_default=port._has_explicit_default,
            )
            clone.inputs[name].ready = port.ready

        clone.outputs = PortCollection(clone)
        for name, port in node.outputs.ports.items():
            clone.outputs.add(
                name,
                port.type,
                port.default,
                port.default,
                has_explicit_default=port._has_explicit_default,
            )
            clone.outputs[name].ready = False

        return clone

    def _clipboard_owner(self):
        """The object that actually holds ``_clipboard_nodes`` /
        ``_clipboard_edges``.

        Each open tab is a separate ``PyironFlowWidget`` with its own
        ``graph``; storing the clipboard on ``self`` would make it
        invisible to a Paste issued after switching tabs. ``main_widget``
        (the shared ``PyironFlow`` coordinator) is common to every tab, so
        the clipboard lives there instead. Falls back to ``self`` when
        there is no ``main_widget`` (e.g. a widget built standalone in
        tests) — same fallback pattern already used for
        ``allow_remote_source_exec`` in ``_cmd_drop_node``.
        """
        owner = getattr(self, "main_widget", None) or self
        if not hasattr(owner, "_clipboard_nodes"):
            owner._clipboard_nodes = {}
        if not hasattr(owner, "_clipboard_edges"):
            owner._clipboard_edges = []
        return owner

    def _snapshot_to_clipboard(self, labels: set[str]) -> None:
        """Clone each node in *labels* into the shared clipboard now.

        Shared by Copy and Cut so a later Paste always materialises
        whatever the node looked like *at copy/cut time* — never a
        possibly-edited, possibly-not-yet-committed, or (across tabs)
        entirely different live value read at paste time.

        Edges purely between two of the snapshotted nodes are saved too
        (same rewiring the original pasteNodes did straight from
        ``self.graph.edges``), since a Cut's edges disappear once both
        endpoints are removed from the graph.
        """
        owner = self._clipboard_owner()
        owner._clipboard_edges = [
            e
            for e in owner._clipboard_edges
            if e.source not in labels and e.target not in labels
        ] + [
            Edge(e.source, e.sourceHandle, e.target, e.targetHandle)
            for e in self.graph.edges
            if e.source in labels and e.target in labels
        ]
        for label in labels:
            node = self.graph.nodes.get(label)
            if node is not None:
                owner._clipboard_nodes[label] = self._clone_node_for_paste(node)

    def _cmd_copy_nodes(self, payload: str):
        """Snapshot the nodes named in ``payload`` (Ctrl/Cmd+C selection)
        into the shared clipboard. See ``_snapshot_to_clipboard``.
        """
        try:
            opts = json.loads(payload)
            labels = {
                item.get("id", "")
                for item in opts.get("nodes", [])
                if item.get("id") and "::" not in item["id"]
            }
            if labels:
                self._snapshot_to_clipboard(labels)
        except Exception as e:
            self._add_log_entry("error", f"copyNodes: {e}")

    def _cmd_cut_nodes(self, payload: str):
        """Snapshot the nodes named in ``payload`` (Ctrl/Cmd+X selection)
        into the shared clipboard, then remove them from the graph.
        """
        try:
            opts = json.loads(payload)
            cut_labels = {
                item.get("id", "")
                for item in opts.get("nodes", [])
                if item.get("id") and "::" not in item["id"]
            }
            if not cut_labels:
                return

            self._snapshot_to_clipboard(cut_labels)

            removed = []
            for label in cut_labels:
                if label not in self.graph.nodes:
                    continue
                try:
                    self.graph.remove_node(label)
                    removed.append(label)
                except Exception as e:
                    self._add_log_entry(
                        "warning", f"cutNodes: could not remove '{label}' ({e})"
                    )

            self._add_log_entry("info", f"cutNodes: removed {removed}")
            self.update_gui()
        except Exception as e:
            self._add_log_entry("error", f"cutNodes: {e}")
            self._add_log_entry("error", traceback.format_exc()[:400])

    def _cmd_paste_nodes(self, payload: str):
        """Clone the nodes named in ``payload`` from the shared clipboard
        (filled by a preceding Copy or Cut, possibly in a different tab)
        and add the copies to this graph, offset from their source
        position.

        Edges that ran purely between two copied nodes are re-created
        between their clones; edges to nodes outside the selection are not
        (a pasted node starts unconnected on that side, same as a fresh
        node dropped from the catalog).
        """
        try:
            opts = json.loads(payload)
            items = opts.get("nodes", [])
            if not items:
                return

            if not hasattr(self.graph, "_drop_positions"):
                self.graph._drop_positions = {}

            owner = self._clipboard_owner()

            label_map: dict[str, str] = {}
            for item in items:
                old_label = item.get("id", "")
                if not old_label or "::" in old_label:
                    continue
                source_node = owner._clipboard_nodes.get(old_label)
                if source_node is None:
                    continue

                clone = self._clone_node_for_paste(source_node)
                clone.label = old_label
                self.graph.add_node(clone)  # dedups the label if taken
                label_map[old_label] = clone.label

                x = float(item.get("x", 100)) + 60
                y = float(item.get("y", 100)) + 60
                self.graph._drop_positions[clone.label] = {"x": x, "y": y}

            for edge in owner._clipboard_edges:
                if edge.source in label_map and edge.target in label_map:
                    try:
                        self.graph.add_edge(
                            Edge(
                                label_map[edge.source],
                                edge.sourceHandle,
                                label_map[edge.target],
                                edge.targetHandle,
                            )
                        )
                    except Exception as e:
                        self._add_log_entry(
                            "warning", f"pasteNodes: edge skipped ({e})"
                        )

            self._add_log_entry(
                "info", f"pasteNodes: created {list(label_map.values())}"
            )
            self.update_gui()
        except Exception as e:
            self._add_log_entry("error", f"pasteNodes: {e}")
            self._add_log_entry("error", traceback.format_exc()[:400])

    def _cmd_delete_tree_item(self, payload: str):
        try:
            import shutil

            opts = json.loads(payload)
            path = pathlib.Path(opts["path"])
            nodes_root = pathlib.Path(self.nodes_path).resolve()
            if not path.resolve().is_relative_to(nodes_root):
                self._add_log_entry(
                    "error",
                    f"deleteTreeItem: '{path}' is outside nodes_path — refused",
                )
                return
            if path.is_dir():
                shutil.rmtree(path)
                self._add_log_entry("info", f"Deleted directory: {path.name}")
            elif path.is_file():
                path.unlink()
                self._add_log_entry("info", f"Deleted file: {path.name}")
            self._refresh_tree_data()
        except Exception as e:
            self._add_log_entry("error", f"deleteTreeItem: {e}")

    def _cmd_rename_tree_item(self, payload: str):
        try:
            opts = json.loads(payload)
            old_path = pathlib.Path(opts["old_path"])
            new_name = opts["new_name"].strip()
            nodes_root = pathlib.Path(self.nodes_path).resolve()
            if not old_path.resolve().is_relative_to(nodes_root):
                self._add_log_entry(
                    "error",
                    f"renameTreeItem: '{old_path}' is outside nodes_path",
                )
                return
            new_path = old_path.parent / new_name
            old_path.rename(new_path)
            self._add_log_entry("info", f"Renamed '{old_path.name}' → '{new_name}'")
            self._refresh_tree_data()
        except Exception as e:
            self._add_log_entry("error", f"renameTreeItem: {e}")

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

        target_node, _ = _find_node_and_graph(self.graph, node_name)

        if target_node is None:
            self._add_log_entry(
                "error",
                f"_dispatch_node_command: '{node_name}' not found",
            )
            return

        node = self.graph.nodes.get(node_name) or target_node

        if command == "source":
            if isinstance(node, GroupNode):
                try:
                    from core.graph_to_workflow import graph_to_workflow_code

                    code = graph_to_workflow_code(
                        node.subgraph, workflow_name=node.label
                    )
                    self._add_log_entry(
                        "info",
                        f"Generated source for GroupNode '{node.label}'.",
                    )
                except Exception as e:
                    lines = [f"# GroupNode: {node.label}", "#", "# Input ports:"]
                    for pn, bp in getattr(node, "_input_boundaries", {}).items():
                        lines.append(
                            f"#   {pn}  →  "
                            f"{bp.internal_node_label}.{bp.internal_port_name}"
                        )
                    lines += ["#", "# Output ports:"]
                    for pn, bp in getattr(node, "_output_boundaries", {}).items():
                        lines.append(
                            f"#   {pn}  ←  "
                            f"{bp.internal_node_label}.{bp.internal_port_name}"
                        )
                    lines += ["#", "# Child nodes:"]
                    for cl, cn in node.subgraph.nodes.items():
                        mp = getattr(
                            cn,
                            "_module_path",
                            f"{cn.__class__.__module__}.{cn.__class__.__name__}",
                        )
                        lines.append(f"#   {cl}  ({mp})")
                    lines += ["#", "# Internal edges:"]
                    for edge in node.subgraph.edges:
                        lines.append(
                            f"#   {edge.source}.{edge.sourceHandle}"
                            f"  →  {edge.target}.{edge.targetHandle}"
                        )
                    code = "\n".join(lines)
                    self._add_log_entry(
                        "warning",
                        f"graph_to_workflow_code failed for '{node.label}': {e}",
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
                        "font-family:'JetBrains Mono','Fira Code',"
                        "monospace;border-radius:6px;overflow-x:auto;"
                    ),
                ),
            )
            self._set_mime_output(
                [
                    {
                        "mime_type": "text/html",
                        "data": highlighted,
                        "metadata": {
                            "source_node": node_name,
                            "is_group": isinstance(node, GroupNode),
                            "module_path": getattr(node, "_module_path", ""),
                        },
                    }
                ]
            )
            self._hide_ipy_output()

        elif command == "run":
            self.flow_widget.output_data = ""
            self.flow_widget.output_mime = "[]"
            self._hide_ipy_output()
            self._set_mime_output(
                [
                    {
                        "mime_type": "text/html",
                        "data": (
                            f'<div style="display: flex; align-items: center; gap: 10px;">'
                            "<style>@keyframes spin { 0% { transform: rotate(0deg); } 100% { transform: rotate(360deg); } }</style>"
                            '<svg width="24" height="24" viewBox="0 0 24 24" xmlns="http://www.w3.org/2000/svg" style="animation: spin 1s linear infinite;">'
                            '<circle cx="12" cy="12" r="10" stroke="#3b82f6" stroke-width="3" fill="none" stroke-dasharray="50 15"/>'
                            "</svg>"
                            f"<span>Running node '{node.label}'...</span>"
                            "</div>"
                        ),
                        "metadata": {"running": True},
                    }
                ]
            )

            self._add_log_entry("info", f"Running: {node.label}")
            start_time = time.time()

            try:
                out_dict = self.graph.pull_node(node.label, logger=self._add_log_entry)
                out = (
                    tuple(p for p in out_dict.values())
                    if len(out_dict) > 1
                    else list(out_dict.values())[0]
                )

                execution_time = time.time() - start_time

                self._add_log_entry(
                    "info",
                    f"'{node.label}' returned: {type(out).__name__}",
                )

                if isinstance(out, Graph):
                    if self.main_widget:
                        main_gui = self.main_widget
                        target_workflow = getattr(out, "_target_workflow", None)

                        if target_workflow is not None:
                            # Find an existing tab whose graph label matches the
                            # requested workflow name and merge nodes into it.
                            target_idx = next(
                                (
                                    i
                                    for i, w in enumerate(main_gui.wf_widgets)
                                    if w.graph.label == target_workflow
                                ),
                                None,
                            )
                            if target_idx is not None:
                                target_widget = main_gui.wf_widgets[target_idx]
                                _merge_graph_into_target(out, target_widget.graph)
                                self.flow_widget.output_mime = "[]"
                                self.flow_widget.output_data = ""
                                self._hide_ipy_output()
                                target_widget.update_gui(export_data=True, sleep_time=0)
                                main_gui._broadcast_app_state()
                                self._add_log_entry(
                                    "info",
                                    f"Graph merged into existing tab: {target_workflow}",
                                )
                            else:
                                # No matching tab yet — create one with the given label.
                                self._open_graph_in_new_tab(
                                    out, label=target_workflow
                                )
                        else:
                            # Default: always open a fresh tab.
                            self._open_graph_in_new_tab(out)
                    else:
                        self.graph = out.copy()
                        self.update_gui()
                elif _is_nglview_widget(out):
                    self._add_log_entry("info", f"[nglview] detected {type(out).__name__}, exporting to HTML.")
                    html, err = _nglview_to_html(out)
                    if html:
                        self._add_log_entry("info", f"[nglview] HTML export succeeded ({len(html)} bytes), rendering in Output panel.")
                        self._set_mime_output(
                            [{"mime_type": "application/x-widget-html", "data": html, "metadata": {}}]
                        )
                        self._hide_ipy_output()
                    else:
                        self._add_log_entry("warning", f"[nglview] HTML export failed, falling back to ipy_output: {err}")
                        self.flow_widget.output_mime = "[]"
                        self.flow_widget.output_data = ""
                        self._show_widget_in_ipy_output(out)
                elif _is_ipywidget(out):
                    self.flow_widget.output_mime = "[]"
                    self.flow_widget.output_data = ""
                    self._show_widget_in_ipy_output(out)
                else:
                    self._capture_and_display(lambda: out)

                try:
                    current_output = (
                        json.loads(self.flow_widget.output_mime)
                        if self.flow_widget.output_mime
                        and self.flow_widget.output_mime != "[]"
                        else []
                    )
                    exec_time_str = f"\n\n⏱️ Execution time: {execution_time:.2f}s"
                    if (
                        current_output
                        and current_output[-1].get("mime_type") == "text/plain"
                    ):
                        current_output[-1]["data"] += exec_time_str
                    else:
                        current_output.append(
                            {
                                "mime_type": "text/plain",
                                "data": exec_time_str,
                                "metadata": {},
                            }
                        )
                    self._set_mime_output(current_output)
                except Exception:
                    self._add_log_entry(
                        "info", f"⏱️ Execution time: {execution_time:.2f}s"
                    )

                self._add_log_entry(
                    "info", f"'{node.label}' completed in {execution_time:.2f}s"
                )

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
    # Standard command implementations
    # -----------------------------------------------------------------------

    def _cmd_save_flow(self):
        # Default format: .py (human-readable workflow source code)
        if self._loaded_from_path is not None:
            p = self._loaded_from_path.parent / f"{self.graph.label}.py"
        else:
            p = pathlib.Path(self.workflow_path) / f"{self.graph.label}.py"
        try:
            self.graph.save_as_code(p)
            self._add_log_entry("info", f"Saved → {p}")
            self._refresh_tree_data()
        except Exception as e:
            self._add_log_entry("error", f"Save failed: {e}")

    def _cmd_restore_flow(self):
        # Look for .py first (default), fall back to legacy .json.
        # Search order: _loaded_from_path → workflow_path → extra_workflow_paths.
        label = self.graph.label
        candidate_dirs: list[pathlib.Path] = []
        if self._loaded_from_path is not None:
            candidate_dirs.append(self._loaded_from_path.parent)
        candidate_dirs.append(pathlib.Path(self.workflow_path))
        candidate_dirs.extend(self.extra_workflow_paths)

        p: Optional[pathlib.Path] = None
        for d in candidate_dirs:
            for ext in (".py", ".json"):
                candidate = d / f"{label}{ext}"
                if candidate.is_file():
                    p = candidate
                    break
            if p is not None:
                break

        if p is not None:
            try:
                self.graph = backend_api.load_workflow(p, force_module_reload=self._force_reload())
                self.graph._db = self.db
                self._loaded_from_path = p
                self._add_log_entry("info", f"Restored ← {p}")
            except Exception as e:
                self._add_log_entry("error", f"Restore failed: {e}")
        else:
            searched = ", ".join(str(d) for d in candidate_dirs)
            self._add_log_entry("warning", f"No file '{label}.py/.json' found in: {searched}")
        self.update_gui()

    def _cmd_load_workflow(self, filename: str):
        p = pathlib.Path(self.workflow_path) / filename
        if not p.is_file():
            # Try .py then .json when only the stem was supplied
            for ext in (".py", ".json"):
                candidate = pathlib.Path(self.workflow_path) / f"{filename}{ext}"
                if candidate.is_file():
                    p = candidate
                    break
        if p.is_file():
            try:
                self.graph = backend_api.load_workflow(p, force_module_reload=self._force_reload())
                self.graph._db = self.db
                self._loaded_from_path = p
                self._add_log_entry("info", f"[load] loaded: {p.name}")
                if self.main_widget:
                    self.main_widget._broadcast_app_state()
            except Exception as e:
                self._add_log_entry("error", f"[load] failed for {p.name}: {e}")
                self._add_log_entry("error", traceback.format_exc()[:600])
        else:
            self._add_log_entry("warning", f"[load] not found: {p}")
        self.update_gui()

    def _cmd_toggle_reserved_port(self, command: str, node_label: str):
        try:
            from core.node import RESERVED_PORTS
        except ImportError:
            RESERVED_PORTS = frozenset({"store", "executor", "debug"})

        port_name = command.split(":", 1)[1]
        if port_name not in RESERVED_PORTS:
            self._add_log_entry("warning", f"toggle_reserved_port: unknown port '{port_name}'")
            return
        node = self.graph.nodes.get(node_label)
        if node is None:
            self._add_log_entry("warning", f"toggle_reserved_port: node '{node_label}' not found")
            return

        if port_name in node.inputs.keys():
            del node.inputs.ports[port_name]
            self._add_log_entry("info", f"Removed reserved port '{port_name}' from '{node_label}'")
        else:
            _port_defaults = {
                "store": (bool, False),
                "executor": (object, None),
                "debug": (bool, False),
            }
            port_type, default = _port_defaults.get(port_name, (object, None))
            node.inputs.add(
                port_name,
                port_type=port_type,
                default=default,
                value=default,
                has_explicit_default=True,
            )
            self._add_log_entry("info", f"Added reserved port '{port_name}' to '{node_label}'")
        self.update_gui()

    # ------------------------------------------------------------------
    #  Dynamic (PortList) ports
    # ------------------------------------------------------------------

    def _resolve_node(self, node_label: str, what: str):
        """Locate *node_label* and the Graph that directly owns it.

        Uses ``_find_node_and_graph`` rather than ``self.graph.nodes.get`` so
        nodes inside (possibly nested) groups are reachable — the reserved-port
        handler uses the plain lookup and therefore silently fails for those.
        """
        from core.graph_utils import _find_node_and_graph

        node, host = _find_node_and_graph(self.graph, node_label)
        if node is None:
            self._add_log_entry("warning", f"{what}: node '{node_label}' not found")
        return node, host

    def _cmd_add_portlist_port(self, parent: str, node_label: str):
        node, host = self._resolve_node(node_label, "add_portlist_port")
        if node is None:
            return
        try:
            label = host.add_port_list_port(node_label, parent)
        except Exception as e:
            self._add_log_entry("error", f"add_portlist_port: {e}")
            return
        self._add_log_entry(
            "info", f"Added port '{label}' to '{node_label}.{parent}'"
        )
        self.update_gui()

    def _cmd_remove_portlist_port(self, child: str, node_label: str):
        node, host = self._resolve_node(node_label, "remove_portlist_port")
        if node is None:
            return
        try:
            # Routed through the Graph, not the PortCollection, so incoming
            # edges are deleted too — a raw del would leave them dangling and
            # validate_gui_consistency would then block every GUI update.
            host.remove_port_list_port(node_label, child)
        except Exception as e:
            self._add_log_entry("error", f"remove_portlist_port: {e}")
            return
        self._add_log_entry("info", f"Removed port '{child}' from '{node_label}'")
        self.update_gui()

    def _cmd_rename_port(self, node_label: str, old: str, new: str):
        node, host = self._resolve_node(node_label, "renamePort")
        if node is None:
            return
        if old == new:
            return
        try:
            host.rename_port(node_label, old, new)
        except Exception as e:
            self._add_log_entry("error", f"renamePort: {e}")
            return
        self._add_log_entry(
            "info", f"Renamed port '{node_label}.{old}' to '{new}'"
        )
        self.update_gui()

    def _cmd_clear_flow(self):
        self.graph = Graph(label=self.graph.label)
        self._loaded_from_path = None
        if self.main_widget:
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
                        "font-family:'JetBrains Mono','Fira Code',"
                        "monospace;border-radius:6px;overflow-x:auto;"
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
        try:
            from core.graph_to_workflow import graph_to_workflow_code

            options = json.loads(payload)
            group_style = options.get("groupStyle", "decorator")
            inline_local = options.get("inlineLocalNodes", True)

            code = graph_to_workflow_code(
                self.graph,
                workflow_name=self.graph.label,
                group_style=group_style,
                inline_local_nodes=inline_local,
            )
            highlighted = pygments.highlight(
                code,
                pygments.lexers.PythonLexer(),
                pygments.formatters.HtmlFormatter(
                    style="friendly",
                    noclasses=True,
                    prestyles=(
                        "margin:0;padding:10px;font-size:12px;"
                        "font-family:'JetBrains Mono','Fira Code',"
                        "monospace;border-radius:6px;overflow-x:auto;"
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
                f"Code regenerated: group_style={group_style}, "
                f"inline_local_nodes={inline_local}",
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
                spec.loader.exec_module(mod)
                handle = getattr(mod, "handle_ai_send")
            else:
                from pyiron_ai.node_store import handle_ai_send as handle
        except Exception:
            try:
                from pyiron_ai.node_store import handle_ai_send as handle
            except Exception as e:
                self._add_log_entry("error", f"AI handler not found: {e}")
                return

        handle(self, message)

    def _cmd_get_module_functions(self, module_path: str):
        try:
            functions = backend_api.list_module_functions(module_path, self.nodes_path)
            has_error = any(f.get("error") for f in functions)

            function_nodes = []
            for func in functions:
                if func.get("error"):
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
                    function_nodes.append(
                        {
                            "name": func["name"],
                            "path": module_path,
                            "type": "function",
                            "nodeType": func["type"],
                            "importPath": func["import_path"],
                            "decorator": func["decorator"],
                        }
                    )

            current_tree = (
                json.loads(self.flow_widget.tree_data)
                if self.flow_widget.tree_data
                else []
            )

            def _update(nodes):
                for node in nodes:
                    if node.get("path") == module_path and node.get("type") == "file":
                        node["functions"] = function_nodes
                        node["expanded"] = True
                        if has_error:
                            node["hasError"] = True
                        return True
                    if "children" in node:
                        if _update(node["children"]):
                            return True
                return False

            if _update(current_tree):
                self.flow_widget.tree_data = json.dumps(current_tree)
        except Exception as e:
            self._add_log_entry(
                "error",
                f"get_module_functions for {module_path}: {e}",
            )
            self._add_log_entry("error", traceback.format_exc()[:600])

    # -----------------------------------------------------------------------
    # GUI update
    # -----------------------------------------------------------------------

    def update_gui(self, export_data=True, sleep_time=0.2):
        data = {
            "nodes": _nodes_to_gui(self.graph),
            "edges": _edges_to_gui(self.graph),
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

        if ":" in node_path:
            node_path, label = node_path.split(":", 1)

        # Strategy 1: standard import via get_node_from_path
        try:
            node = get_node_from_path(
                node_path, log=None, graph=self.graph, debug=debug
            )
        except Exception:
            node = None

        # Strategy 2: look up in sys.modules
        if node is None:
            parts = node_path.rsplit(".", 1)
            if len(parts) == 2:
                module_name, func_name = parts
                module = sys.modules.get(module_name)
                if module is not None:
                    candidate = getattr(module, func_name, None)
                    if candidate is not None:
                        try:
                            node = candidate()
                            self._add_log_entry(
                                "info",
                                f"add_node: loaded '{func_name}' from "
                                f"sys.modules['{module_name}']",
                            )
                        except Exception as e:
                            msg = f"Cannot instantiate node '{func_name}': {e}"
                            self._add_log_entry("error", msg)
                            self._set_mime_output(
                                [
                                    {
                                        "mime_type": "text/plain",
                                        "data": msg,
                                        "metadata": {"error": True},
                                    }
                                ]
                            )
                            return

        # Strategy 3: importlib.import_module
        if node is None:
            try:
                import importlib

                force = getattr(self.graph, "force_module_reload", False) or False
                module_name, _, func_name = node_path.rpartition(".")
                if force and module_name in sys.modules:
                    module = importlib.reload(sys.modules[module_name])
                else:
                    module = importlib.import_module(module_name)
                candidate = getattr(module, func_name, None) or getattr(
                    module, func_name.capitalize(), None
                )
                if candidate is None:
                    raise ImportError(f"'{func_name}' not found in '{module_name}'")
                node = candidate() if isinstance(candidate, type) else candidate
            except Exception as e:
                msg = f"Failed to load node '{node_path}':\n{e}"
                self._add_log_entry("error", msg)
                self._set_mime_output(
                    [
                        {
                            "mime_type": "text/plain",
                            "data": msg,
                            "metadata": {"error": True},
                        }
                    ]
                )
                return

        if node is None:
            msg = f"Could not load node '{node_path}'"
            self._add_log_entry("error", msg)
            self._set_mime_output(
                [
                    {
                        "mime_type": "text/plain",
                        "data": msg,
                        "metadata": {"error": True},
                    }
                ]
            )
            return

        # GroupNode (includes factory-produced groups via WorkflowGroup alias):
        # already fully self-contained — register directly, preserving the
        # subgraph, boundary metadata, and ports that were built by the factory.
        if isinstance(node, GroupNode):
            try:
                unique_label = label
                counter = 1
                while unique_label in self.graph.nodes:
                    unique_label = f"{label}_{counter}"
                    counter += 1

                node.label = unique_label
                self.graph.nodes[unique_label] = node
                node._graph = self.graph
                for child in node.subgraph.nodes.values():
                    child.parent = unique_label

                self._add_log_entry("info", f"GroupNode '{unique_label}' added.")
                self.update_gui()
            except Exception as e:
                msg = f"Error adding GroupNode '{label}':\n{e}"
                self._add_log_entry("error", msg)
                self._set_mime_output(
                    [
                        {
                            "mime_type": "text/plain",
                            "data": msg,
                            "metadata": {"error": True},
                        }
                    ]
                )
            return

        # Standard Node
        try:
            node.label = label
            self.graph.add_node(node)
            self._add_log_entry("info", f"Node '{label}' added.")
        except Exception as e:
            msg = f"Error adding node '{label}':\n{e}"
            self._add_log_entry("error", msg)
            self._set_mime_output(
                [
                    {
                        "mime_type": "text/plain",
                        "data": msg,
                        "metadata": {"error": True},
                    }
                ]
            )
            return

        self.update_gui()
