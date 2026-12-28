# BSD 3-Clause License
#
# Copyright (c) 2025, Jörg Neugebauer
# All rights reserved.

from __future__ import annotations

import contextlib
import dataclasses
import datetime
import hashlib
import importlib
import io
import json
import logging
import pathlib
import sys
import threading
import time
import traceback
import uuid
from typing import TYPE_CHECKING, List

import ipywidgets as ipyw
import pygments
import pygments.formatters
import pygments.lexers

from aiflow.ai import settings as ai_settings
from aiflow.ai.host import find_workflow_file
from aiflow.core import (
    Edge,
    FunctionNode,
    Graph,
    GraphCancelled,
    GroupNode,
    Node,
    QueueJobFailed,
    Workflow,
    get_node_from_path,
    secrets,
)
from aiflow.core.identity import KeyPending, Keys
from aiflow.core.interaction import InteractionUnavailable, use_host
from aiflow.core.paths import expand_user_path
from aiflow.core.settings import storage_paths
from aiflow.discovery import (
    DiscoveryConfig,
    NodeDiscovery,
    NodeEntry,
    NodeLibrary,
    get_discovery,
)
from aiflow.discovery.library import is_node_module
from aiflow.gui.gui_config import GUILayout
from aiflow.gui.interaction_host import GuiInteractionHost
from aiflow.gui.reactflow import ReactFlowWidget

from .gui_utilities import (
    _capture_rich_output,
    _edges_to_gui,
    _is_ipywidget,
    _is_nglview_widget,
    _nglview_to_html,
    _nodes_to_gui,
    _run_on_main_thread,
    _try_widget_repr,
    get_file_tree,
    kernel_thread,
    validate_gui_consistency,
)

if TYPE_CHECKING:
    from .gui import PyironFlow


#: Variable names that mark a ``.py`` file as a workflow before it is run.
_WORKFLOW_VARIABLE_NAMES = frozenset({"wf", "graph", "workflow", "g"})

#: Human-readable names for the credential slots, for status messages.
_SLOT_LABELS = {
    "openai_api_key": "OpenAI-compatible API key",
    "anthropic_api_key": "Anthropic API key",
    "db_password": "Database password",
}

#: The secrets the frontend may name, mapped to the slots their owners declare.
#: A command handler looks the name up here instead of trusting it as a keyring
#: service.
_SECRET_SLOTS = {
    "openai_api_key": ai_settings.OPENAI_API_KEY,
    "anthropic_api_key": ai_settings.ANTHROPIC_API_KEY,
}

#: The database password is addressed like a credential slot by the panel, but
#: it is not one of :data:`_SECRET_SLOTS`: its slot is keyed by the connection
#: identity, so the request has to carry the settings it belongs to.
_DB_PASSWORD_SLOT = "db_password"


def _slot_label(slot: str) -> str:
    return _SLOT_LABELS.get(slot, slot)


def _stored_verdict(where: str, what: str, env_hint: str) -> tuple[str, str]:
    """Turn :func:`aiflow.core.secrets.store`'s answer into ``(status, message)``.

    *what* names the secret ("the database password"), *env_hint* the variable
    that avoids the fallback entirely.  Where a secret ended up decides what
    protects it, so the panel says which of the three it was rather than a flat
    "saved": the keyring is encrypted, the config file is plain text behind file
    permissions, and the session is gone at the next kernel restart.
    """
    # Not str.capitalize(): it would lowercase the rest, turning
    # "OpenAI-compatible API key" into "Openai-compatible api key".
    titled = what[:1].upper() + what[1:]
    if where == "keyring":
        return "ok", f"{titled} stored in the system keyring."
    if where == "config":
        return (
            "warning",
            f"No keyring on this machine — {what} was written to "
            f"~/.pyiron_aiflow_config.json as plain text, readable only by you "
            f"(mode 0600). Set {env_hint} in the environment to avoid storing "
            f"it in a file.",
        )
    if where == "session":
        return (
            "warning",
            f"Neither a keyring nor the config file could be written — {what} "
            f"is kept for this session only and will be gone after a kernel "
            f"restart. Set {env_hint} in the environment to make it permanent.",
        )
    return (
        "error",
        f"{titled} could not be stored — set {env_hint} in the environment instead.",
    )


def _default_openai_base_url() -> str:
    """The endpoint aiflow.ai falls back to when nothing is configured."""
    try:
        from aiflow.ai.settings import DEFAULT_API_BASE

        return DEFAULT_API_BASE
    except Exception:
        return ""


def _load_workflow(path: pathlib.Path, force_module_reload: bool | None) -> Graph:
    """Load the graph stored in a workflow file, as code (``.py``) or JSON."""
    if path.suffix == ".py":
        return Graph.load_from_code(path, force_module_reload=force_module_reload)
    return Graph.load(str(path), force_module_reload=force_module_reload)


def _workflow_name_mismatch(path: pathlib.Path, graph: Graph) -> str | None:
    """Warning text when a ``.py`` workflow's name differs from its file name.

    A workflow saved as ``<name>.py`` is expected to be ``Workflow("<name>")``;
    otherwise it is saved and restored under a different name than the file the
    user sees.  ``None`` when they match, or for JSON files or unnamed graphs.
    """
    if path.suffix != ".py" or not graph.label or graph.label == path.stem:
        return None
    return (
        f"Workflow name '{graph.label}' does not match its file name "
        f"'{path.name}'; use Workflow(\"{path.stem}\") so both agree."
    )


def _looks_like_workflow_source(source: str) -> bool:
    """
    Return True if *source* binds a module-level ``wf``/``graph``/``workflow``/``g``.

    A cheap pre-check for ``_load_workflow``, which has to *exec* the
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
    :meth:`Graph.add_copy` (appends ``_1``, ``_2``, …), a local group
    factory named after its group with it.  Edges are
    translated to use the renamed labels so internal connectivity is
    preserved.
    """
    source_copy = source.copy()
    label_map: dict[str, str] = {}
    for old_label in list(source_copy.nodes.keys()):
        node = source_copy.nodes[old_label]
        target.add_copy(node)
        label_map[old_label] = node.label

    for edge in source_copy.edges:
        new_src = label_map.get(edge.source, edge.source)
        new_tgt = label_map.get(edge.target, edge.target)
        try:
            target.add_edge(
                Edge(new_src, edge.sourceHandle, new_tgt, edge.targetHandle)
            )
        except (ValueError, KeyError):
            pass


def _mime_parts_for_port(label: str, value) -> list:
    """Render one output port's *value* as MIME parts tagged with its port.

    Every part carries ``metadata["port"] = label`` so the Output panel can
    group a multi-output node's result into one tab per port.  The port is
    guaranteed at least one part — a port that rendered to nothing would
    otherwise lose its tab and with it the fact that the port exists.

    A value that is a live ipywidget renders as a static repr: only one
    widget can own the single ``ipy_output`` panel, so routing one port there
    would silently drop the others.
    """
    try:
        parts, result = _capture_rich_output(lambda: value)
    except Exception:
        parts, result = [], value

    if not parts:
        parts = _try_widget_repr(result)
    if not parts:
        try:
            text = repr(value)
        except Exception as e:  # a broken __repr__ must not lose the tab
            text = f"<unrepresentable {type(value).__name__}: {e}>"
        parts = [{"mime_type": "text/plain", "data": text, "metadata": {}}]

    tagged = []
    for part in parts:
        part = dict(part)
        meta = dict(part.get("metadata") or {})
        meta["port"] = label
        part["metadata"] = meta
        tagged.append(part)
    return tagged


#: Guards the lazy creation of a widget's command lock (see ``_cmd_lock``).
_CMD_LOCK_INIT = threading.Lock()
#: Guards every widget's record of its node-library index build.
_INDEX_LOCK = threading.Lock()

#: Traitlets whose content belongs to one tab rather than to the GUI as a
#: whole, with the value an untouched tab shows.
#:
#: Every tab writes into the *same* ``ReactFlowWidget`` — one widget is shared
#: by all of them, and switching tabs is nothing but re-pushing the new tab's
#: graph into it.  So a run left going in a background tab used to overwrite
#: the canvas in front of the user, clear its node badges, un-stick its
#: Run/Stop button the moment it finished, and interleave its log into one
#: belonging to a different workflow.
#:
#: These are therefore written through ``_push_tab_trait``, which records the
#: value on the widget and only touches the shared traitlet while that widget
#: is the tab being shown.  ``replay_tab_traits`` puts a tab's half of the
#: widget back on screen when it returns to the front.  ``app_state`` is
#: deliberately absent: it *describes* the set of tabs, so it belongs to all
#: of them (see ``_push_app_state``).
_TAB_TRAITS = {
    "mydata": "{}",
    "node_status": "{}",
    "run_state": "{}",
    "output_mime": "[]",
    "output_data": "",
    "log_data": "[]",
    "ai_data": "[]",
    "ai_state": "{}",
}

#: Commands refused while a node run is in flight.
#:
#: A run executes on a worker thread and mutates ``self.graph`` in place, so a
#: structural edit arriving from the IOLoop meanwhile would race it.  The
#: frontend greys these controls out; this set is the backstop for anything that
#: gets through anyway.  Read-only commands (tree refresh, settings, log and
#: output panels, database queries) are deliberately absent — keeping them
#: working is the whole reason the run moved off the IOLoop.
_RUN_BLOCKED_COMMANDS = frozenset(
    {
        "run",
        "expand",
        "collapse",
        "ungroup",
        "groupSelectedNodes",
        "add_node",
        "delete_node",
        "add_edge",
        "delete_edge",
        "change_node_value",
        "renameNode",
        "renamePort",
        "dropNode",
        "useNodeLocally",
        "loadWorkflow",
        "loadWorkflowFile:",
        "clearFlow",
        "restoreFlow",
        "applyWorkflowCode",
        "runWorkflowCode",
        # ``open_workflow_file`` is deliberately *not* here.  It is also how the
        # file links in a job report are opened, and the whole point of those is
        # to read ``log.lammps`` or ``error.out`` while the job is still out — a
        # modal submission keeps the run thread alive for the entire queue wait,
        # so blocking the command would make the links dead exactly when they
        # matter.  Its one unsafe half, loading a ``.py`` onto the canvas, guards
        # itself in ``_cmd_open_workflow_file``.
        "db_open_workflow",
        "db_add_as_group",
        "db_recover",
        # Reading a job report is harmless mid-run; clearing a cache entry the
        # running graph may be about to submit to is not.
        "db_retry",
        "db_collect_ready",
        "retry",
        "ai_send",
        "ai_request",
        "ai_apply_code",
        "toggle_isolate",
        "undo",
        "redo",
    }
)

#: Command *prefixes* refused while a run is in flight — the ``"cmd:arg"``
#: family, which carries its argument in the command string itself.
_RUN_BLOCKED_PREFIXES = (
    "toggle_reserved_port:",
    "add_portlist_port:",
    "remove_portlist_port:",
)


def _is_blocked_during_run(command: str) -> bool:
    """True if *command* must not run concurrently with a graph execution."""
    return command in _RUN_BLOCKED_COMMANDS or command.startswith(_RUN_BLOCKED_PREFIXES)


#: Commands recorded on the undo stack (see ``_cmd_undo``/``_cmd_redo``).
#:
#: Deliberately its own list rather than a reuse of ``_RUN_BLOCKED_COMMANDS``:
#: the two overlap heavily (both are "things that change ``self.graph``") but
#: not completely — "run" mutates node outputs, not graph structure, and
#: paying for a code-generation snapshot around every single node execution
#: would be wasteful; "ungroup" has no dedicated top-level command name (it
#: reaches ``_dispatch_node_command`` through the generic node-command
#: fallback) but is still worth capturing here. AI-assistant edits
#: (``ai_apply_code`` et al.) are deliberately left out for now — those land
#: on ``self.graph`` from a background thread via ``GraphToolContext`` rather
#: than through this dispatch path, so a before/after snapshot taken here
#: would not reliably bracket them.
_UNDOABLE_COMMANDS = frozenset(
    {
        "add_node",
        "delete_node",
        "add_edge",
        "delete_edge",
        "change_node_value",
        "renameNode",
        "renamePort",
        "dropNode",
        "useNodeLocally",
        "toggle_isolate",
        "groupSelectedNodes",
        "ungroup",
        "pasteNodes",
        "cutNodes",
        "loadWorkflow",
        "loadWorkflowFile:",
        "clearFlow",
        "restoreFlow",
        "applyWorkflowCode",
    }
)

#: Command *prefixes* recorded on the undo stack — the ``"cmd:arg"`` family.
_UNDOABLE_PREFIXES = (
    "toggle_reserved_port:",
    "add_portlist_port:",
    "remove_portlist_port:",
)


def _is_undoable_command(command: str) -> bool:
    """True if *command* is worth snapshotting for undo."""
    return command in _UNDOABLE_COMMANDS or command.startswith(_UNDOABLE_PREFIXES)


#: Ceiling on how many steps back undo/redo remembers, per tab. Each entry is
#: a full generated-code snapshot of the graph, so this bounds memory rather
#: than being a meaningful UX limit.
_MAX_UNDO_HISTORY = 100


def _fmt_node_list(labels: list[str]) -> str:
    """Human-readable summary of a node label list, e.g. for log messages.

    One label -> "node 'X'". Several -> "3 nodes: 'X', 'Y', 'Z'".
    """
    if len(labels) == 1:
        return f"node '{labels[0]}'"
    return f"{len(labels)} nodes: " + ", ".join(f"'{label}'" for label in labels)


#: Tool arguments that hold Python source rather than a plain value.
_CODE_ARGUMENTS = ("code", "source")

#: Ceiling on a chat message's code field.  Generous enough that no workflow
#: the assistant has produced comes close — the point is to bound the traitlet,
#: not to shorten the listing, and anything cut off says so.
_MAX_CHAT_CODE_CHARS = 200_000


def format_python(source: str) -> str:
    """Run *source* through black, or hand it back untouched.

    The assistant's output is only as readable as its formatting, and black is
    already how the code panel presents a workflow.  Broken code still has to
    reach the chat — that is exactly the code a user needs to look at — so a
    parse failure falls through to the original text rather than raising.
    """
    try:
        import black

        return black.format_str(source, mode=black.Mode())
    except Exception:
        return source


def _lift_code_out_of_tool_args(message: dict) -> dict:
    """Move a tool call's Python argument into the message's ``code`` field.

    ``apply_workflow_code`` carries a whole workflow in its arguments, and JSON
    renders it as one enormous line with every newline spelled out — unreadable
    exactly where it matters most.  Pulling it into its own field lets the panel
    draw it as a syntax-highlighted listing, and leaves the remaining arguments
    short enough to show in full.

    Mutates and returns *message*.
    """
    if isinstance(message.get("code"), str):
        # Already carried directly — it still wants formatting.
        message["code"] = format_python(message["code"])
        return message

    raw = message.get("toolArgs")
    if not isinstance(raw, str):
        return message
    try:
        args = json.loads(raw)
    except (json.JSONDecodeError, TypeError):
        return message
    if not isinstance(args, dict):
        return message

    for key in _CODE_ARGUMENTS:
        code = args.get(key)
        if isinstance(code, str) and code.strip():
            del args[key]
            if len(code) > _MAX_CHAT_CODE_CHARS:
                code = (
                    code[:_MAX_CHAT_CODE_CHARS]
                    + "\n# … truncated, the workflow was too long to show in full"
                )
            message["code"] = format_python(code)
            message["toolArgs"] = json.dumps(args)
            break
    return message


def _shown_result(graph, result: dict):
    """What the output panel shows of a run's ``{label: {port: value}}``.

    The widget (an nglview view, any ipywidget) that a node at the end of the
    graph produced, so a viewer workflow still shows its viewer; the last
    such node's, when there are several.  Otherwise the whole result.
    """
    sources = {edge.source for edge in graph.edges}
    for label in reversed([label for label in result if label not in sources]):
        for value in result[label].values():
            if _is_nglview_widget(value) or _is_ipywidget(value):
                return value
    return result


class _CannotAsk:
    """The host of a script run: it refuses, so that the node fails with a
    message instead of waiting for an answer that cannot arrive."""

    def ask(self, request):
        raise InteractionUnavailable(
            f"cannot ask {request.prompt!r} here: a script runs on the kernel's "
            f"own thread, where the answer could not be received. Use the Run "
            f"button in graph mode, or a node's own Run button."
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
        wf: Workflow | Graph | None = None,
        gui_layout: GUILayout | None = None,
        main_widget: PyironFlow | None = None,
        db=None,
        flow_widget: ReactFlowWidget | None = None,
        extra_workflow_paths: List[str | pathlib.Path] | None = None,
        node_store_path: str | None = None,
    ):
        gui_layout = GUILayout() if gui_layout is None else gui_layout

        self.main_widget = main_widget
        self.db = db
        self.workflow_path = workflow_path
        self.extra_workflow_paths = [
            pathlib.Path(p) for p in (extra_workflow_paths or [])
        ]
        #: Kept for callers that pass it; it no longer enables anything.  The
        #: remote catalog is switched on by a server in ``Settings → Node
        #: libraries`` — see
        #: ``_cmd_search_catalog``.
        self.node_store_path = node_store_path
        self._loaded_from_path: pathlib.Path | None = None
        #: Directory the next Save writes to, chosen from the root dropdown.
        #: Session-only on purpose: ``Settings → workflow_path`` stays the
        #: durable default, so picking a root here never edits the config file.
        self._save_root: pathlib.Path | None = None
        self._counter = 0
        self._selected_nodes: List[str] = []
        #: Copy/Cut clipboard when there is no ``main_widget`` to share it
        #: across tabs — see ``_clipboard_owner``.
        self._clipboard_nodes: dict[str, Node] = {}
        self._clipboard_edges: list[Edge] = []

        # --- Sidebar tree --------------------------------------------------
        # ``_tree_full`` is the tree as it exists; what the sidebar shows is
        # derived from it by ``_publish_tree``.  Keeping the two apart is what
        # lets a filter survive a save: before, every writer mutated the
        # published (possibly pruned) tree, so the next keystroke rebuilt it
        # from scratch and threw the mutation away.
        self._tree_full: list = []
        #: ``(query, case_sensitive)`` while filter mode is narrowing the tree.
        self._active_filter: tuple | None = None
        #: ``{resolved module path: [function dicts]}`` for the active filter.
        #: Kept beside the tree rather than written into it, so clearing the
        #: filter gives every module all of its nodes back.
        self._filter_matches: dict = {}
        #: The current search's entries of nodes not installed that "use
        #: locally" may write, by ``(server, atlas id, sha256 of source)``.
        self._offered: dict = {}
        #: The "Sim-Atlas Results" section appended in search mode.
        self._results_section: dict | None = None
        self.tab_id = str(uuid.uuid4())
        #: This tab's own value for every traitlet in ``_TAB_TRAITS``.  Written
        #: by ``_push_tab_trait`` whether or not the tab is in front; replayed
        #: into the shared widget by ``replay_tab_traits`` when it returns.
        self._tab_traits: dict = dict(_TAB_TRAITS)
        #: {node label: run status} — mirrored to the `node_status` traitlet.
        self._node_status: dict = {}

        # --- Node run ------------------------------------------------------
        # A run executes on its own thread so the kernel's IOLoop stays free to
        # receive the `stop` command that ends it.  Mirrors the AI fields below.
        self._run_thread: threading.Thread | None = None
        self._run_cancel: threading.Event | None = None
        #: ``(result, failure, cancelled, elapsed)`` of the last finished run, as
        #: ``_run_in_background`` handed it to its report.
        self._run_outcome: tuple | None = None
        self._run_label: str | None = None
        #: Label of the node executing right now — where Stop is offered.
        self._run_executing: str | None = None

        # --- AI assistant -------------------------------------------------
        self._ai_thread: threading.Thread | None = None
        self._ai_cancel: threading.Event | None = None
        #: The latest assistant run (an ``AssistantSession``), replaced only
        #: when the next one starts: its tools answer the chat's confirmations,
        #: and Stop releases them, whatever happened to the chat meanwhile.
        self._ai_session = None
        #: Conversation file this chat is being written to, once it has one.
        #: Allocated on the first autosave and kept until the chat is cleared,
        #: so every run of one session updates one file instead of piling up.
        self._ai_conversation: str | None = None
        #: True when a human chose ``_ai_conversation``, rather than autosave
        #: having made it up.  A name nobody chose can be tidied away when it
        #: is superseded; one the user typed is theirs to delete.
        self._ai_conversation_named: bool = False
        #: Scratch directory filed with the chat on screen: its latest run's,
        #: or the one a chat opened from the history ran in.
        self._ai_filed_session_dir: str | None = None
        if flow_widget is None:
            raise ValueError("flow_widget must be provided — pass the shared instance.")
        self.flow_widget = flow_widget

        if wf is None:
            self.graph = Graph("Workflow", store=db)
        elif isinstance(wf, Workflow):
            self.graph = wf.graph.copy()
        elif isinstance(wf, Graph):
            self.graph = wf.copy()
        elif isinstance(wf, str):
            self._cmd_load_workflow(wf)
        else:
            raise ValueError("wf must be a Workflow or Graph object")

        if hasattr(self, "graph"):
            self.graph.store = self._tab_store(self.graph.store)
            self._seed_recording(self.graph, main_widget)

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
    # Tab-local traitlets — see ``_TAB_TRAITS``
    # -----------------------------------------------------------------------

    @property
    def is_front(self) -> bool:
        """True when this tab is the one the shared widget is showing.

        ``main_widget is None`` is the single-widget shape — a notebook that
        built one ``PyironFlowWidget`` directly, and every test that does the
        same — where there is nothing to be behind, so the answer is yes and
        all the pushes below behave exactly as they did before tabs became
        independent.

        A widget whose tab has been closed is no longer in ``wf_widgets`` and
        so is never in front.  That is what makes a worker thread outliving
        its tab harmless: its ``finish()`` writes into a cache nobody reads.

        ``getattr`` throughout: widgets are also built with ``__new__`` and
        hand-injected attributes, the same reason ``_cmd_lock`` is lazy.
        """
        main = getattr(self, "main_widget", None)
        if main is None:
            return True
        widgets = getattr(main, "wf_widgets", None) or []
        index = getattr(main, "active_tab_index", 0)
        return 0 <= index < len(widgets) and widgets[index] is self

    def _front_widget(self) -> "PyironFlowWidget":
        """The widget of the tab being shown — ``self`` when there is no doubt.

        For the handful of messages that belong to whatever the user is
        looking at rather than to the tab that produced them.
        """
        if self.is_front:
            return self
        widgets = getattr(self.main_widget, "wf_widgets", None) or []
        index = getattr(self.main_widget, "active_tab_index", 0)
        return widgets[index] if 0 <= index < len(widgets) else self

    def _push_tab_trait(self, name: str, value: str) -> None:
        """Record *value* for this tab, and show it if this tab is in front."""
        self._tab_traits[name] = value
        if self.is_front:
            setattr(self.flow_widget, name, value)

    def _tab_trait(self, name: str) -> str:
        """This tab's value for *name*.

        Always read through here rather than off ``flow_widget``: a background
        tab's traitlet holds whatever the *front* tab put there, so reading it
        back — to append to a log, to merge into a run state — would graft one
        workflow's output onto another's.
        """
        return self._tab_traits.get(name, _TAB_TRAITS.get(name, ""))

    def replay_tab_traits(self) -> None:
        """Put this tab's half of the shared widget back on screen.

        Called when this tab becomes the front one.  Traitlets suppress a
        notification when the value is unchanged, which is exactly right here:
        unchanged means the frontend is already showing it.

        ``mydata`` is left out.  Every caller follows this with an
        ``update_gui``, which re-serialises the canvas from the live graph —
        authoritative where the cached copy may not be, since a run going on
        in the background changes node values without re-pushing.  Replaying
        it as well would also cost a second ELK layout and fitView on every
        tab switch, which is very much visible.
        """
        for name in _TAB_TRAITS:
            if name == "mydata":
                continue
            try:
                setattr(self.flow_widget, name, self._tab_trait(name))
            except Exception as e:  # pragma: no cover - traitlet rejection
                print(
                    f"[PyironFlow] replaying {name}: {e}",
                    file=sys.stderr,
                )

    # -----------------------------------------------------------------------
    # Initialisation
    # -----------------------------------------------------------------------

    def initialize(self):
        """Push all initial data to the frontend."""
        self._clear_output()
        self._push_tab_trait("log_data", json.dumps([]))
        self.flow_widget.settings_data = json.dumps({})
        self._push_tab_trait(
            "ai_data",
            json.dumps(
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
            ),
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

        The log is per tab, but a record arriving here has no tab: the handler
        sits on the root logger, and only the widget that got ``initialize()``
        ever installs one.  It therefore delivers to whichever tab is in front,
        which is the only one the user could read it in.  The cost is that a
        ``logger.warning`` raised by a run in a *background* tab lands in the
        front tab's log rather than its own — everything the run itself reports
        goes through ``_add_log_entry`` directly and stays where it belongs.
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
                    widget_ref._front_widget()._add_log_entry(level, msg)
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

        self._push_tab_trait("log_data", json.dumps(entries))

    # -----------------------------------------------------------------------
    # Log / output helpers
    # -----------------------------------------------------------------------

    def _add_log_entry(self, level: str, message: str):
        """Append to log_data traitlet."""
        try:
            existing = (
                json.loads(self._tab_trait("log_data"))
                if self._tab_trait("log_data")
                else []
            )
            existing.append(
                {
                    "timestamp": datetime.datetime.now().isoformat(),
                    "level": level,
                    "message": message,
                }
            )
            self._push_tab_trait("log_data", json.dumps(existing))
        except Exception as e:
            print(
                f"[PyironFlow log error] {e}: {message}",
                file=sys.stderr,
            )

    # -----------------------------------------------------------------------
    # Node run status
    # -----------------------------------------------------------------------

    def _push_node_status(self):
        """Mirror ``self._node_status`` to the frontend."""
        try:
            self._push_tab_trait("node_status", json.dumps(self._node_status))
        except Exception as e:
            self._add_log_entry("warning", f"push node_status: {e}")

    def _on_node_status(self, label: str, status: str):
        """``status_cb`` handed to the engine — called on every transition.

        Runs on the worker thread executing the graph.  Each assignment sends
        one comm message; ipykernel flushes IOPub from its own thread, so the
        canvas updates while the run is still in progress, exactly as
        ``_add_log_entry`` already does for the log panel.
        """
        if self._node_status.get(label) == status:
            return
        self._node_status[label] = status
        self._push_node_status()

        # Move the Stop button onto whatever is actually executing.  The node
        # whose Run button started the run is often just the far end of a chain
        # and may sit idle for the whole run, so offering Stop there — and only
        # there — points at the wrong node.  A GroupNode reports Running for
        # itself and again for each child, so the innermost node wins, which is
        # the one the user can see working.
        from aiflow.core.node import NodeStatus

        # SUBMITTED counts as executing: a node blocking on a cluster job is
        # precisely the one worth offering Stop on, and it never reports
        # Running again after the check-point.
        if status in (NodeStatus.RUNNING, NodeStatus.SUBMITTED) and getattr(
            self, "_run_thread", None
        ):
            was_queued = self._run_on_queue()
            self._run_executing = label
            self._push_run_state(executing=label)
            # The executing node decides whether this tab's run is queue-backed,
            # and that is what closing the tab asks about.  Only on a change:
            # app_state goes out to every tab, and this fires per transition.
            if self._run_on_queue() != was_queued:
                self._push_app_state()

    def _invalidate_node_status(self, label: str):
        """Reset the status of ``label`` and everything downstream to NotRun.

        Editing an input invalidates that node's result and every result
        computed from it; nodes upstream are unaffected and keep their badge.
        ``Node.last_run_status`` is reset alongside the mirror so that the next
        full ``mydata`` push agrees with what is already on the canvas.
        """
        from aiflow.core.node import NodeStatus

        try:
            stale = self.graph._collect_dependents(label)
        except Exception:
            stale = {label}

        changed = False
        for name in stale:
            node = self.graph.nodes.get(name)
            if node is not None and node.last_run_status != NodeStatus.NOT_RUN:
                node.last_run_status = NodeStatus.NOT_RUN
                changed = True
            if self._node_status.pop(name, None) is not None:
                changed = True
        if changed:
            self._push_node_status()

    def _sync_node_status(self):
        """Rebuild the status mirror from the graph and push it.

        Called whenever the whole graph is re-pushed (tab switch, reload,
        structural edit) so the incremental ``node_status`` channel and the
        ``status`` field inside ``mydata`` can never disagree.
        """
        from aiflow.core.node import NodeStatus

        self._mark_outstanding_submissions()
        self._node_status = {
            label: node.last_run_status
            for label, node in self.graph.nodes.items()
            if getattr(node, "last_run_status", NodeStatus.NOT_RUN)
            != NodeStatus.NOT_RUN
        }
        self._push_node_status()

    def _mark_outstanding_submissions(self):
        """Badge nodes whose queue job this session never collected.

        A node handed to a cluster executor is check-pointed in the database
        before it blocks.  If the kernel then died, the freshly loaded canvas
        knows nothing — yet the job may still be running, and its result may
        already be on disk.  Reading the check-point back turns that into a
        visible ``Submitted`` badge, so the work in the queue can be seen
        without running anything.

        Only nodes with an executor wired are considered: no other node can
        have an outstanding submission, and hashing the whole graph on every
        tab switch would not pay for itself.  Everything is best-effort — a
        status badge must never be able to break rendering a canvas.
        """
        if self.db is None:
            return
        try:
            from aiflow.core.node import NodeStatus

            # is_outstanding_submission, not is_checkpoint_row: the badge
            # claims there is a job in the queue, which is true only of the
            # node that was actually submitted.
            from aiflow.core.remote_cache import is_outstanding_submission

            keys = Keys()
            for node in self.graph.nodes.values():
                port = node.inputs.ports.get("executor")
                if port is None or not getattr(port, "connected", False):
                    continue
                if (
                    getattr(node, "last_run_status", NodeStatus.NOT_RUN)
                    != NodeStatus.NOT_RUN
                ):
                    # This session ran it; what it saw beats what the row says.
                    continue
                try:
                    node_hash = keys.of(node)
                    if is_outstanding_submission(self.db.read(node_hash)):
                        node.last_run_status = NodeStatus.SUBMITTED
                except Exception:
                    continue
        except Exception as e:
            self._add_log_entry("warning", f"outstanding submissions: {e}")

    def _tab_store(self, previous):
        """The store this tab's runs use: the GUI's database when there is
        one, else *previous*, the store of the graph the tab had (a workflow
        opened with its own store keeps it)."""
        return self.db if self.db is not None else previous

    def _widget_depends_on(self, label: str, port: str) -> bool:
        """Whether a widget of node *label* takes its limits from its port *port*."""
        node = self.graph.nodes.get(label)
        return node is not None and any(
            p.widget is not None and port in p.widget.references()
            for p in node.inputs.ports.values()
        )

    def _check_node_cache_after_input_change(self, label: str) -> None:
        """Badge a node WillLoadFromCache if its new hash is already stored.

        Called right after _invalidate_node_status so the badge can signal
        that the next run will be a cache hit rather than a fresh execution.
        Everything is best-effort — any exception is silently swallowed so
        the input-change path is never blocked.
        """
        from aiflow.core.node import NodeStatus
        from aiflow.core.result_store import resolve_store

        try:
            node = self.graph.nodes.get(label)
            if node is None:
                return

            # Only nodes with store=True can have persisted results.
            has_store_port = "store" in node.inputs.ports
            store_value = (
                getattr(node.inputs.store, "value", False) if has_store_port else False
            )
            if not (has_store_port and store_value):
                return

            # The store the tab's next run uses, asked with the run's key.
            if resolve_store(self.graph).exists(Keys().of(node)):
                node.last_run_status = NodeStatus.WILL_LOAD_FROM_CACHE
                self._node_status[label] = NodeStatus.WILL_LOAD_FROM_CACHE
                self._push_node_status()

        except KeyPending:
            # Downstream of a node that asks: its key needs the answer.
            pass
        except Exception as e:
            self._add_log_entry("warning", f"cache check after input change: {e}")

    # -----------------------------------------------------------------------
    # Run lifecycle
    # -----------------------------------------------------------------------

    @property
    def _run_active(self) -> bool:
        """True while a node run is executing on its worker thread.

        ``getattr``, not attribute access: widgets are also built with
        ``__new__`` and hand-injected attributes (several test modules do this
        to avoid the Jupyter stack) — the same reason ``_cmd_lock`` is lazy.
        """
        thread = getattr(self, "_run_thread", None)
        return thread is not None and thread.is_alive()

    def _run_on_queue(self) -> bool:
        """True when this tab's run is waiting on work handed to an executor.

        What makes closing the tab safe without asking: the local driver can be
        let go and the cluster job carries on, check-pointed in the database and
        recoverable from the database panel.  A run with no executor has nowhere
        to carry on, so ending the tab really does throw the work away — which
        is why the tab bar asks before closing that one.

        An ``executor`` port that is wired to an executor node — how the canvas
        does it, and the test ``_mark_outstanding_submissions`` already uses —
        or one carrying an executor set in code.  Not every node has the port;
        what counts is whether anything was put in it.

        Best-effort, like every other read of a graph a worker thread is busy
        mutating: this is read for a tab-bar label, which must never be able to
        raise.  Unsure means "not queued", so the close path asks rather than
        quietly detaching.
        """
        if not self._run_active:
            return False
        try:
            label = getattr(self, "_run_executing", None) or getattr(
                self, "_run_label", None
            )
            node = self.graph.nodes.get(label) if label else None
            if node is None:
                return False
            port = node.inputs.ports.get("executor")
            if port is None:
                return False
            if getattr(port, "connected", False):
                return True
            from aiflow.core.ports import NotData

            value = getattr(port, "value", None)
            # `NotData` is the sentinel string an untouched port carries, so
            # "has a value" is everything except it and None.  Compared as a
            # string rather than with `!=`, which on an arbitrary object is
            # whatever that object's `__ne__` decides to return.
            if value is None or (isinstance(value, str) and value == NotData):
                return False
            return True
        except Exception:
            return False

    def _push_run_state(self, **changes):
        """Merge *changes* into the ``run_state`` traitlet the toolbar reads.

        Mirrors :meth:`_push_ai_state`.  The frontend uses ``running`` to swap
        the running node's Run button for Stop and to grey out the others.
        """
        try:
            state = json.loads(self._tab_trait("run_state") or "{}")
        except json.JSONDecodeError:
            state = {}
        state.update(changes)
        try:
            self._push_tab_trait("run_state", json.dumps(state))
        except Exception as e:
            self._add_log_entry("warning", f"push run_state: {e}")

    def _cmd_answer_interaction(self, payload: str):
        """Hand the user's answer to the node that asked:
        ``{"id": ..., "value": ...}``."""
        try:
            data = json.loads(payload)
            ticket, value = data["id"], data["value"]
        except (json.JSONDecodeError, KeyError, TypeError):
            self._add_log_entry(
                "warning", f"answer_interaction: unreadable payload {payload[:80]}"
            )
            return
        host = getattr(self, "_interaction_host", None)
        if host is None or not host.answer(ticket, value):
            self._add_log_entry("warning", "answer_interaction: nobody is asking")

    def _cmd_stop_run(self, detach: bool = False):
        """Ask a running graph to stop at its next node boundary.

        Dispatched *before* ``_cmd_lock`` is taken — see
        :meth:`dispatch_command`.  ``run_state.running`` stays true until the
        worker's own ``finally`` clears it, so the button keeps reflecting a run
        that is genuinely still going.

        The ``stopping`` flag is pushed the moment the request lands, before
        anything has actually stopped.  Cancellation is cooperative, so a node
        already executing runs to completion — for a single long node that can
        be minutes, during which nothing else on the canvas changes.  Without
        this acknowledgement a working Stop button and one whose message never
        arrived look exactly the same.

        *detach* ends the local run but leaves work already submitted to a
        queue alone — see :func:`aiflow.core.cancellation.request_detach`.  It is for
        closing a tab, never for the Stop button: a user pressing Stop is
        saying they want the work to end, wherever it is running.
        """
        if not self._run_active or self._run_cancel is None:
            # Nothing to stop.  Re-push anyway: if the frontend somehow still
            # believes a run is in flight, this is what un-sticks its button.
            self._run_label = None
            self._run_executing = None
            self._push_run_state(
                running=False, node=None, executing=None, stopping=False
            )
            return

        from aiflow.core.cancellation import fork_unsafe_reason, request_detach

        executing = self._run_executing or self._run_label
        if detach:
            # No `stopping` push and no log line: the only caller is a tab
            # being closed, whose toolbar and log are both going away.  The
            # GUI reports the detach into the tab that survives.
            request_detach(self._run_cancel)
            self._run_cancel.set()
            return

        self._run_cancel.set()
        self._push_run_state(
            running=True,
            node=self._run_label,
            executing=self._run_executing,
            stopping=True,
        )

        node_obj = self.graph.nodes.get(executing) if executing else None
        # Only promise a kill when the node really is in a forked child: the
        # engine declines to fork when this kernel cannot do it safely, and the
        # node is then running here, uninterruptibly, like any other.
        if getattr(node_obj, "isolate", False) and fork_unsafe_reason() is None:
            self._add_log_entry(
                "info",
                f"Stop signal sent — killing forked worker for '{executing}'.",
            )
        else:
            self._add_log_entry(
                "info",
                f"Stopping '{self._run_label}' — waiting for the node currently "
                f"executing to finish. A single long-running node cannot be "
                f"interrupted part-way.",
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

        self._push_tab_trait("output_mime", json.dumps(parts))
        text_parts = [p["data"] for p in parts if p.get("mime_type") == "text/plain"]
        if text_parts:
            self._push_tab_trait("output_data", "\n".join(text_parts))

    def _clear_output(self) -> None:
        """Empty this tab's Output panel.

        The pair of pushes is one thought — "there is nothing to show here" —
        and it happens in a dozen places, so it gets a name.
        """
        self._push_tab_trait("output_mime", "[]")
        self._push_tab_trait("output_data", "")

    def _show_workflow_description(self):
        """Render wf.description as a markdown preview in the output panel."""
        description = getattr(self.graph, "description", "") or ""
        if not description.strip():
            return
        try:
            import markdown as _md

            body = _md.markdown(description, extensions=["fenced_code", "tables"])
        except Exception:
            body = f"<pre>{description}</pre>"
        html = (
            "<!DOCTYPE html><html><head><meta charset='utf-8'>"
            "<style>"
            "body{font-family:system-ui,sans-serif;padding:12px 16px;"
            "color:#1e293b;line-height:1.5;margin:0}"
            "h1,h2,h3{margin:0.6em 0 0.3em}"
            "p{margin:0.4em 0}"
            "code{background:#f1f5f9;padding:2px 5px;border-radius:3px;"
            "font-family:'JetBrains Mono','Fira Code',monospace;font-size:0.9em}"
            "pre{background:#f1f5f9;padding:10px 12px;border-radius:5px;"
            "overflow-x:auto;font-size:0.88em}"
            "pre code{background:none;padding:0}"
            "table{border-collapse:collapse;width:100%}"
            "th,td{border:1px solid #e2e8f0;padding:6px 10px;text-align:left}"
            "th{background:#f8fafc}"
            "</style></head>"
            f"<body>{body}</body></html>"
        )
        self._set_mime_output(
            [
                {
                    "mime_type": "application/x-widget-html",
                    "data": html,
                    "metadata": {"content_type": "description"},
                }
            ]
        )

    def _cmd_edit_workflow_description(self):
        """Send the current description text to the frontend for editing."""
        desc = getattr(self.graph, "description", "") or ""
        self._set_mime_output(
            [
                {
                    "mime_type": "text/plain",
                    "data": desc,
                    "metadata": {"content_type": "description_edit"},
                }
            ]
        )

    def _cmd_save_workflow_description(self, text: str):
        """Save description text received from the frontend editor."""
        self.graph.description = text
        self._show_workflow_description()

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
                self._clear_output()
                self._show_widget_in_ipy_output(result)
                self._add_log_entry(
                    "info",
                    f"[output] widget ({type(result).__name__}) "
                    "displayed in ipywidgets.Output panel.",
                )

            else:
                self._clear_output()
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

    # -- workflow roots ------------------------------------------------------

    def _workflow_roots(self) -> list[dict]:
        """The directories a workflow may be saved to or loaded from.

        Same set and same order as the top-level sections of the sidebar tree
        (see ``_refresh_tree_data``), so the Save dropdown and the tree agree
        on what "Workflows" and each extra root mean.
        """
        roots = [{"name": "Workflows", "path": str(self.workflow_path)}]
        roots += [{"name": p.name, "path": str(p)} for p in self.extra_workflow_paths]
        return roots

    def _allowed_workflow_roots(self) -> list[pathlib.Path]:
        """Resolved roots that workflow file operations may touch.

        Every create/rename/delete/save-target command checks against this, so
        a path arriving from the frontend can only ever land inside a directory
        the user configured.
        """
        roots = [pathlib.Path(self.workflow_path).resolve()]
        for p in self.extra_workflow_paths:
            try:
                roots.append(pathlib.Path(p).resolve())
            except OSError:
                continue
        return roots

    @staticmethod
    def _tab_entry(widget) -> dict:
        """One tab as the frontend needs it, including its storage state.

        ``recording`` is read off the graph rather than off the main widget's
        setting because the graph is what the graph engine actually consults,
        and it is per-graph: two tabs can differ.

        ``running``/``queued`` are what let the tab bar mark a workflow that is
        still going in a tab nobody is looking at, and what decides whether
        closing that tab asks first — see :meth:`_run_on_queue`.

        ``_run_label`` as well as ``_run_active``: the worker thread schedules
        its own last act on the main thread and is therefore still alive while
        that act runs, so the thread outlives the run by a hair.  The label is
        cleared in the same breath as ``run_state.running``, which is the
        moment the tab stops being busy.
        """
        return {
            "id": widget.tab_id,
            "label": widget.graph.label,
            "recording": widget.graph._recording_enabled is not False,
            "running": bool(widget._run_active and widget._run_label),
            "queued": bool(widget._run_on_queue()),
        }

    def _seed_recording(self, graph, main_widget=None) -> None:
        """Apply the configured default unless *graph* brought its own switch.

        A saved workflow records its storage switch (``wf.storage_enabled`` in
        the generated source, ``recording_enabled`` in legacy JSON), and a graph
        that carries one has to keep it — otherwise reopening a workflow saved
        with storage off silently turns it back on.  Nothing in ``core`` ever
        sets ``_recording_enabled``, so it being other than ``None`` is exactly
        the "a preference was stored" test.

        *main_widget* is only passed during ``__init__``, where ``self`` does
        not have the attribute yet.
        """
        if graph._recording_enabled is None:
            graph._recording_enabled = getattr(
                main_widget if main_widget is not None else self.main_widget,
                "recording_enabled",
                True,
            )

    def _storage_state(self) -> dict:
        """Whether results are being stored anywhere, and where.

        The toolbar indicator needs both halves: a graph with recording on but
        no database attached stores nothing, and showing it as "on" is exactly
        the confusion the old red REC dot caused.
        """
        cfg = getattr(self.main_widget, "database_config", None)
        label = ""
        if cfg is not None and cfg.enabled:
            host = f"{cfg.user}@{cfg.host}:{cfg.port}" if cfg.host else ""
            where = "/".join(p for p in (host, cfg.database) if p)
            label = f"{cfg.type} {where}".strip()
            if cfg.table_name:
                label = f"{label} ({cfg.table_name})"
        return {"connected": self.db is not None, "label": label}

    def _push_app_state(self):
        """Push the tab bar's state — the one channel that is not per tab.

        ``app_state`` describes the whole set of tabs, so a run in a tab nobody
        is looking at is welcome to refresh it: that is how its own "running"
        marker lights up.  The three fields that describe *a* tab rather than
        all of them — where results are stored, which roots Save can target,
        which one it will write to — are read off the tab in front instead of
        off ``self``, so a background push cannot change what the toolbar says
        about the workflow the user has open.
        """
        front = self._front_widget()
        if self.main_widget is None:
            state = {
                "tabs": [self._tab_entry(self)],
                "activeTabIndex": 0,
            }
        else:
            state = {
                "tabs": [self._tab_entry(w) for w in self.main_widget.wf_widgets],
                "activeTabIndex": self.main_widget.active_tab_index,
            }
        state["storage"] = front._storage_state()
        state["roots"] = front._workflow_roots()
        state["saveRoot"] = str(front._save_root or front.workflow_path)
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

        _WORKFLOW_EXTS = [".json", ".py"]
        wp = pathlib.Path(self.workflow_path)

        if wp.exists() and wp.is_dir():
            try:
                workflow_tree = get_file_tree(str(wp), extensions=_WORKFLOW_EXTS)
            except Exception as e:
                self._add_log_entry("error", f"[tree] get_file_tree(workflow): {e}")
                workflow_tree = self._manual_file_tree(wp, _WORKFLOW_EXTS)
            self._tag_workflow_nodes(workflow_tree)
        else:
            self._add_log_entry(
                "warning",
                f"[tree] workflow_path missing: {wp.resolve()}",
            )

        # ``section`` tells the sidebar which kind of directory it is looking
        # at, and is inherited by everything below the section root.  The
        # frontend used to guess from the name — which made every extra
        # workflow root look like a node package and offered it "Add Python
        # module", while the one section actually called "Workflows" got no
        # folder actions at all.
        combined = [
            {
                "name": "Workflows",
                "path": str(wp.resolve()),
                "type": "directory",
                "section": "workflow",
                "children": workflow_tree,
            },
        ]

        for ep in self.extra_workflow_paths:
            if ep.exists() and ep.is_dir():
                try:
                    extra_tree = get_file_tree(str(ep), extensions=_WORKFLOW_EXTS)
                except Exception as e:
                    self._add_log_entry(
                        "error", f"[tree] get_file_tree({ep.name}): {e}"
                    )
                    extra_tree = self._manual_file_tree(ep, _WORKFLOW_EXTS)
                self._tag_workflow_nodes(extra_tree)
                combined.append(
                    {
                        "name": ep.name,
                        "path": str(ep.resolve()),
                        "type": "directory",
                        "section": "workflow",
                        "children": extra_tree,
                    }
                )
            else:
                self._add_log_entry(
                    "warning",
                    f"[tree] extra_workflow_path missing: {ep.resolve()}",
                )

        combined.append(self._nodes_section())
        self._tree_full = combined
        self._publish_tree()
        self._index_nodes()

    # -----------------------------------------------------------------------
    # Publishing the tree
    # -----------------------------------------------------------------------

    def _publish_tree(self) -> None:
        """Serialise ``_tree_full`` to the widget, filtered and with results.

        The single writer of ``tree_data``.  Everything else edits
        ``_tree_full`` and calls this, so the published view is always the
        current tree seen through the current query.
        """
        tree = self._tree_full
        self.flow_widget.tree_data_full = json.dumps(tree)
        if self._results_section is not None:
            # Search mode: the ranked list *is* the view.  Appending it below
            # the tree would bury it under the whole library — that placement
            # only ever worked because the old client-side filter had pruned
            # the tree down first.
            tree = [self._results_section]
        elif self._active_filter is not None:
            query, case_sensitive = self._active_filter
            tree = self._prune_tree(tree, query, case_sensitive, self._filter_matches)
        self.flow_widget.tree_data = json.dumps(tree)

    def _set_results_section(self, header_name: str, items: list) -> None:
        """Show *items* under a results heading, replacing any previous one.

        The section is tagged ``nodeType: "remote"`` and keeps the
        ``remote::results`` path the sidebar and the tests key off.
        """
        self._results_section = {
            "name": header_name,
            "path": "remote::results",
            "type": "directory",
            "nodeType": "remote",
            "children": items,
            # Seeds the sidebar's expansion while a query is active; results
            # the user has to click open are results they will not see.
            "expanded": True,
        }
        self._publish_tree()

    def _clear_results_section(self) -> None:
        """Drop the results section, if there is one."""
        if self._results_section is not None:
            self._results_section = None
            self._publish_tree()

    @staticmethod
    def _prune_tree(
        nodes: list, query: str, case_sensitive: bool, matches_by_file: dict
    ) -> list:
        """A copy of *nodes* reduced to what matches *query*, ancestors expanded.

        *matches_by_file* maps a resolved module path to the nodes the index
        matched in it.  A module with matches is shown with exactly those;
        a workflow file, which has no sim-atlas records, matches on its own
        name.  Nothing here is written back into the tree: the caller keeps
        the unfiltered one, so clearing the box restores every module in full.
        """
        needle = query if case_sensitive else query.lower()

        def matches(text: str) -> bool:
            return needle in (text if case_sensitive else text.lower())

        def resolved(node: dict) -> str:
            try:
                return str(pathlib.Path(node.get("path", "")).resolve())
            except OSError:
                return ""

        def prune(node: dict) -> dict | None:
            if node.get("type") == "directory":
                kept = [p for p in map(prune, node.get("children") or []) if p]
                if kept:
                    return {**node, "children": kept, "expanded": True}
                if matches(node.get("name", "")):
                    return {**node, "children": [], "expanded": True}
                return None
            if node.get("type") == "file":
                hits = matches_by_file.get(resolved(node))
                if hits:
                    return {**node, "functions": hits, "expanded": True}
                if matches(node.get("name", "")):
                    return {**node, "expanded": True}
                return None
            return node if matches(node.get("name", "")) else None

        return [p for p in map(prune, nodes) if p]

    # -----------------------------------------------------------------------
    # Node libraries (aiflow.discovery)
    # -----------------------------------------------------------------------
    #
    # The Nodes section, its search and the node editor know node libraries
    # only through ``NodeDiscovery``: what it lists is what the section shows,
    # and every node file the GUI writes goes through its writers, which
    # accept only modules of the ``custom_nodes`` package.  The GUI's own part
    # is mapping between the sidebar's file paths and module names.

    #: Path of the Nodes section's root.  Not a folder: the section holds one
    #: entry per library, wherever each is installed.
    _NODES_ROOT = "nodes::libraries"

    def _discovery(self) -> NodeDiscovery:
        """The node discovery the sidebar shows; tests may substitute one."""
        return get_discovery()

    def _nodes_section(self) -> dict:
        """The Nodes section: libraries -> packages -> modules.

        Every entry carries ``writable``, which is true only inside the
        ``custom_nodes`` package; a library's own entry also carries its
        name as ``library``.  Without a custom package the section says how to
        make one.
        """
        discovery = self._discovery()
        children = []
        for library in discovery.libraries():
            try:
                modules = discovery.modules(library.name)
            except KeyError as exc:  # uninstalled since it was listed
                self._add_log_entry("warning", f"[tree] {exc}")
                continue
            children.append(self._library_entry(library, modules))
        if not any(child["writable"] for child in children):
            children.append(
                {
                    "name": "No custom_nodes package: nodes can't be created here",
                    "path": "nodes::no-custom-package",
                    "type": "file",
                    "nodeType": "hint",
                    "writable": False,
                    "errorMessage": (
                        "Node files can be created and edited only in your "
                        "custom_nodes package. Create one with "
                        "aiflow.discovery.get_discovery().create_custom_package("
                        "<folder>, <name>), install it with "
                        "'pip install -e <folder>', and set it as custom_nodes "
                        "in the discovery settings."
                    ),
                }
            )
        return {
            "name": "Nodes",
            "path": self._NODES_ROOT,
            "type": "directory",
            "section": "nodes",
            "writable": False,
            "children": children,
        }

    @staticmethod
    def _library_entry(library: NodeLibrary, modules: list[str]) -> dict:
        """*library*'s tree entry, with its *modules* nested by package.

        The custom package also shows its empty packages, so a folder just
        created can be given a module.
        """
        writable = library.writable
        entry = {
            "name": library.name,
            "path": str(library.root),
            "type": "directory",
            "library": library.name,
            "writable": writable,
            "children": [],
        }
        folders = {(): entry}

        def folder(parts: tuple) -> dict:
            if parts not in folders:
                child = {
                    "name": parts[-1],
                    "path": str(library.root.joinpath(*parts)),
                    "type": "directory",
                    "writable": writable,
                    "children": [],
                }
                folder(parts[:-1])["children"].append(child)
                folders[parts] = child
            return folders[parts]

        if writable:
            for path in sorted(library.root.rglob("*")):
                parts = path.relative_to(library.root).parts
                if path.is_dir() and is_node_module(parts):
                    folder(parts)
        for module in modules:
            parts = tuple(module[len(library.name) + 1 :].split("."))
            folder(parts[:-1])["children"].append(
                {
                    "name": f"{parts[-1]}.py",
                    "path": str(library.root.joinpath(*parts).with_suffix(".py")),
                    "type": "file",
                    "extension": ".py",
                    "module": module,
                    "writable": writable,
                }
            )
        return entry

    def _library_at(self, path) -> tuple[NodeLibrary, str] | None:
        """The library holding *path*, and *path*'s dotted name below its root.

        A file's name loses its ``.py``.  The innermost library wins, so a
        configured subpackage owns its files.  ``None`` outside every library.
        """
        target = pathlib.Path(path).resolve()
        for library in sorted(
            self._discovery().libraries(), key=lambda lib: -len(lib.root.parts)
        ):
            root = library.root.resolve()
            if target == root or root in target.parents:
                rel = target.relative_to(root)
                if rel.suffix == ".py":
                    rel = rel.with_suffix("")
                return library, ".".join(rel.parts)
        return None

    def _custom_target(
        self, path, command: str, *, root: bool = False
    ) -> tuple[NodeLibrary, str] | None:
        """The custom package and *path*'s dotted name in it, or ``None``.

        A relative *path* is taken below the custom package; the package's
        own folder (name ``""``) counts only with *root*.  Anything else is
        refused with a log entry.  Whether the name is one ``NodeDiscovery``
        accepts is for its writers to decide.
        """
        path = pathlib.Path(path)
        if not path.is_absolute():
            custom = next(
                (lib for lib in self._discovery().libraries() if lib.writable), None
            )
            if custom is not None:
                path = custom.root / path
        found = self._library_at(path)
        if path.suffix not in ("", ".py"):
            found = None  # not a module, and not a package folder either
        if found is None or not found[0].writable or not (found[1] or root):
            self._add_log_entry(
                "error",
                f"{command}: '{path}' is not in the custom_nodes package — refused",
            )
            return None
        return found

    def _editor_may_save(self, path) -> bool:
        """Whether the node editor may save *path*: a workflow file, or a
        module of the custom package (see :meth:`_cmd_save_node_source`)."""
        if not path:
            return False
        path = pathlib.Path(path)
        if path.is_absolute() and self._in_workflow_roots(path):
            return True
        found = self._library_at(path)
        return (
            found is not None
            and found[0].writable
            and bool(found[1])
            and path.suffix == ".py"
        )

    @staticmethod
    def _module_file(library: NodeLibrary, name: str) -> pathlib.Path:
        """The file of the module *name* (dotted, below *library*'s root)."""
        return library.root.joinpath(*name.split(".")).with_suffix(".py")

    @staticmethod
    def _import_fresh(module: str):
        """Import *module* as it is now on disk, reloading it if loaded."""
        importlib.invalidate_caches()
        if module in sys.modules:
            return importlib.reload(sys.modules[module])
        return importlib.import_module(module)

    def _index_nodes(self, on_done=None, *, again: bool = False) -> None:
        """Index every library in the background, then call *on_done*.

        Runs once per discovery unless *again* (the Refresh button), which
        re-imports what changed on disk.  While a build runs, *on_done* waits
        for it instead of starting another; once one has finished, *on_done*
        runs at once.
        """
        discovery = self._discovery()
        with _INDEX_LOCK:
            state = self.__dict__.get("_index_state")
            if state is not None and state["discovery"] is discovery:
                if not state["done"].is_set():
                    if on_done is not None:
                        state["waiters"].append(on_done)
                    return
                if not again:
                    state = None
            else:
                state = {}
            if state is not None:
                state = {
                    "discovery": discovery,
                    "done": threading.Event(),
                    "waiters": [on_done] if on_done is not None else [],
                }
                self._index_state = state
        if state is None:
            if on_done is not None:
                on_done()
            return

        def finished():
            with _INDEX_LOCK:
                state["done"].set()
                waiters = list(state["waiters"])
            for waiter in waiters:
                waiter()

        def build():
            # Finished even if the build fails, so that no search waits on
            # it forever; the next Refresh tries again.
            try:
                discovery.build()
            finally:
                finished()

        threading.Thread(target=build, name="sidebar-node-index", daemon=True).start()

    def _nodes_indexed(self) -> bool:
        """Whether the libraries of the current discovery have been indexed."""
        state = self.__dict__.get("_index_state")
        return (
            state is not None
            and state["discovery"] is self._discovery()
            and state["done"].is_set()
        )

    @staticmethod
    def _node_row(entry: NodeEntry, path: str) -> dict:
        """*entry* as a function row of the tree, below the file *path*."""
        if entry.kind == "error":
            return {
                "name": entry.name,
                "path": path,
                "type": "function",
                "nodeType": "error",
                "importPath": entry.import_path,
                "error": entry.error,
            }
        row = {
            "name": entry.name,
            "path": path,
            "type": "function",
            "nodeType": "class" if entry.kind == "dataclass" else "function",
            "importPath": entry.import_path,
            "decorator": {
                "function": "as_function_node",
                "group": "group_node",
            }.get(entry.kind, ""),
            "atlasId": entry.atlas_id,
        }
        if entry.error:
            row["error"] = entry.error
        if entry.availability:
            row["availability"] = entry.availability
            row["availabilityDetail"] = entry.availability_detail
        return row

    def _show_module_nodes(self, path: str, *, changed: bool = False) -> None:
        """Put the nodes of the node module at *path* into the tree.

        The tree is republished through the active filter, which is re-run
        when the module has *changed*.
        """
        found = self._library_at(path)
        if found is None or not found[1]:
            self._add_log_entry("error", f"[tree] '{path}' is in no node library")
            return
        library, name = found
        entries = self._discovery().nodes(f"{library.name}.{name}")
        rows = [self._node_row(entry, path) for entry in entries]

        def inject(nodes) -> bool:
            for node in nodes:
                if node.get("type") == "file" and node.get("path") == path:
                    node["functions"] = rows
                    node["expanded"] = True
                    if any(row["nodeType"] == "error" for row in rows):
                        node["hasError"] = True
                    return True
                if inject(node.get("children") or []):
                    return True
            return False

        if not inject(self._tree_full):
            self._add_log_entry("warning", f"[tree] '{path}' is not in the tree")
        if changed and self._active_filter is not None:
            self._cmd_filter_nodes(*self._active_filter)
        else:
            self._publish_tree()

    def _after_node_write(self, path=None) -> None:
        """Show the Nodes section as it is after a write, and the nodes of
        the module at *path*, if one was written."""
        self._refresh_tree_data()
        if path is not None:
            self._show_module_nodes(str(path), changed=True)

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
    # Batched payloads
    # -----------------------------------------------------------------------

    @staticmethod
    def _payload_batch(payload: str) -> list[str]:
        """One command's payload as the list of items it addresses.

        Deleting three selected nodes cannot be three ``delete_node``
        commands: ipywidgets allows one widget sync message in flight and
        merges the rest into a buffer keyed by attribute name, so a burst of
        writes to ``commands`` in one tick collapses — the first goes out, the
        last overwrites the buffer, and everything between is lost.  The
        frontend therefore sends the whole selection as one JSON array and
        this unpacks it.

        A bare string is still a batch of one, so a hand-written command (or a
        bundle older than this change) keeps working.
        """
        text = payload.strip()
        if text.startswith("["):
            try:
                items = json.loads(text)
            except json.JSONDecodeError:
                return [payload]
            return [str(item) for item in items]
        return [payload]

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

    def _db_table_dataframe(self):
        """Every row of the connected database, as a DataFrame.

        The one place the panel reads the table.  Row *order* is whatever the
        unordered SELECT returns, and the panel's row ids are positions in
        that order — so every command that resolves an id must read the table
        the same way, which is the reason this is a single method.
        """
        import pandas as pd
        from sqlalchemy.orm import sessionmaker

        Session = sessionmaker(bind=self.db.engine)
        session = Session()
        try:
            return pd.read_sql(session.query(self.db.table).statement, session.bind)
        finally:
            session.close()

    @staticmethod
    def _output_file_size(path) -> "int | None":
        if not path:
            return None
        try:
            import os

            return os.path.getsize(path)
        except OSError:
            return None

    def _push_db_data(
        self,
        qualname: str = "",
        module: str = "",
        user: str = "",
        has_output: bool = False,
        is_terminal: bool = False,
        outstanding: bool = False,
        master_hash: str = "",
    ):
        """Fetch rows from self.db (with optional filters) and push to db_data traitlet.

        ``outstanding`` narrows the view to nodes that were handed to a queue
        and never collected — the ones worth acting on after a crash.  Those
        rows are the only ones the queue is asked about: the lookup costs a
        scheduler call each, and every other row has nothing to look up.

        ``master_hash`` narrows it to the cells of one sweep: the rows an
        ``Map`` (or ``Reduce``) wrote for each executed instance of
        its template, which carry the sweep's hash as their master.  Each row
        reports ``n_cells`` so the panel can offer that view where it applies.

        The filters are remembered so that a command which changes a row —
        Recover — can refresh the panel without throwing away the view the
        user had set up.
        """
        self._db_filters = {
            "qualname": qualname,
            "module": module,
            "user": user,
            "has_output": has_output,
            "is_terminal": is_terminal,
            "outstanding": outstanding,
            "master_hash": master_hash,
        }
        if self.db is None:
            self._emit_db_data({"status": "no_db", "rows": []})
            return
        try:
            import pandas as pd

            df = self._db_table_dataframe()

            # Cells per sweep, counted over the whole table before filtering,
            # so a sweep row shows its count even when its cells are filtered
            # out of the current view.
            _n_cells = (
                df["master_hash"].dropna().value_counts().to_dict()
                if "master_hash" in df.columns
                else {}
            )
            if master_hash:
                df = (
                    df[df["master_hash"] == master_hash]
                    if "master_hash" in df.columns
                    else df.iloc[0:0]
                )
            if qualname:
                df = df[df["qualname"].str.contains(qualname, case=False, na=False)]
            if module:
                df = df[df["module"].str.contains(module, case=False, na=False)]
            if user:
                df = df[df["user"].str.contains(user, case=False, na=False)]
            if has_output:
                df = df[df["output_path"].notna()]
            if is_terminal:
                df = df[df["is_terminal"] == True]  # noqa: E712 (pandas mask)

            # A table written before check-pointing existed has no status
            # column; every row in it describes a run that finished.
            _has_status = "status" in df.columns
            if outstanding:
                df = df[df["status"] == "Submitted"] if _has_status else df.iloc[0:0]

            _queue = self._queue_reports(df) if _has_status else {}
            # Cores and GPUs live on the executor's row, not the node's, so a
            # table of 500 nodes run by three executors asks three questions.
            _resources: dict = {}

            rows = []
            for i, row in df.iterrows():
                h = str(row.get("hash", "") or "")
                st = row.get("start_time", None)
                report = _queue.get(h, {})
                executor_hash = str(row.get("executor", "") or "")
                if executor_hash not in _resources:
                    _resources[executor_hash] = self._resources_of(executor_hash)
                resources = _resources[executor_hash]
                rows.append(
                    {
                        "id": int(i),
                        # No stored status means the run finished: only
                        # "Submitted" and "Pending" are ever written.
                        "status": str(row.get("status", "") or "Completed")
                        if _has_status
                        else "",
                        "queue_id": report.get("queue_id"),
                        "queue_status": report.get("queue_status", ""),
                        "final_state": report.get("final_state", ""),
                        "result_ready": bool(report.get("result_ready", False)),
                        "hash": h[:16] + ("..." if len(h) > 16 else ""),
                        "hash_full": h,
                        "qualname": str(row.get("qualname", "") or ""),
                        "module": str(row.get("module", "") or ""),
                        "version": str(row.get("version", "") or ""),
                        "user": str(row.get("user", "") or ""),
                        "start_time": st.isoformat()
                        if hasattr(st, "isoformat")
                        else str(st or ""),
                        "cpu_time": 0.0
                        if pd.isna(row.get("cpu_time"))
                        else float(row.get("cpu_time")),
                        "has_output": bool(row.get("output_path")),
                        "file_size": self._output_file_size(row.get("output_path")),
                        "is_terminal": bool(row.get("is_terminal", False)),
                        "executor": executor_hash,
                        "cores": resources["cores"],
                        "gpus": resources["gpus"],
                        "master_hash": str(row.get("master_hash", "") or ""),
                        "n_cells": int(_n_cells.get(h, 0)),
                    }
                )
            self._emit_db_data({"status": "ok", "rows": rows})
        except Exception as e:
            self._add_log_entry("error", f"_push_db_data: {e}")
            self._emit_db_data({"status": "no_db", "rows": []})

    def _emit_db_data(self, payload: dict) -> None:
        """Push a DB panel payload, stamped so that it always reaches the front end.

        A traitlet only notifies on a *changed* value, and a refresh that finds
        the table exactly as it was serialises to the same string — which is
        precisely what a Recover on a job that is still running produces.  The
        panel waits on this push to drop the row's progress spinner, so the
        stamp is what stops that wait from hanging forever.
        """
        self._db_push_seq = getattr(self, "_db_push_seq", 0) + 1
        self.flow_widget.db_data = json.dumps({**payload, "seq": self._db_push_seq})

    def _resources_of(self, executor_hash: str) -> dict:
        """What the row's executor asked the queue for, or empty figures.

        Read out of the database rather than stored on the node's own row:
        the executor's settings are already there, so every row ever written
        gets the columns — and the shared server, where nobody but
        ``pyiron_admin`` may ``ALTER``, needs no new ones.
        """
        try:
            from aiflow.core.remote_cache import resources_for

            return resources_for(self.db, executor_hash)
        except Exception:
            return {"cores": None, "gpus": None}

    def _queue_reports(self, df) -> dict:
        """Live queue state, keyed by node hash, for the submitted rows in *df*.

        Only rows marked ``Submitted`` are looked up: a finished node has no
        job to ask about, and each lookup costs a scheduler call.  The cache
        directory comes from each row's executor row, which is where submission
        recorded it — so this works on a table the current session never wrote.

        A job the scheduler no longer lists gets one further question, asked of
        ``sacct``: "gone" on its own is unreadable — it covers the job that
        finished this morning and the job that was killed for running out of
        memory — and being readable is the whole point of the column.
        """
        try:
            from aiflow.core.remote_cache import (
                cache_directory_for,
                job_history,
                queue_status_for,
            )
        except Exception:
            return {}

        reports: dict = {}
        for _, row in df.iterrows():
            if row.get("status") != "Submitted":
                continue
            node_hash = str(row.get("hash", "") or "")
            if not node_hash:
                continue
            try:
                cache_dir = cache_directory_for(self.db, node_hash)
                report = queue_status_for(cache_dir, node_hash)
                report["cache_directory"] = cache_dir
                report["final_state"] = ""
                if report["queue_status"] == "gone" and not report["result_ready"]:
                    report["final_state"] = job_history(report["queue_id"]).get(
                        "state", ""
                    )
                reports[node_hash] = report
            except Exception as e:
                self._add_log_entry(
                    "warning", f"queue status for {node_hash[:12]}: {e}"
                )
        return reports

    @staticmethod
    def _collect_db_literal_inputs(node_hash, all_rows_by_hash, seen=None):
        """Recursively collect literal (non-connected) input values from a DB row and its upstream nodes."""
        if seen is None:
            seen = set()
        if not node_hash or node_hash in seen:
            return {}
        seen.add(node_hash)

        row = all_rows_by_hash.get(node_hash)
        if row is None:
            return {}

        raw_inputs = row.get("inputs") or {}
        if isinstance(raw_inputs, str):
            try:
                raw_inputs = json.loads(raw_inputs)
            except Exception:
                raw_inputs = {}

        raw_connected = row.get("connected_inputs") or []
        if isinstance(raw_connected, str):
            try:
                raw_connected = json.loads(raw_connected)
            except Exception:
                raw_connected = []
        connected = set(raw_connected)

        result = {}
        for k, v in raw_inputs.items():
            if k not in connected:
                result[k] = v
            elif isinstance(v, str) and "@" in v:
                upstream_hash = v.split("@", 1)[0]
                upstream = PyironFlowWidget._collect_db_literal_inputs(
                    upstream_hash, all_rows_by_hash, seen
                )
                result.update(upstream)

        return result

    def _db_to_dataframe(
        self,
        qualname: str = "",
        module: str = "",
        user: str = "",
        has_output: bool = False,
        is_terminal: bool = False,
        outstanding: bool = False,
    ):
        """Build a pandas DataFrame of literal inputs for filtered DB rows and display it.

        Takes the same filters as :meth:`_push_db_data` so that "export what I
        am looking at" means the table on screen, including an "outstanding
        only" view.
        """
        if self.db is None:
            self._add_log_entry("error", "_db_to_dataframe: no database connected.")
            return
        try:
            import pandas as pd

            full_df = self._db_table_dataframe()

            all_rows_by_hash = {
                str(r.get("hash", "") or ""): r for _, r in full_df.iterrows()
            }

            filtered = full_df
            if qualname:
                filtered = filtered[
                    filtered["qualname"].str.contains(qualname, case=False, na=False)
                ]
            if module:
                filtered = filtered[
                    filtered["module"].str.contains(module, case=False, na=False)
                ]
            if user:
                filtered = filtered[
                    filtered["user"].str.contains(user, case=False, na=False)
                ]
            if has_output:
                filtered = filtered[filtered["output_path"].notna()]
            if is_terminal:
                filtered = filtered[filtered["is_terminal"] == True]  # noqa: E712 (pandas mask)
            if outstanding:
                filtered = (
                    filtered[filtered["status"] == "Submitted"]
                    if "status" in filtered.columns
                    else filtered.iloc[0:0]
                )

            records = []
            for i, row in filtered.iterrows():
                node_hash = str(row.get("hash", "") or "")
                literal = self._collect_db_literal_inputs(node_hash, all_rows_by_hash)
                record = {
                    "id": int(i),
                    "qualname": str(row.get("qualname", "") or ""),
                    "module": str(row.get("module", "") or ""),
                    **literal,
                }
                records.append(record)

            result_df = pd.DataFrame(records)
            if len(result_df) > 1:

                def _nunique(s):
                    try:
                        return s.nunique()
                    except TypeError:
                        return s.apply(str).nunique()

                keep = [
                    c
                    for c in result_df.columns
                    if c == "id" or _nunique(result_df[c]) > 1
                ]
                result_df = result_df[keep]

            # Serialise as {columns, rows} — to_json handles NaN → null cleanly.
            split = json.loads(result_df.to_json(orient="split"))
            df_table = {"columns": split["columns"], "rows": split["data"]}

            try:
                current = json.loads(self.flow_widget.db_data or "{}")
            except Exception:
                current = {"status": "ok", "rows": []}
            current["df_table"] = df_table
            self.flow_widget.db_data = json.dumps(current)
        except Exception as e:
            self._add_log_entry("error", f"_db_to_dataframe: {e}")

    def _cmd_db_open_workflow(self, node_index_str: str):
        """Restore the upstream workflow for the node at the given table index and open it in a new tab."""
        if self.db is None:
            self._add_log_entry("error", "db_open_workflow: no database connected.")
            return
        try:
            from aiflow import database

            node_index = int(node_index_str)
            df = self._db_table_dataframe()

            if node_index >= len(df):
                self._add_log_entry(
                    "error",
                    f"db_open_workflow: index {node_index} out of range ({len(df)} rows).",
                )
                return

            node_hash = df["hash"].iloc[node_index]
            _, graph = database.restore_node_from_database(
                db=self.db, node_hash=node_hash
            )
            if not graph.label:
                graph.label = f"Upstream_{node_index}"

            self._open_graph_in_new_tab(graph)
        except Exception as e:
            self._add_log_entry("error", f"db_open_workflow: {e}")

    def _cmd_db_recover(self, node_index_str: str):
        """Reopen a submitted node's workflow and collect its result if one is there.

        The canvas has usually moved on since the job was sent off, so the
        parameters that went to the queue only exist in the database — the
        check-point row plus the upstream rows written with it.  Restoring that
        gives back the workflow *as submitted*.

        Collection is deliberately non-blocking: it reads the compute job's
        cache file if the job has already written one and otherwise reports
        where the job stands.  Nothing here waits on a queue, so a Recover on a
        ten-hour job that started an hour ago returns at once instead of
        freezing the kernel.  Press it again when the job is done.
        """
        if self.db is None:
            self._add_log_entry("error", "db_recover: no database connected.")
            self._push_db_data(**getattr(self, "_db_filters", {}))
            return
        try:
            from aiflow import database
            from aiflow.core.node import NodeStatus
            from aiflow.core.remote_cache import cache_directory_for

            node_index = int(node_index_str)
            df = self._db_table_dataframe()

            if node_index >= len(df):
                self._add_log_entry(
                    "error",
                    f"db_recover: index {node_index} out of range ({len(df)} rows).",
                )
                return

            node_hash = str(df["hash"].iloc[node_index])
            node, graph = database.restore_node_from_database(
                db=self.db, node_hash=node_hash
            )
            label = node.label
            if not graph.label:
                graph.label = f"Recovered_{label}"
            self._open_graph_in_new_tab(graph)

            # Work on the copy the canvas is showing, not the original: only
            # values written there become visible to the user.
            widget = (
                self if self.main_widget is None else self.main_widget.wf_widgets[-1]
            )
            live_graph = widget.graph
            live_node = live_graph.nodes.get(label)
            if live_node is None:
                self._add_log_entry(
                    "error", f"db_recover: '{label}' not found in the restored graph."
                )
                return

            cache_dir = cache_directory_for(self.db, node_hash)

            if not self._collect_into(live_node, live_graph, node_hash, cache_dir):
                live_graph._set_status(live_node, NodeStatus.SUBMITTED)
                widget.update_gui()
                self._add_log_entry(
                    "info",
                    f"db_recover: '{label}' has not written a result yet "
                    f"({self._queue_verdict(cache_dir, node_hash, label)}). The "
                    f"workflow as submitted is open in a new tab; press Recover "
                    f"again once the job has finished.",
                )
                return

            widget.update_gui()
            self._add_log_entry(
                "info", f"db_recover: collected the result of '{label}' from the queue."
            )
        except Exception as e:
            self._add_log_entry("error", f"db_recover: {e}")
        finally:
            # A collected row is no longer outstanding, so the panel has to be
            # refreshed — keeping the filters the user is looking through.  It
            # runs on every path, including the failures, because the panel
            # also reads this push as "the command is done".
            self._push_db_data(**getattr(self, "_db_filters", {}))

    def _carry_over_provenance(self, node, node_hash: str, cache_dir: str) -> None:
        """Give a restored node the ``start_time``/``cpu_time``/``user`` of its run,
        and a sweep cell its ``master_hash``.

        ``store_node_in_database`` reads these off the node object
        (``aiflow.database.instance_database.node``), and a node rebuilt from
        the database has none of them — it never went through ``Node.run``.
        So completing a queue row would otherwise blank the three columns that
        the check-point row had already filled in, which is the opposite of
        what collecting a finished job should do.

        ``start_time`` and ``user`` come back from the check-point row: the run
        started when it was submitted, not when it was collected, and it
        belongs to whoever submitted it.  ``cpu_time`` is the only one the row
        cannot have had, and it is the one the output file knows.
        """
        from aiflow.core.remote_cache import carry_over_provenance

        carry_over_provenance(node, self.db, node_hash, cache_dir)

    def _collect_into(self, node, graph, node_hash: str, cache_dir: str) -> bool:
        """Put a finished queue result into *node* and complete its row.

        The half of Recover that has nothing to do with tabs, so that "collect
        every row whose result is ready" can reuse it without opening twenty
        canvases.  False — and nothing changed — when the job has not written a
        result; the caller decides what to say about that.
        """
        from aiflow.core.node import NodeStatus, set_node_outputs, set_reserved_port
        from aiflow.core.remote_cache import collect_from_cache

        ready, result = collect_from_cache(cache_dir, node_hash)
        if not ready:
            return False

        set_node_outputs(node, result)
        self._carry_over_provenance(node, node_hash, cache_dir)
        # ``store`` is a reserved port: it is excluded from the node hash and
        # therefore not carried in the row, so a restored node comes back with
        # it off — or, if it was never written down in the source, without the
        # port at all.  This row only exists because the node was run with
        # storage on, and completing it is the whole point of Recover, so put
        # the port back rather than let the write be skipped silently.
        set_reserved_port(node, "store", True)
        # Save it as the run would have, had it finished in this session: the
        # HDF5 file is written and the check-point row is completed.
        from aiflow.core.remote_cache import resolve_recording

        if resolve_recording(graph):
            try:
                self.db.save(node, node_hash, outputs=True, is_terminal=True)
            except Exception as e:
                logging.getLogger(__name__).warning(
                    "Could not store the result of '%s'", node.label, exc_info=True
                )
                self._add_log_entry(
                    "warning", f"Could not store the result of '{node.label}': {e}"
                )
        graph._set_status(node, NodeStatus.SUCCESS)
        return True

    def _queue_verdict(self, cache_dir: str, node_hash: str, label: str = "") -> str:
        """One short phrase saying where a submitted job stands.

        Deliberately not the word the scheduler uses: pysqa answers "gone" for
        a job that finished this morning and for one that was killed, and the
        difference is the only thing the reader cares about.
        """
        from aiflow.core.remote_cache import job_report

        report = job_report(cache_dir, node_hash, label=label)
        job = f"job {report['queue_id']}" if report["queue_id"] else "no job id"
        return {
            "ready": f"{job}: finished, ready to collect",
            "running": f"{job}: {report['queue_status']}",
            "failed": f"{job}: ended as {report['state'] or 'a failure'}",
            "vanished": f"{job}: gone, with no result and no accounting record",
            "unknown": f"{job}: the scheduler could not be asked",
            "none": "never submitted",
        }[report["verdict"]]

    def _cmd_db_collect_ready(self, payload: str = ""):
        """Complete every outstanding row whose result is already on disk.

        The other half of the reported problem: jobs that finished hours ago
        sit in the table as ``Submitted`` because collection is explicit, and
        doing them one Recover at a time means one canvas tab per row.  This
        does the collecting and nothing else — no tabs, no runs, and nothing at
        all for the rows that are still out.
        """
        if self.db is None:
            self._add_log_entry("error", "db_collect_ready: no database connected.")
            return
        try:
            from aiflow import database
            from aiflow.core.remote_cache import cache_directory_for, collect_from_cache

            df = self._db_table_dataframe()
            if "status" not in df.columns:
                self._add_log_entry("info", "db_collect_ready: nothing is outstanding.")
                return

            collected, waiting, failed = [], 0, []
            for _, row in df[df["status"] == "Submitted"].iterrows():
                node_hash = str(row.get("hash", "") or "")
                if not node_hash:
                    continue
                # Reading the cache re-raises whatever the compute job raised,
                # so a job that died takes the whole sweep down with it unless
                # every row is isolated — and one dead job among twenty is the
                # normal case this button exists for.
                try:
                    cache_dir = cache_directory_for(self.db, node_hash)
                    ready, _ = collect_from_cache(cache_dir, node_hash)
                    if not ready:
                        waiting += 1
                        continue
                    node, graph = database.restore_node_from_database(
                        db=self.db, node_hash=node_hash
                    )
                    if self._collect_into(node, graph, node_hash, cache_dir):
                        collected.append(node.label)
                except Exception as e:
                    failed.append(f"{node_hash[:12]} ({e})")

            if collected:
                self._add_log_entry(
                    "info",
                    f"db_collect_ready: collected {len(collected)} result(s): "
                    + ", ".join(f"'{label}'" for label in collected),
                )
            if failed:
                self._add_log_entry(
                    "warning",
                    "db_collect_ready: could not collect " + "; ".join(failed),
                )
            if not collected and not failed:
                self._add_log_entry(
                    "info",
                    f"db_collect_ready: nothing to collect "
                    f"({waiting} job(s) still outstanding).",
                )
            self._push_db_data(**getattr(self, "_db_filters", {}))
        except Exception as e:
            self._add_log_entry("error", f"db_collect_ready: {e}")

    def _row_cache_location(self, node_index_str: str):
        """``(node_hash, cache_directory, label)`` for a Database-panel row."""
        from aiflow.core.remote_cache import cache_directory_for

        node_index = int(node_index_str)
        df = self._db_table_dataframe()
        if node_index >= len(df):
            raise IndexError(f"index {node_index} out of range ({len(df)} rows)")
        row = df.iloc[node_index]
        node_hash = str(row["hash"])
        cache_dir = cache_directory_for(self.db, node_hash)
        return node_hash, cache_dir, str(row.get("qualname", "") or "")

    def _job_report_refresh_link(self, node_hash: str) -> str:
        """The ``↻`` of the Output panel: a link that re-reads this report.

        Added here rather than inside ``format_job_report`` because that text is
        also what ``print()`` shows in a notebook, where an HTML anchor is noise
        and a GUI command has nothing to dispatch to.

        The time is part of the label because the commonest reason to press it —
        a job still in the queue — is also the case where nothing in the report
        changes, and a page that answers identically has to say *when* it
        answered or it reads as a dead button.
        """
        checked = datetime.datetime.now().strftime("%H:%M:%S")
        return (
            f'<a href="#" data-pf-cmd="db_job_refresh" data-pf-arg="{node_hash}" '
            f'title="Ask the scheduler again and re-read the working directory">'
            f"↻ Refresh</a> · checked {checked}"
        )

    def _show_job_report(self, cache_dir: str, node_hash: str, label: str):
        """Write a job's post-mortem into the output panel, and log its verdict."""
        from aiflow.core.remote_cache import format_job_report, job_report

        if not cache_dir:
            self._add_log_entry(
                "warning",
                f"job report: no cache directory is recorded for "
                f"'{label or node_hash[:12]}', so there is no job to look at.",
            )
            return

        report = job_report(cache_dir, node_hash, label=label)
        # Remembered so that a file opened out of the listing below can offer a
        # way back here.  The working directory doubles as the link target, so
        # the link carries no state of its own (see _reshow_job_report_for).
        self._last_job_report = {
            "cache_dir": cache_dir,
            "node_hash": node_hash,
            "label": label,
            "working_directory": report.get("working_directory") or "",
        }
        # The refresh link goes directly under the headline, not at the foot:
        # the report of a job that has not finished is the one page a user comes
        # back to, and below the headline there may be a file listing and two
        # log tails before the end of it.
        markdown = format_job_report(report)
        headline, _, rest = markdown.partition("\n")
        markdown = f"{headline}\n\n{self._job_report_refresh_link(node_hash)}\n{rest}"

        self._hide_ipy_output()
        self._set_mime_output(
            [
                {
                    "mime_type": "text/markdown",
                    "data": markdown,
                    "metadata": {},
                }
            ]
        )
        self._add_log_entry(
            "info", f"job report: {self._queue_verdict(cache_dir, node_hash, label)}"
        )

    def _cmd_db_job_info(self, node_index_str: str):
        """What happened to the queue job behind this row — the 🔍 button."""
        if self.db is None:
            self._add_log_entry("error", "db_job_info: no database connected.")
            return
        try:
            node_hash, cache_dir, label = self._row_cache_location(node_index_str)
            self._show_job_report(cache_dir, node_hash, label)
        except Exception as e:
            self._add_log_entry("error", f"db_job_info: {e}")

    def _cmd_db_job_refresh(self, node_hash: str):
        """Re-read the report on display — the ↻ link inside the job report.

        The argument is the node hash and not the panel row index the 🔍 button
        uses: a report can also be opened from a node on the canvas, where there
        is no row at all, and a row index moves as soon as the database is
        filtered or re-sorted.

        Nothing is re-run and nothing is collected; this only asks the scheduler
        again and re-reads the working directory.
        """
        node_hash = (node_hash or "").strip()
        last = getattr(self, "_last_job_report", None)
        if last and last.get("node_hash") == node_hash:
            self._show_job_report(last["cache_dir"], node_hash, last["label"])
            return

        # The remembered report covers every ordinary click — the panel shows one
        # report at a time.  A link from a report that has since been replaced
        # still works as long as the database can say where that node's cache is.
        if self.db is None:
            self._add_log_entry("error", "db_job_refresh: no database connected.")
            return
        try:
            from aiflow.core.remote_cache import cache_directory_for

            record = self.db.read(node_hash)
            self._show_job_report(
                cache_directory_for(self.db, node_hash),
                node_hash,
                str(getattr(record, "qualname", "") or ""),
            )
        except Exception as e:
            self._add_log_entry("error", f"db_job_refresh: {e}")

    def _cmd_db_job_file(self, payload: str):
        """Show the tail of one file from a job's working directory.

        ``payload`` is ``<row index>:<file name>`` — the names come from the
        listing in the job report, and only plain names of that directory are
        accepted (:func:`aiflow.core.remote_cache.read_working_file`).
        """
        if self.db is None:
            self._add_log_entry("error", "db_job_file: no database connected.")
            return
        try:
            from aiflow.core.remote_cache import read_working_file

            index, _, name = payload.partition(":")
            node_hash, cache_dir, label = self._row_cache_location(index)
            chunk = read_working_file(cache_dir, node_hash, name)
            if chunk["error"]:
                self._add_log_entry("warning", f"db_job_file: {chunk['error']}")
                return
            header = f"{chunk['path']} ({chunk['size']} bytes"
            header += ", tail)" if chunk["truncated"] else ")"
            self._hide_ipy_output()
            self._set_mime_output(
                [
                    {
                        "mime_type": "text/plain",
                        "data": f"{header}\n\n{chunk['text']}",
                        "metadata": {},
                    }
                ]
            )
        except Exception as e:
            self._add_log_entry("error", f"db_job_file: {e}")

    def _deletion_context(self):
        """Everything :func:`aiflow.core.db_prune.plan_deletion` needs about the table.

        The whole table, because reference counting over a subset would happily
        delete a node some workflow outside the selection still depends on.
        """
        rows = self._db_table_dataframe().to_dict("records")
        storage_path = getattr(self.db, "storage_path", None)
        try:
            import getpass

            owner = getpass.getuser()
        except Exception:  # noqa: BLE001 - ownership check is a nicety
            owner = None
        return rows, storage_path, owner

    def _cmd_db_delete_node(self, node_index_str: str):
        """Show what deleting this row would remove — the 🗑 button.

        Only ever shows.  Deletion is irreversible for the stored outputs, and
        because the table is content-addressed a single row can be shared by
        workflows that have nothing to do with the one in front of the user, so
        the plan is something to read before agreeing to it.  Clicking the
        confirmation in the report is the second half (:meth:`_cmd_db_delete_confirm`).
        """
        if self.db is None:
            self._add_log_entry("error", "db_delete_node: no database connected.")
            return
        try:
            from aiflow.core.db_prune import (
                format_deletion_plan,
                human_bytes,
                plan_deletion,
            )

            # The row id and the reference counting come out of one read of the
            # table, so the plan cannot describe a different row than the one
            # the user clicked.
            rows, storage_path, owner = self._deletion_context()
            index = int(node_index_str)
            if not 0 <= index < len(rows):
                self._add_log_entry(
                    "error",
                    f"db_delete_node: index {index} out of range ({len(rows)} rows).",
                )
                return
            node_hash = str(rows[index].get("hash") or "")
            plan = plan_deletion(
                rows, node_hash, storage_path=storage_path, owner=owner
            )

            token = uuid.uuid4().hex
            self._pending_deletion = {"token": token, "plan": plan}

            markdown = format_deletion_plan(plan)
            # The disk figure belongs on the button as well as in the body: it
            # is the part of a deletion that cannot be undone by re-running,
            # and the body may have scrolled out of view by the time the user
            # reaches the link.
            cache_bytes = plan.get("cache_bytes", 0)
            freed = f" and free {human_bytes(cache_bytes)}" if cache_bytes else ""
            markdown += (
                f'\n<a href="#" data-pf-cmd="db_delete_confirm" '
                f'data-pf-arg="{token}">Delete '
                f"{len(plan['delete'])} row(s), their outputs and working "
                f"directories permanently{freed}</a>\n"
            )
            self._hide_ipy_output()
            self._set_mime_output(
                [{"mime_type": "text/markdown", "data": markdown, "metadata": {}}]
            )
            self._add_log_entry(
                "info",
                f"db_delete_node: {len(plan['delete'])} row(s) would be removed, "
                f"{len(plan['kept'])} kept — nothing deleted yet.",
            )
        except Exception as e:
            self._add_log_entry("error", f"db_delete_node: {e}")

    def _cmd_db_delete_confirm(self, token: str):
        """Carry out the deletion the user has just been shown.

        The plan is recomputed against the table as it is *now* and intersected
        with the one that was displayed, so the deletion can only ever be a
        subset of what the user agreed to: a dependency that became needed in
        the meantime drops out instead of being removed unseen.

        The token is single-use, which is what stops a link scrolled back to in
        an old report from deleting anything a second time.
        """
        if self.db is None:
            self._add_log_entry("error", "db_delete_confirm: no database connected.")
            return
        pending = getattr(self, "_pending_deletion", None)
        if not pending or pending["token"] != (token or "").strip():
            # Said in the panel as well as the log: the usual way to get here is
            # clicking a link in a plan that has already been acted on, and a
            # silent refusal is indistinguishable from a broken button.
            message = (
                "## Nothing to delete\n\n"
                "This plan has already been carried out, or was replaced by a "
                "newer one. Press 🗑 again for a fresh plan.\n"
            )
            self._set_mime_output(
                [{"mime_type": "text/markdown", "data": message, "metadata": {}}]
            )
            self._add_log_entry(
                "warning",
                "db_delete_confirm: this deletion has expired — press 🗑 again "
                "to get a fresh plan.",
            )
            return
        self._pending_deletion = None
        try:
            from aiflow.core.db_prune import (
                execute_deletion,
                format_deletion_result,
                plan_deletion,
            )

            approved = {entry["hash"] for entry in pending["plan"]["delete"]}
            rows, storage_path, owner = self._deletion_context()
            fresh = plan_deletion(
                rows, pending["plan"]["root"], storage_path=storage_path, owner=owner
            )
            plan = dict(fresh)
            plan["delete"] = [e for e in fresh["delete"] if e["hash"] in approved]
            # Measured against what was agreed to, not against the fresh plan:
            # the interesting number is how much of the shown deletion is no
            # longer being carried out.
            dropped = len(approved) - len(plan["delete"])

            result = execute_deletion(self.db, plan)

            # The plan is what the panel is currently showing, and a deletion
            # leaves nothing behind to look at, so the outcome has to replace
            # it. Reporting only into the log made a successful deletion and a
            # dead button look exactly the same from where the user was sitting.
            self._set_mime_output(
                [
                    {
                        "mime_type": "text/markdown",
                        "data": format_deletion_result(result, dropped=dropped),
                        "metadata": {},
                    }
                ]
            )

            if result["deleted"]:
                from aiflow.core.db_prune import human_bytes

                self._add_log_entry(
                    "info",
                    f"db_delete_confirm: deleted {len(result['deleted'])} row(s) "
                    f"({', '.join(result['deleted'])}), "
                    f"{len(result['files'])} output file(s) and "
                    f"{len(result.get('cache') or [])} working-directory/queue "
                    f"cache entr(y/ies), freeing "
                    f"{human_bytes(result.get('freed', 0))}.",
                )
            if dropped:
                self._add_log_entry(
                    "info",
                    f"db_delete_confirm: {dropped} row(s) were left alone because "
                    "the plan changed since it was shown.",
                )
            for error in result["errors"]:
                self._add_log_entry("warning", f"db_delete_confirm: {error}")
            if not result["deleted"] and not result["errors"]:
                self._add_log_entry("info", "db_delete_confirm: nothing was deleted.")
            self._push_db_data()
        except Exception as e:
            self._add_log_entry("error", f"db_delete_confirm: {e}")

    def _cmd_db_retry(self, node_index_str: str):
        """Clear a dead job out of the way so the node can be submitted again.

        Only ever the clearing: the dead job's working directory is archived
        beside the cache entry and its input file removed, and then the user
        presses Run.  Starting a three-hour job from a click in a table would
        be too easy to do by accident, and the point of the whole change is
        that resubmission is a decision.
        """
        if self.db is None:
            self._add_log_entry("error", "db_retry: no database connected.")
            return
        try:
            from aiflow.core.remote_cache import clear_submission, job_report

            node_hash, cache_dir, label = self._row_cache_location(node_index_str)
            report = job_report(cache_dir, node_hash, label=label)
            if report["verdict"] not in ("failed", "vanished"):
                self._add_log_entry(
                    "warning",
                    f"db_retry: nothing to clear — "
                    f"{self._queue_verdict(cache_dir, node_hash, label)}.",
                )
                return

            outcome = clear_submission(cache_dir, node_hash, report)
            kept = (
                f" The dead job's files are kept in {outcome['archived']}."
                if outcome["archived"]
                else ""
            )
            self._add_log_entry(
                "info",
                f"db_retry: cleared the failed submission of "
                f"'{label or node_hash[:12]}'.{kept} Open it with Recover and "
                f"press Run to submit it again — raise the executor's limits "
                f"first if that is what killed it.",
            )
            self._push_db_data(**getattr(self, "_db_filters", {}))
        except Exception as e:
            self._add_log_entry("error", f"db_retry: {e}")

    def _cmd_db_add_as_group(self, node_index_str: str):
        """Restore the upstream workflow for the DB row at *node_index_str*,
        wrap all its nodes into a single GroupNode, and insert it into the
        current active canvas."""
        if self.db is None:
            self._add_log_entry("error", "db_add_as_group: no database connected.")
            return
        try:
            from aiflow import database

            node_index = int(node_index_str)
            df = self._db_table_dataframe()

            if node_index >= len(df):
                self._add_log_entry(
                    "error",
                    f"db_add_as_group: index {node_index} out of range ({len(df)} rows).",
                )
                return

            node_hash = df["hash"].iloc[node_index]
            _, upstream_graph = database.restore_node_from_database(
                db=self.db, node_hash=node_hash
            )
            group_label = upstream_graph.label or f"Upstream_{node_index}"

            if not upstream_graph.nodes:
                self._add_log_entry(
                    "error", "db_add_as_group: restored graph has no nodes."
                )
                return

            upstream_graph.group_nodes(
                list(upstream_graph.nodes.keys()), group_name=group_label
            )
            gn = next(iter(upstream_graph.nodes.values()))
            self.graph.add_copy(gn)
            self.update_gui()
            self._add_log_entry(
                "info", f"db_add_as_group: added '{gn.label}' to current graph."
            )
        except Exception as e:
            self._add_log_entry("error", f"db_add_as_group: {e}")

    def _open_graph_in_new_tab(self, graph, label: str | None = None) -> None:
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
        # A run in a background tab produced this: add the tab, but leave the
        # user where they are.  Being yanked to a new canvas by a workflow you
        # are not watching is exactly what running two of them has to avoid.
        activate = self.is_front
        main_gui.add_tab(activate=activate)
        opened = main_gui.wf_widgets[-1]
        opened.graph = graph.copy()
        opened.graph.force_module_reload = main_gui.force_module_reload
        if activate:
            main_gui.graph = opened.graph
        self._clear_output()
        self._hide_ipy_output()
        opened.update_gui(export_data=True, sleep_time=0)
        main_gui._broadcast_app_state()
        self._add_log_entry("info", f"Graph added as new tab: {label or graph.label}")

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
            path = expand_user_path(path_str.strip())
            try:
                path = path.resolve()
            except OSError:
                pass
            if path.is_dir():
                # The "back to job report" link in a file view points at the
                # job's working directory, which is the only handle it needs.
                if self._reshow_job_report_for(path):
                    return
            if not path.is_file():
                self._add_log_entry("error", f"open_workflow_file: not a file: {path}")
                return
            if path.suffix != ".py":
                # Snapshot the current output before overwriting it, so the
                # "← back to results" link can restore the tasks DataFrame
                # the user was looking at when they clicked the reasoning link.
                # The label describes where the link *returns to*, which is
                # whatever Output held — never the file being opened over it.
                self._save_output_snapshot()
                self._show_raw_file_content(path)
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

            # The one half of this command that touches the canvas, and so the
            # only half a run has to be protected from.  Reading the file is
            # still worth doing — the source is what the user asked to see.
            if self._run_active:
                self._add_log_entry(
                    "warning",
                    f"open_workflow_file: not loading {path.name} onto the "
                    f"canvas while '{self._run_label}' is running — press Stop "
                    f"first. Showing its source instead.",
                )
                self._show_file_source(path)
                return

            self._add_log_entry("info", f"open_workflow_file: loading {path.name} …")
            graph = _load_workflow(path, force_module_reload=self._force_reload())
            graph.store = self._tab_store(None)
            self._seed_recording(graph)
            if (mismatch := _workflow_name_mismatch(path, graph)) is not None:
                self._add_log_entry("warning", mismatch)
            if not graph.label:
                graph.label = path.parent.name
            self._open_graph_in_new_tab(graph)
        except Exception as e:
            self._add_log_entry("warning", f"open_workflow_file: {e}")
            try:
                self._show_file_source(expand_user_path(path_str.strip()))
            except Exception as inner:
                self._add_log_entry("error", f"open_workflow_file: {inner}")

    def _show_file_source(self, path: pathlib.Path) -> None:
        """Show the source of *path* in the Output panel's (locked) editor."""
        self._cmd_edit_module_file(json.dumps({"file_path": str(path)}))

    def _same_directory(self, a: str, b: pathlib.Path) -> bool:
        """Whether *a* and *b* name the same directory, symlinks aside."""
        if not a:
            return False
        try:
            return pathlib.Path(a).resolve() == b.resolve()
        except OSError:
            return a == str(b)

    def _reshow_job_report_for(self, directory: pathlib.Path) -> bool:
        """Re-render the remembered job report if it belongs to *directory*.

        Returns False when there is nothing to go back to — a link left over
        from an earlier report then falls through to the normal "not a file"
        handling rather than showing a stale, unrelated report.
        """
        last = getattr(self, "_last_job_report", None)
        if not last or not self._same_directory(
            last.get("working_directory", ""), directory
        ):
            return False
        self._show_job_report(last["cache_dir"], last["node_hash"], last["label"])
        return True

    def _job_report_back_link(self, path: pathlib.Path) -> str:
        """A markdown link back to the job report *path* was opened from.

        Empty for any file that did not come out of the current report's
        working directory, so an ordinary text file gets no misleading link.
        """
        last = getattr(self, "_last_job_report", None)
        if not last:
            return ""
        wd = last.get("working_directory", "")
        if not self._same_directory(wd, path.parent):
            return ""
        target = wd.replace("&", "&amp;").replace('"', "&quot;")
        name = last.get("label") or "job report"
        return f'<a href="#" data-pf-open="{target}">← back to {name}</a>\n\n'

    def _save_output_snapshot(self, label: str = "results") -> None:
        """Stash the current Output-panel contents so ``_back_to_output_link``
        can offer a *← back* link after a file is opened over it.

        Only the most recent snapshot is kept (one level of history).  The
        label is embedded in the link text so the user knows what they are
        returning to.
        """
        raw = getattr(self.flow_widget, "output_mime", None)
        if not raw:
            return
        try:
            parts = json.loads(raw)
        except Exception:
            return
        if not parts:
            return
        self._output_snapshot = {"parts": parts, "label": label}

    def _back_to_output_link(self) -> str:
        """Return a ``data-pf-cmd`` anchor that restores the saved snapshot.

        Returns an empty string when no snapshot exists, so callers can
        unconditionally prepend it without producing a broken header.
        """
        snap = getattr(self, "_output_snapshot", None)
        if not snap:
            return ""
        label = snap.get("label") or "results"
        return f'<a href="#" data-pf-cmd="restore_output_snapshot">← back to {label}</a>\n\n'

    def _cmd_restore_output_snapshot(self) -> None:
        """Re-display the output that was showing before a file was opened."""
        snap = getattr(self, "_output_snapshot", None)
        if not snap:
            self._add_log_entry("info", "restore_output_snapshot: nothing to restore.")
            return
        self._hide_ipy_output()
        self._set_mime_output(snap["parts"])

    def _show_raw_file_content(self, path: pathlib.Path) -> None:
        """Display the text content of any file in the output panel."""
        MAX_BYTES = 65_536
        try:
            # Only the first chunk is ever shown, so only the first chunk is
            # read: a job's ``dump.out`` can be gigabytes, and reading one into
            # the kernel to slice 64 kB off it stalls the whole GUI — which
            # looks exactly like a link that does nothing.
            size = path.stat().st_size
            with open(path, "rb") as handle:
                raw = handle.read(MAX_BYTES)
        except OSError as e:
            self._add_log_entry("error", f"open_job_file: cannot read {path.name}: {e}")
            return
        try:
            text = raw.decode("utf-8", errors="replace")
        except Exception:
            text = "(binary file — cannot display)"
        truncated = size > MAX_BYTES
        suffix = "\n\n*(truncated — showing first 64 kB)*" if truncated else ""
        back = self._job_report_back_link(path) or self._back_to_output_link()
        # An empty file is an answer — a job that wrote nothing to ``error.out``
        # is good news — but an empty code block reads as a broken panel.
        body = f"```\n{text}\n```{suffix}" if raw else "*(empty file)*"
        md = f"{back}**`{path.name}`**\n{body}"
        self._hide_ipy_output()
        self._set_mime_output(
            [{"mime_type": "text/markdown", "data": md, "metadata": {}}]
        )
        from aiflow.core.db_prune import human_bytes

        self._add_log_entry(
            "info", f"open_job_file: showing {path.name} ({human_bytes(size)})."
        )

    # -----------------------------------------------------------------------
    # Sidebar query modes
    # -----------------------------------------------------------------------
    #
    # The box offers two modes because sim-atlas's ranking and a substring
    # match genuinely disagree.  Ranking tokenises on ``[a-z0-9]+`` after
    # lowercasing, so ``BuildMgGrainBoundary`` is one token: "grain" does not
    # reach it, while "grainboundary" does (trigram) and "build" does (prefix).
    # Filter is the default because it is the behaviour the sidebar had.

    #: How many hits either mode asks for.  ``search`` defaults to 10
    #: server-side, which would silently truncate the sidebar.
    _SEARCH_LIMIT = 50

    def _cmd_search_catalog(self, payload: str) -> None:
        """Handle ``search_catalog`` from the React sidebar.

        *payload* is JSON — ``{"query", "mode", "caseSensitive", "limit"}``.
        A bare string is read as a filter-mode query, so a frontend built
        before the modes existed keeps working.
        """
        query, mode, case_sensitive, limit = self._parse_search_payload(payload)

        if not query:
            # Clearing the box restores the tree.  Without this, ranking an
            # empty query returns the whole catalog at score 1.0 and the
            # sidebar dumps the library as a flat list.
            self._active_filter = None
            self._filter_matches = {}
            self._clear_results_section()
            self._publish_tree()
            return

        if not self._nodes_indexed():
            # Querying now would import every library on the kernel thread.
            # Defer until the background build is done.
            self._add_log_entry("info", "Indexing the node libraries…")

            def _when_built():
                with self._cmd_lock:
                    self._cmd_search_catalog(payload)

            self._index_nodes(on_done=_when_built)
            return

        if mode == "search":
            self._cmd_search_nodes(query, limit)
        else:
            self._cmd_filter_nodes(query, case_sensitive)

    @staticmethod
    def _parse_search_payload(payload: str) -> tuple:
        """``(query, mode, case_sensitive, limit)`` from a command payload."""
        mode, case_sensitive = "filter", False
        limit = PyironFlowWidget._SEARCH_LIMIT
        try:
            data = json.loads(payload)
        except (json.JSONDecodeError, TypeError):
            data = None
        if isinstance(data, dict):
            query = str(data.get("query") or "").strip()
            mode = "search" if data.get("mode") == "search" else "filter"
            case_sensitive = bool(data.get("caseSensitive"))
            limit = int(data.get("limit") or limit)
        else:
            query = str(payload or "").strip()
        return query, mode, case_sensitive, limit

    def _search_discovery(self, query: str, **kwargs) -> tuple[list, list]:
        """``(entries, failures)`` of ``NodeDiscovery.search``, logged.

        A failure is what went wrong in the search itself: a server that did
        not answer, or libraries that could not be searched.  Discovery's
        other problems (a library that cannot be found, a module that would
        not index) are logged as warnings; they are no failed search.
        """
        discovery = self._discovery()
        try:
            entries = discovery.search(query, **kwargs)
        except Exception as exc:
            entries = []
            problems = [f"{type(exc).__name__}: {exc}"]
            failures = problems
        else:
            problems = discovery.problems()
            failures = [
                p
                for p in problems
                if p.startswith("libraries not searched")
                or any(p.startswith(f"{url}: ") for url in discovery.config.servers)
            ]
        for problem in problems:
            level = "error" if problem in failures else "warning"
            self._add_log_entry(level, f"search_catalog: {problem}")
        return entries, failures

    def _cmd_filter_nodes(self, query: str, case_sensitive: bool) -> None:
        """Narrow the tree to the nodes whose name or path contains *query*.

        Discovery supplies the matching nodes; the tree is then pruned to the
        modules that hold any.  Nothing is appended: a filtered tree *is* the
        result, so a separate results section would duplicate it.
        """
        self._clear_results_section()
        entries, _ = self._search_discovery(
            query,
            mode="contains",
            limit=self._SEARCH_LIMIT,
            case_sensitive=case_sensitive,
        )
        self._active_filter = (query, case_sensitive)
        self._filter_matches = self._matches_by_file(entries)
        self._publish_tree()

    def _matches_by_file(self, entries: list) -> dict:
        """The installed *entries* as ``{resolved module path: [rows]}``.

        A node only a server holds is dropped: a filtered tree row is a file
        the user can open, and such a node has no file behind it.
        """
        roots = {lib.name: lib.root for lib in self._discovery().libraries()}
        by_file: dict = {}
        for entry in entries:
            root = roots.get(entry.library)
            if not entry.installed or root is None:
                continue
            module = entry.import_path.rpartition(".")[0]
            parts = module[len(entry.library) + 1 :].split(".")
            path = root.joinpath(*parts).with_suffix(".py")
            by_file.setdefault(str(path.resolve()), []).append(
                self._node_row(entry, str(path))
            )
        return by_file

    def _cmd_search_nodes(self, query: str, limit: int) -> None:
        """Rank *query* across every library and server; show a flat list.

        Unlike filter mode this does not touch the tree: a ranked list has an
        order the tree cannot express, and a hit need not contain the query at
        all, so hiding the rest of the tree behind it would be misleading.
        """
        self._active_filter = None
        self._filter_matches = {}
        entries, problems = self._search_discovery(query, mode="rank", limit=limit)

        discovery = self._discovery()
        can_use_locally = any(lib.writable for lib in discovery.libraries())
        self._offered = {}
        items = []
        for entry in entries:
            if not entry.import_path or entry.kind == "error":
                continue
            item = self._node_row(
                entry, f"remote::{entry.atlas_id or entry.import_path}"
            )
            # Rendered verbatim: a ranked hit need not contain the query.
            item["nodeType"] = "remote"
            item["origins"] = list(entry.sources)
            if not entry.installed:
                # Not added as it is: the sidebar's dialog offers the install
                # hint, and "use locally" where a custom package can take it
                # and the user can read the source first.
                item.update(
                    installed=False,
                    server=entry.library,
                    installHint=entry.install_hint,
                    canUseLocally=can_use_locally and bool(entry.source),
                    source=entry.source,
                )
                if entry.source:
                    sha = self._source_sha256(entry.source)
                    item["sourceSha256"] = sha
                    self._offered[(entry.library, entry.atlas_id, sha)] = entry
            items.append(item)

        self._set_results_section(self._results_header(query, items, problems), items)
        self._publish_tree()
        self._add_log_entry(
            "info", f"search_catalog: {len(items)} result(s) for '{query}'"
        )

    @staticmethod
    def _results_header(query: str, items: list, problems: list) -> str:
        """The results heading, naming whatever went wrong along the way."""
        if problems:
            return f"⚠ Sim-Atlas Results — search failed ({'; '.join(problems)})"
        if not items:
            return f"🔍 Sim-Atlas Results — no matches for '{query}'"
        origins = sorted({o for item in items for o in item.get("origins", [])})
        if origins:
            return f"🔍 Sim-Atlas Results ({', '.join(origins)})"
        return "🔍 Sim-Atlas Results"

    # -----------------------------------------------------------------------
    # Command dispatcher
    # -----------------------------------------------------------------------

    def dispatch_command(self, command: str, payload: str):
        """Route commands to handlers, one at a time.

        The AI assistant runs on a background thread and edits the same graph
        through :class:`~aiflow.ai.graph_tools.GraphToolContext`, which takes
        this same lock.  Serialising the two keeps a user's drag from
        interleaving with an assistant's ``add_edge`` inside the graph's
        bookkeeping.  It is an ``RLock``, so a handler that dispatches another
        command does not deadlock on itself.

        ``stop`` is answered *before* the lock is taken.  It must never wait on
        anything: the whole point of the command is to end work that may well be
        holding the lock, and a Stop button that blocks until the run it is
        stopping has finished would be no button at all.
        """
        if command == "stop":
            self._cmd_stop_run()
            return
        if command == "answer_interaction":
            # Like stop, it ends a wait, so it must not queue behind the lock.
            self._cmd_answer_interaction(payload)
            return
        with self._cmd_lock:
            self._dispatch_command(command, payload)

    @property
    def _cmd_lock(self) -> threading.RLock:
        """The command lock, created on first use.

        Made lazily rather than in ``__init__`` because widgets are also built
        with ``__new__`` and hand-injected attributes (several test modules do
        this to avoid the Jupyter stack), and such a widget must still be able
        to dispatch a command.
        """
        lock = self.__dict__.get("_cmd_lock_obj")
        if lock is None:
            with _CMD_LOCK_INIT:  # so two threads cannot make two locks
                lock = self.__dict__.setdefault("_cmd_lock_obj", threading.RLock())
        return lock

    def _dispatch_command(self, command: str, payload: str):
        """Route commands to handlers."""
        if self._run_active and _is_blocked_during_run(command):
            self._add_log_entry(
                "warning",
                f"'{command}' is not available while '{self._run_label}' is "
                f"running — press Stop first.",
            )
            return

        # Undo/redo themselves must not be recorded as undoable steps, and
        # they restore the graph directly rather than going through the
        # elif chain below.
        if command == "undo":
            self._cmd_undo()
            return
        if command == "redo":
            self._cmd_redo()
            return

        undo_snapshot = None
        undo_focus = None
        undo_positions = None
        if _is_undoable_command(command):
            undo_snapshot = self._graph_code_snapshot()
            undo_focus = self._focus_for_command(command, payload)
            undo_positions = self._current_frontend_positions()

        # copyNodes/cutNodes/pasteNodes each log their own friendly one-liner
        # once they've actually run (see _cmd_copy_nodes etc. below) — skip
        # the generic raw-JSON line here so the log shows one clear message
        # per action instead of a technical one followed by a nice one.
        if command not in ("copyNodes", "cutNodes", "pasteNodes"):
            self._add_log_entry("info", f"[cmd] '{command}' | '{payload[:80]}'")

        try:
            if command == "refreshGraphView":
                self.update_gui()

            elif command == "refreshTree":
                self._refresh_tree_data()
                self._index_nodes(again=True)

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

            elif command == "toggle_isolate":
                self._cmd_toggle_isolate(payload)

            elif command.startswith("add_portlist_port:"):
                self._cmd_add_portlist_port(command.split(":", 1)[1], payload)

            elif command.startswith("remove_portlist_port:"):
                self._cmd_remove_portlist_port(command.split(":", 1)[1], payload)

            elif command == "renamePort":
                # JSON, not the ":"-delimited scheme: both the old and the new
                # port name are user-supplied and may contain anything.
                try:
                    d = json.loads(payload)
                    self._cmd_rename_port(d["label"], d["oldPort"], d["newPort"])
                except Exception as e:
                    self._add_log_entry("error", f"renamePort: {e}")

            elif command == "get_module_functions":
                self._cmd_get_module_functions(payload)

            elif command == "add_edge":
                try:
                    edge = self._parse_edge_string(payload)
                    self.graph.add_edge(edge)
                    # Rewiring an input invalidates the target's result.
                    self._invalidate_node_status(edge.target)
                    self.update_gui()
                except Exception as e:
                    self._add_log_entry("error", f"add_edge: {e}")

            elif command == "delete_node":
                # One failure must not abandon the rest of the selection, so
                # each label is removed in its own try and the GUI is
                # refreshed once at the end rather than per node.
                removed = False
                for label in self._payload_batch(payload):
                    try:
                        if "::" in label:
                            self._add_log_entry(
                                "info",
                                f"delete_node: ignoring proxy id '{label}'",
                            )
                        else:
                            self._invalidate_node_status(label)
                            self.graph.remove_node(label)
                            removed = True
                    except Exception as e:
                        self._add_log_entry("error", f"delete_node: {e}")
                if removed:
                    self.update_gui()

            elif command == "delete_edge":
                removed = False
                for edge_string in self._payload_batch(payload):
                    try:
                        edge = self._parse_edge_string(edge_string)
                        self._invalidate_node_status(edge.target)
                        self.graph.remove_edge(edge)
                        removed = True
                    except Exception as e:
                        self._add_log_entry("error", f"delete_edge: {e}")
                if removed:
                    self.update_gui()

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
                    self._invalidate_node_status(d["label"])
                    self._check_node_cache_after_input_change(d["label"])
                    if self._widget_depends_on(d["label"], d["handle"]):
                        self.update_gui()  # the slider's range, the options
                except Exception as e:
                    self._add_log_entry("error", f"change_node_value: {e}")

            elif command == "convert_to_code":
                self._cmd_convert_to_code()

            # ── Code editor commands ──────────────────────────────────
            elif command == "applyWorkflowCode":
                self._cmd_apply_workflow_code(payload)

            elif command == "runWorkflowCode":
                self._cmd_run_workflow_code(payload)

            elif command == "validateCode":
                self._cmd_validate_code(payload)

            elif command == "dropNode":
                self._cmd_drop_node(payload)

            elif command == "useNodeLocally":
                self._cmd_use_node_locally(payload)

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

            elif command == "duplicateWorkflowFile":
                self._cmd_duplicate_workflow_file(payload)

            elif command == "treeClipboardCopy":
                name = pathlib.Path(payload).name
                self._add_log_entry(
                    "info", f"Copied '{name}' — press Ctrl+V to duplicate"
                )

            elif command == "editNodeSource":
                if payload in self.graph.nodes:
                    self._dispatch_node_command("source", payload)
                else:
                    from aiflow.core.graph_utils import find_node

                    found, _ = find_node(self.graph, payload)
                    if found:
                        self._dispatch_node_command("source", payload)
                    else:
                        self._add_log_entry(
                            "warning",
                            f"editNodeSource: '{payload}' not found",
                        )

            # ── Panel helpers ─────────────────────────────────────────
            elif command == "clearOutput":
                self._clear_output()
                self._hide_ipy_output()
            elif command == "clearLog":
                self._push_tab_trait("log_data", json.dumps([]))
            elif command == "clearAI":
                # Clear empties the panel; it is not a way to lose the chat.
                # The transcript goes to disk first and stays in the History
                # tab, where it can be loaded back.
                self._ai_autosave()
                self._ai_conversation = None
                self._ai_conversation_named = False
                self._ai_filed_session_dir = None
                self._push_tab_trait("ai_data", json.dumps([]))

            elif command == "ai_send":
                self._cmd_ai_send(payload)
            elif command == "ai_request":
                self._cmd_ai_request(payload)
            elif command == "ai_stop":
                self._cmd_ai_stop()
            elif command == "ai_confirm":
                self._cmd_ai_confirm(payload)
            elif command == "ai_apply_code":
                self._cmd_ai_apply_code(payload)
            elif command == "ai_get_config":
                self._cmd_ai_get_config()
            elif command == "ai_set_config":
                self._cmd_ai_set_config(payload)
            elif command == "ai_list_models":
                self._cmd_ai_list_models(payload)
            elif command == "ai_save_conversation":
                self._cmd_ai_save_conversation(payload)
            elif command == "ai_load_conversation":
                self._cmd_ai_load_conversation(payload)
            elif command == "ai_new_conversation":
                self._cmd_ai_new_conversation()
            elif command == "ai_history":
                self._cmd_ai_history()
            elif command == "ai_delete_conversation":
                self._cmd_ai_delete_conversation(payload)
            elif command == "ai_open_workflow":
                self._cmd_ai_open_workflow(payload)

            elif command == "getSettings":
                self._cmd_get_settings()

            elif command == "updateSettings":
                self._cmd_update_settings(payload)

            elif command == "browse_dir":
                self._cmd_browse_dir(payload)

            elif command == "db_test_connection":
                self._cmd_db_test_connection(payload)

            elif command == "get_credentials":
                self._push_credential_status()

            elif command == "set_credential":
                self._cmd_set_credential(payload)

            elif command == "clear_credential":
                self._cmd_clear_credential(payload)

            elif command == "set_ai_endpoint":
                self._cmd_set_ai_endpoint(payload)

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
                    outstanding=bool(f.get("outstanding", False)),
                    master_hash=str(f.get("master_hash", "") or ""),
                )

            elif command == "db_to_dataframe":
                f = json.loads(payload)
                self._db_to_dataframe(
                    qualname=f.get("qualname", ""),
                    module=f.get("module", ""),
                    user=f.get("user", ""),
                    has_output=bool(f.get("has_output", False)),
                    is_terminal=bool(f.get("is_terminal", False)),
                    outstanding=bool(f.get("outstanding", False)),
                )

            elif command == "db_open_workflow":
                self._cmd_db_open_workflow(payload)

            elif command == "db_add_as_group":
                self._cmd_db_add_as_group(payload)

            elif command == "db_recover":
                self._cmd_db_recover(payload)

            elif command == "db_job_info":
                self._cmd_db_job_info(payload)

            elif command == "db_job_refresh":
                self._cmd_db_job_refresh(payload)

            elif command == "db_job_file":
                self._cmd_db_job_file(payload)

            elif command == "db_retry":
                self._cmd_db_retry(payload)

            elif command == "db_delete_node":
                self._cmd_db_delete_node(payload)

            elif command == "db_delete_confirm":
                self._cmd_db_delete_confirm(payload)

            elif command == "db_collect_ready":
                self._cmd_db_collect_ready(payload)

            elif command == "open_workflow_file":
                self._cmd_open_workflow_file(payload)

            elif command == "restore_output_snapshot":
                self._cmd_restore_output_snapshot()

            elif command == "search_catalog":
                self._cmd_search_catalog(payload)

            elif command == "toggleRecording":
                self._cmd_toggle_recording(payload)

            elif command == "setSaveRoot":
                self._cmd_set_save_root(payload)

            elif command == "createWorkflowDirectory":
                self._cmd_create_workflow_directory(payload)

            elif command == "migrate":
                self._cmd_migrate(payload)

            elif command == "editWorkflowDescription":
                self._cmd_edit_workflow_description()

            elif command == "saveWorkflowDescription":
                self._cmd_save_workflow_description(payload)

            else:
                from aiflow.core.graph_utils import find_node

                found_node, _ = find_node(self.graph, payload)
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

        if undo_snapshot is not None:
            self._record_undo_snapshot(undo_snapshot, undo_focus, undo_positions)

    # -----------------------------------------------------------------------
    # Undo / redo
    # -----------------------------------------------------------------------

    @property
    def _undo_stack(self) -> list:
        return self.__dict__.setdefault("_undo_stack_list", [])

    @property
    def _redo_stack(self) -> list:
        return self.__dict__.setdefault("_redo_stack_list", [])

    def _graph_code_snapshot(self) -> str | None:
        """Generated-code representation of the current graph, or ``None``.

        Reuses the same code-generation path as ``saveFlow``/``convert_to
        code`` — it is already the round-trippable serialisation of a graph
        (see ``Graph.save_as_code`` / ``Graph.load_from_code``), so undo/redo
        piggybacks on it rather than inventing a second graph format. Returns
        ``None`` (instead of raising) when codegen fails on the current graph
        state, so a command that leaves the graph in some yet-unsupported
        shape can still run — it simply won't be undoable.
        """
        try:
            from aiflow.core.graph_to_workflow import graph_to_workflow_code

            return graph_to_workflow_code(self.graph)
        except Exception as e:
            self._add_log_entry("warning", f"undo: could not snapshot graph: {e}")
            return None

    def _focus_for_command(self, command: str, payload: str) -> dict | None:
        """Where on the canvas *command* visibly lands, for undo/redo to jump
        back to.

        A graph with many nodes makes an undone/redone edit easy to miss —
        the node it touched may be scrolled off-screen, and even once
        visible a one-character value change in a small input is easy to
        miss entirely. Rather than diff the before/after graphs to guess what
        moved, this reads the target straight out of the command that is
        about to run — it already names the node (and often the port)
        directly. Best-effort: whole-graph replacements (clearFlow,
        loadWorkflow, applyWorkflowCode, ...) and multi-target commands with
        no clear single target return ``None``, and the frontend just leaves
        the viewport alone for those.
        """
        try:
            if command == "change_node_value":
                d = json.loads(payload)
                return {"node": d["label"], "port": d.get("handle")}
            if command in ("delete_node", "toggle_isolate"):
                # A batch deleting several nodes has no one node to pan to.
                batch = self._payload_batch(payload)
                if len(batch) != 1:
                    return None
                label = batch[0]
                return {"node": label} if label and "::" not in label else None
            if command in ("add_edge", "delete_edge"):
                batch = self._payload_batch(payload)
                if len(batch) != 1:
                    return None
                edge = self._parse_edge_string(batch[0])
                return {"node": edge.target, "port": edge.targetHandle}
            if command == "renameNode":
                d = json.loads(payload)
                return {"node": d.get("oldLabel")}
            if command == "renamePort":
                d = json.loads(payload)
                return {"node": d.get("label"), "port": d.get("oldPort")}
            if command.startswith("toggle_reserved_port:"):
                return {"node": payload}
            if command.startswith(("add_portlist_port:", "remove_portlist_port:")):
                return {"node": payload}
            if command in ("pasteNodes", "cutNodes"):
                nodes = json.loads(payload).get("nodes", [])
                if nodes:
                    return {"node": nodes[0].get("id")}
        except Exception:
            return None
        return None

    def _current_frontend_positions(self) -> dict:
        """The canvas position of every node, as the frontend last reported
        it — ``{node_id: {"x": ..., "y": ...}}``.

        ``self.flow_widget.nodes`` is the same traitlet the canvas already
        keeps in sync on every drag (``onNodesChangeHandler`` in App.tsx) and,
        since the auto-layout fix, on every auto-layout pass too — so reading
        it here captures *exactly* what the user was looking at, layout and
        all, immediately before the edit about to run. That is what makes
        undo able to put a deleted node back not just into existence but into
        the arrangement it was part of, instead of some fresh guess at where
        it belongs. Best-effort: returns ``{}`` on anything unparsable, which
        the frontend treats as "no snapshot available" and falls back to its
        own last-known positions.
        """
        try:
            raw = self.flow_widget.nodes
            if not raw or raw == "[]":
                return {}
            return {
                n["id"]: n["position"]
                for n in json.loads(raw)
                if isinstance(n, dict) and isinstance(n.get("position"), dict)
            }
        except Exception:
            return {}

    def _record_undo_snapshot(
        self, before: str, focus: dict | None, positions: dict
    ) -> None:
        """Push *(before, focus, positions)* onto the undo stack if the
        command actually changed anything, and drop the redo stack — a fresh
        edit invalidates whatever was ahead of it."""
        after = self._graph_code_snapshot()
        if after is None or after == before:
            return
        stack = self._undo_stack
        stack.append((before, focus, positions))
        del stack[:-_MAX_UNDO_HISTORY]
        self._redo_stack.clear()

    def _restore_graph_from_code(self, code: str) -> None:
        from aiflow.core.workflow_to_graph import workflow_code_to_graph

        new_graph = workflow_code_to_graph(
            code, force_module_reload=self._force_reload()
        )
        new_graph.label = self.graph.label
        new_graph.store = self._tab_store(self.graph.store)
        self._seed_recording(new_graph)
        self.graph = new_graph
        if self.main_widget is not None:
            self.main_widget.graph = new_graph

    def _cmd_undo(self) -> None:
        if not self._undo_stack:
            self._add_log_entry("info", "Nothing to undo.")
            return
        current_code = self._graph_code_snapshot()
        current_positions = self._current_frontend_positions()
        snapshot, focus, positions = self._undo_stack.pop()
        try:
            self._restore_graph_from_code(snapshot)
        except Exception as e:
            self._add_log_entry("error", f"Undo failed: {e}")
            self._undo_stack.append((snapshot, focus, positions))
            return
        if current_code is not None:
            self._redo_stack.append((current_code, focus, current_positions))
        self._add_log_entry("info", "Undo.")
        self.update_gui(source="undo", focus=focus, positions=positions)

    def _cmd_redo(self) -> None:
        if not self._redo_stack:
            self._add_log_entry("info", "Nothing to redo.")
            return
        current_code = self._graph_code_snapshot()
        current_positions = self._current_frontend_positions()
        snapshot, focus, positions = self._redo_stack.pop()
        try:
            self._restore_graph_from_code(snapshot)
        except Exception as e:
            self._add_log_entry("error", f"Redo failed: {e}")
            self._redo_stack.append((snapshot, focus, positions))
            return
        if current_code is not None:
            self._undo_stack.append((current_code, focus, current_positions))
        self._add_log_entry("info", "Redo.")
        self.update_gui(source="redo", focus=focus, positions=positions)

    # -----------------------------------------------------------------------
    # Settings commands
    # -----------------------------------------------------------------------

    def _cmd_get_settings(self):
        if self.main_widget is None:
            return
        try:
            payload = self.main_widget.get_settings().to_dict()
            # The panel edits the database together with the GUI's own
            # settings, and starts an empty form from ``db_defaults``.
            database = self.main_widget.database_config
            payload["database"] = database.to_dict() if database.enabled else None
            # The panel needs to know whether a password is stored for the
            # configured connection, but never the password itself.
            payload["database_password"] = self._db_password_status(database)
            payload["db_defaults"] = self._db_defaults()
            payload["discovery"] = dataclasses.asdict(DiscoveryConfig.load())
            self.flow_widget.settings_data = json.dumps(payload)
        except Exception as e:
            self._add_log_entry("error", f"Failed to get settings: {e}")

    @staticmethod
    def _db_defaults() -> dict:
        """Starting values for an empty database form.

        A local PostgreSQL install made by the usual macOS/Homebrew route has a
        role and a database named after the operating-system account, which is
        what the notebooks assume too (``user = <os user>``, ``database =
        user``).  Offering that instead of two blank fields saves the user from
        typing their own name — and from mistyping it, which surfaces as the
        unhelpful ``role "..." does not exist``.
        """
        try:
            import getpass

            user = getpass.getuser()
        except Exception:
            user = ""
        return {
            "host": "localhost",
            "port": 5432,
            "user": user,
            "database": user,
            "table_name": "nodes",
        }

    @staticmethod
    def _db_password_status(database) -> dict:
        """Presence/origin of the stored password for *database* (never its value)."""
        if not database.enabled:
            return {"present": False, "source": "none"}
        try:
            return secrets.status(database.password_slot())
        except Exception:
            return {"present": False, "source": "none"}

    def _push_settings_status(self, kind: str, status: str, message: str, **extra):
        """Answer one settings action on the ``settings_status`` traitlet.

        ``kind`` identifies which control asked (``db_test``, ``credential``,
        ``save``), so the form can put the answer next to the right button
        instead of showing every verdict in one place.  A nonce is included
        because two identical verdicts in a row must still register as a
        traitlet change.
        """
        self.flow_widget.settings_status = json.dumps(
            {
                "kind": kind,
                "status": status,
                "message": message,
                "nonce": time.time(),
                **extra,
            }
        )

    def _cmd_update_settings(self, payload: str):
        """Apply the settings the panel sent, and any password riding with them.

        The payload is either a bare settings dict or the envelope
        ``{"settings": {...}, "db_password": "..."}``.  The Save button uses the
        envelope because the password *cannot* travel as a second command:
        ipywidgets throttles widget sync messages to one in flight and merges
        everything after that into a buffer keyed by attribute name, so two
        writes to ``commands`` in one tick collapse into the last one whenever
        anything is still in flight — which it is right after "Test
        connection".  The password was the one that got dropped, which saved
        the connection settings with no password and left the database
        unattached.
        """
        if self.main_widget is None:
            return
        try:
            from aiflow.database.settings import DatabaseSettings

            from .settings_manager import ControlSettings, validate_settings

            raw = json.loads(payload)
            db_password = ""
            if isinstance(raw, dict) and "settings" in raw:
                db_password = str(raw.get("db_password") or "")
                raw = raw.get("settings") or {}
            if db_password:
                # `commands` is synced and can be saved with the notebook, so
                # the secret leaves it as soon as it has been read.
                self._clear_command_channel()

            settings = ControlSettings.from_dict(raw)
            database = DatabaseSettings.from_dict(raw.get("database"))
            # Absent from an older panel: leave the saved section alone.
            fields = raw.get("discovery")
            discovery = (
                DiscoveryConfig(
                    libraries=fields.get("libraries", ()),
                    servers=fields.get("servers", ()),
                    custom_nodes=fields.get("custom_nodes", ""),
                )
                if isinstance(fields, dict)
                else None
            )

            # Before update_settings, so the connect below uses the new
            # password rather than whatever was stored previously.
            cred_status, cred_message = "", ""
            if db_password and database.enabled:
                cred_status, cred_message = _stored_verdict(
                    secrets.store(database.password_slot(), db_password),
                    "the database password",
                    "PGPASSWORD",
                )
                self._add_log_entry(
                    "info" if cred_status == "ok" else cred_status, cred_message
                )

            db_ok, db_message = self.main_widget.update_settings(
                settings, database, discovery
            )
            self._cmd_get_settings()
            self._refresh_tree_data()
            self.update_gui()
            self.main_widget._broadcast_app_state()

            _, warnings_list = validate_settings(settings, database, discovery)
            for warning in warnings_list:
                self._add_log_entry("warning", f"Settings: {warning}")

            if not db_ok:
                self._add_log_entry("error", f"Settings: {db_message}")
                self._push_settings_status(
                    "save", "error", db_message, warnings=warnings_list
                )
            else:
                # A password that could only be kept somewhere exposed or
                # temporary is worth saying even when everything connected.
                message = db_message or "Settings saved."
                status = "warning" if warnings_list else "ok"
                if cred_status in ("warning", "error"):
                    message = f"{message} {cred_message}"
                    status = cred_status
                self._push_settings_status(
                    "save",
                    status,
                    message,
                    warnings=warnings_list,
                )
        except Exception as e:
            self._add_log_entry("error", f"Failed to update settings: {e}")
            self._push_settings_status("save", "error", f"Failed to save: {e}")

    # -----------------------------------------------------------------------
    # Directory browser (settings path pickers)
    # -----------------------------------------------------------------------

    def _cmd_browse_dir(self, payload: str):
        """List the subdirectories of one directory for a path picker.

        Reuses ``get_file_tree`` with files switched off and depth
        capped at one level, so this is a listing rather than a walk of a tree
        that could be enormous.
        """
        field = ""
        try:
            request = json.loads(payload) if payload.strip().startswith("{") else {}
            field = str(request.get("field", ""))
            raw = str(request.get("path", "") or "")

            target = expand_user_path(raw) if raw else pathlib.Path.home()
            error = ""
            if not target.exists():
                error = f"{target} does not exist"
                target = pathlib.Path.home()
            elif not target.is_dir():
                # Handed a file (e.g. a path field pointing at a .py module) —
                # browsing its directory is what the user meant.
                target = target.parent

            target = target.resolve()
            entries = get_file_tree(
                str(target),
                include_files=False,
                max_depth=1,
            )
            dirs = sorted(
                (
                    {"name": e["name"], "path": e["path"]}
                    for e in entries
                    if e.get("type") == "directory"
                ),
                key=lambda d: d["name"].lower(),
            )
            parent = str(target.parent) if target.parent != target else ""
            self.flow_widget.browse_data = json.dumps(
                {
                    "field": field,
                    "path": str(target),
                    "parent": parent,
                    "dirs": dirs,
                    "error": error,
                    "nonce": time.time(),
                }
            )
        except Exception as e:
            self._add_log_entry("error", f"browse_dir failed: {e}")
            self.flow_widget.browse_data = json.dumps(
                {
                    "field": field,
                    "path": "",
                    "parent": "",
                    "dirs": [],
                    "error": str(e),
                    "nonce": time.time(),
                }
            )

    # -----------------------------------------------------------------------
    # Database connection test
    # -----------------------------------------------------------------------

    def _cmd_db_test_connection(self, payload: str):
        """Try the draft connection and report back, without changing anything.

        The password may come with the request (the user just typed it and has
        not saved it yet) or from the keyring.  Either way it is dropped as
        soon as the attempt is over, and the command channel is cleared so the
        typed value does not linger in the widget's synced state.
        """
        try:
            from aiflow.database.settings import (
                DatabaseConnectError,
                DatabaseSettings,
                test_connection,
            )

            request = json.loads(payload)
            cfg = DatabaseSettings.from_dict(request.get("database"))
            password = request.get("password") or None
        except Exception as e:
            self._clear_command_channel()
            self._push_settings_status("db_test", "error", f"Unreadable request: {e}")
            return

        self._clear_command_channel()

        if not cfg.enabled:
            self._push_settings_status(
                "db_test", "error", "Select a database type first."
            )
            return
        try:
            if password is None:
                password, _ = secrets.get(cfg.password_slot())
            message = test_connection(cfg, password)
            self._push_settings_status("db_test", "ok", message)
        except DatabaseConnectError as e:
            self._push_settings_status("db_test", "error", str(e))
        except Exception as e:  # pragma: no cover - driver-specific
            self._push_settings_status("db_test", "error", f"Test failed: {e}")

    # -----------------------------------------------------------------------
    # Credentials
    # -----------------------------------------------------------------------

    def _clear_command_channel(self) -> None:
        """Blank the ``commands`` traitlet after it carried a secret.

        ``commands`` is synced and can be persisted with the notebook's widget
        state; a typed API key must not survive there.  The observer ignores an
        empty value, so writing one is inert.
        """
        try:
            self.flow_widget.commands = ""
        except Exception:
            pass

    def _push_credential_status(self):
        """Push presence/origin of every credential — never a value."""
        try:
            from aiflow.ai.harness import available_harnesses
            from aiflow.core.settings import load_section

            endpoint = load_section(ai_settings.SECTION)
            self.flow_widget.settings_status = json.dumps(
                {
                    "kind": "credentials",
                    "status": "ok",
                    "message": "",
                    "nonce": time.time(),
                    "slots": {
                        name: secrets.status(slot)
                        for name, slot in _SECRET_SLOTS.items()
                    },
                    "openai_base_url": endpoint.get("openai_base_url", "")
                    or _default_openai_base_url(),
                    # Each installed engine, with why it cannot run ("" if it can).
                    "harnesses": {
                        name: harness.available()
                        for name, harness in available_harnesses().items()
                    },
                    "keyring_writable": secrets.keyring_available(),
                }
            )
        except Exception as e:
            self._add_log_entry("error", f"Failed to read credentials: {e}")

    def _cmd_set_credential(self, payload: str):
        try:
            request = json.loads(payload)
            slot = str(request.get("slot", ""))
            value = str(request.get("value", "") or "").strip()
        except Exception as e:
            self._clear_command_channel()
            self._push_settings_status(
                "credential", "error", f"Unreadable request: {e}"
            )
            return

        self._clear_command_channel()

        if slot == _DB_PASSWORD_SLOT:
            self._set_db_password(request.get("database"), value)
            return

        if slot not in _SECRET_SLOTS:
            self._push_settings_status("credential", "error", f"Unknown slot {slot!r}")
            return
        if not value:
            self._push_settings_status("credential", "error", "No value given.")
            return
        stored = secrets.store(_SECRET_SLOTS[slot], value)
        env_vars = _SECRET_SLOTS[slot].env_vars
        status, message = _stored_verdict(
            stored,
            _slot_label(slot),
            env_vars[0] if env_vars else "the matching variable",
        )
        self._add_log_entry("info" if status == "ok" else status, message)
        self._push_settings_status("credential", status, message, slot=slot)
        self._push_credential_status()

    def _set_db_password(self, db_data, value: str) -> None:
        """Store the password for the connection *db_data* describes.

        Keyed by the connection identity rather than by a fixed slot name, so
        two databases do not overwrite each other's password — which is why
        this cannot go through :data:`_SECRET_SLOTS` like the API keys do.
        """
        from aiflow.database.settings import DatabaseSettings

        cfg = DatabaseSettings.from_dict(db_data)
        if not cfg.enabled:
            self._push_settings_status(
                "credential",
                "error",
                "Configure the database before saving a password.",
                slot=_DB_PASSWORD_SLOT,
            )
            return

        if not value:
            secrets.clear(cfg.password_slot())
            self._push_settings_status(
                "credential",
                "ok",
                "Database password cleared.",
                slot=_DB_PASSWORD_SLOT,
            )
            # Re-push settings so the panel's "stored / not set" line follows.
            self._cmd_get_settings()
            return

        stored = secrets.store(cfg.password_slot(), value)
        status, message = _stored_verdict(stored, "the database password", "PGPASSWORD")
        self._add_log_entry("info" if status == "ok" else status, message)
        self._push_settings_status(
            "credential", status, message, slot=_DB_PASSWORD_SLOT
        )
        if status == "error":
            return
        self._cmd_get_settings()
        self._reconnect_if_only_the_password_changed(cfg)

    def _reconnect_if_only_the_password_changed(self, cfg) -> None:
        """Re-open the connection when a new password is all that is new.

        ``PyironFlow.update_settings`` reconnects only when the *config*
        differs, and the password is not part of it — so a user who fixes a
        wrong password without touching host/database/user would otherwise save
        it, see "stored in the keyring", and keep the failing connection. When
        the config did change too, the ``updateSettings`` that follows this
        command handles the reconnect, and doing it here as well would attempt
        the old config with the new password first.
        """
        main = self.main_widget
        if main is None or cfg != getattr(main, "database_config", None):
            return
        try:
            ok, message = main._apply_database_config(cfg)
        except Exception as e:  # pragma: no cover - driver-specific
            ok, message = False, str(e)
        if not ok:
            self._add_log_entry("error", f"Database: {message}")
            self._push_settings_status(
                "credential", "error", message, slot=_DB_PASSWORD_SLOT
            )

    def _cmd_clear_credential(self, payload: str):
        try:
            request = json.loads(payload)
            slot = str(request.get("slot", ""))
        except Exception as e:
            self._push_settings_status(
                "credential", "error", f"Unreadable request: {e}"
            )
            return

        if slot == _DB_PASSWORD_SLOT:
            self._set_db_password(request.get("database"), "")
            return

        if slot not in _SECRET_SLOTS:
            self._push_settings_status("credential", "error", f"Unknown slot {slot!r}")
            return
        secrets.clear(_SECRET_SLOTS[slot])
        status = secrets.status(_SECRET_SLOTS[slot])
        if status["present"]:
            # Still resolvable, which can only mean the environment supplies it.
            self._push_settings_status(
                "credential",
                "warning",
                f"Removed from the keyring, but {status['source'].removeprefix('env:')} "
                "is still set in this process's environment.",
                slot=slot,
            )
        else:
            self._push_settings_status(
                "credential", "ok", f"{_slot_label(slot)} cleared.", slot=slot
            )
        self._push_credential_status()

    def _cmd_set_ai_endpoint(self, payload: str):
        """Store the OpenAI-compatible base URL (not a secret)."""
        try:
            from aiflow.ai.settings import set_api_base

            url = str(json.loads(payload).get("openai_base_url", "") or "").strip()
            set_api_base(url)
            self._push_settings_status(
                "credential",
                "ok",
                f"Endpoint set to {url}" if url else "Endpoint reset to the default.",
            )
            self._push_credential_status()
        except Exception as e:
            self._push_settings_status("credential", "error", f"Failed to save: {e}")

    # -----------------------------------------------------------------------
    # Code editor command implementations
    # -----------------------------------------------------------------------

    def _cmd_apply_workflow_code(self, code: str):
        try:
            from aiflow.core.workflow_to_graph import workflow_code_to_graph

            new_graph = workflow_code_to_graph(
                code,
                force_module_reload=self._force_reload(),
            )
            new_graph.label = self.graph.label
            new_graph.store = self._tab_store(self.graph.store)
            self.graph = new_graph
            self._seed_recording(self.graph)
            if self.main_widget is not None:
                self.main_widget.graph = new_graph
                self.main_widget._broadcast_app_state()

            self._add_log_entry("info", "Workflow code applied successfully.")
            self._clear_output()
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

    def roundtrip_workflow(self, directory) -> str:
        """Store the canvas as code under *directory*, load it back, keep it.

        Returns ``""`` when the workflow came back, otherwise the reason it did
        not.  The stored file is regenerated from the graph rather than copied
        from whatever source built it, so this is the first moment anything the
        nodes rely on but the graph does not carry — a constant defined beside
        them, say — goes missing.  It is also how the user will meet the
        workflow again, which is why the reloaded graph, not the applied one,
        is what stays on the canvas.

        ``_loaded_from_path`` is deliberately left alone: *directory* is
        scratch space, and Save must keep pointing at the user's own folder.
        """
        path = pathlib.Path(directory) / f"{self.graph.label or 'workflow'}.py"
        try:
            self.graph.save_as_code(path)
        except Exception as e:
            self._add_log_entry("error", f"[roundtrip] could not store: {e}")
            return f"The workflow could not be stored as code: {e}"

        try:
            reloaded = _load_workflow(path, force_module_reload=self._force_reload())
        except Exception as e:
            self._add_log_entry("error", f"[roundtrip] reload failed: {e}")
            self._add_log_entry("error", traceback.format_exc()[:600])
            return str(e) or repr(e)

        reloaded.label = self.graph.label
        reloaded.store = self._tab_store(self.graph.store)
        self.graph = reloaded
        if self.main_widget is not None:
            self.main_widget.graph = reloaded
            self.main_widget._broadcast_app_state()
        self._add_log_entry("info", f"[roundtrip] stored and reloaded ← {path}")
        self._show_workflow_description()
        self.update_gui()
        return ""

    def _cmd_run_workflow_code(self, payload: str):
        try:
            opts = json.loads(payload)
            code = opts.get("code", "")
            mode = opts.get("mode", "graph")

            if not code.strip():
                self._add_log_entry("warning", "runWorkflowCode: empty code")
                return

            if mode == "graph":
                from aiflow.core.workflow_to_graph import workflow_code_to_graph

                self._clear_output()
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

                # The code is loaded here, on the main thread; the graph runs
                # off it, where a node can ask and Stop can end the wait.
                try:
                    buf = io.StringIO()
                    with contextlib.redirect_stdout(buf):
                        graph = workflow_code_to_graph(
                            code, force_module_reload=self._force_reload()
                        )
                except Exception as e:
                    self._show_code_run_failure(f"Execution failed: {e}")
                    return

                def run(cancel):
                    with contextlib.redirect_stdout(buf):
                        return graph.run(cancel=cancel)

                def report(run_result, failure, cancelled, execution_time):
                    if cancelled:
                        msg = f"Run stopped by user after {execution_time:.2f}s."
                        self._add_log_entry("info", msg)
                        self._set_mime_output(
                            [
                                {
                                    "mime_type": "text/plain",
                                    "data": f"⏹ {msg}",
                                    "metadata": {},
                                }
                            ]
                        )
                        self._hide_ipy_output()
                    elif failure is not None:
                        self._show_code_run_failure(
                            f"Execution failed: Graph execution failed: {failure[0]}",
                            failure[1],
                        )
                    else:
                        self._show_graph_run(
                            graph, run_result, buf.getvalue(), execution_time
                        )

                self._run_in_background(graph.label, run, report)
                return

            else:  # script mode
                self._clear_output()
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
                    # A script runs on the kernel's own thread, where the
                    # browser's answer could never be delivered.
                    with (
                        contextlib.redirect_stdout(buf),
                        use_host(_CannotAsk()),
                    ):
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
                            self._add_log_entry(
                                "info",
                                "[nglview] HTML export succeeded, rendering in Output panel.",
                            )
                            if parts:
                                self._set_mime_output(parts)
                            self._set_mime_output(
                                [
                                    {
                                        "mime_type": "application/x-widget-html",
                                        "data": html,
                                        "metadata": {},
                                    }
                                ]
                            )
                            self._hide_ipy_output()
                            return
                        else:
                            self._add_log_entry(
                                "warning",
                                f"[nglview] HTML export failed, falling back to ipy_output: {err}",
                            )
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

    def _show_code_run_failure(self, msg: str, tb: str | None = None) -> None:
        """Show a failed run of the Flow panel's code in the Output panel."""
        self._add_log_entry("error", msg)
        self._set_mime_output(
            [
                {
                    "mime_type": "text/plain",
                    "data": f"{msg}\n\n{tb or traceback.format_exc()}",
                    "metadata": {"error": True},
                }
            ]
        )

    def _show_graph_run(
        self, graph, run_result, stdout_output: str, execution_time: float
    ) -> None:
        """Show the result of running the Flow panel's code as a graph."""
        run_result = _shown_result(graph, run_result)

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
                    self._add_log_entry(
                        "info",
                        "[nglview] HTML export succeeded, rendering in Output panel.",
                    )
                    if parts:
                        self._set_mime_output(parts)
                    self._set_mime_output(
                        [
                            {
                                "mime_type": "application/x-widget-html",
                                "data": html,
                                "metadata": {},
                            }
                        ]
                    )
                    self._hide_ipy_output()
                    return
                else:
                    self._add_log_entry(
                        "warning",
                        f"[nglview] HTML export failed, falling back to ipy_output: {err}",
                    )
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

    def _cmd_validate_code(self, code: str):
        try:
            from aiflow.core.workflow_to_graph import workflow_code_to_graph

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

        self._push_tab_trait("output_data", json.dumps({"validate_result": result}))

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
        """Save the node editor's code.

        A file in a workflow root is a workflow and is applied as one.  Any
        other file must be a module of the custom package, written through
        ``NodeDiscovery.write_module``; anything else is refused.
        """
        try:
            opts = json.loads(payload)
            code = opts["code"]
            file_path = pathlib.Path(opts["file_path"])
            node_name = opts.get("node_name", "")
            add_to_g = opts.get("add_to_graph", False)

            if file_path.is_absolute() and any(
                file_path.resolve().is_relative_to(root)
                for root in self._allowed_workflow_roots()
            ):
                file_path.parent.mkdir(parents=True, exist_ok=True)
                file_path.write_text(code, encoding="utf-8")
                self._add_log_entry("info", f"saveNodeSource: written → {file_path}")
                self._cmd_apply_workflow_code(code)
                return

            target = self._custom_target(file_path, "saveNodeSource")
            if target is None:
                return
            library, name = target
            fqn = self._discovery().write_module(name, code)
            self._add_log_entry("info", f"saveNodeSource: written → {fqn}")

            try:
                self._import_fresh(fqn)
                self._add_log_entry("info", f"saveNodeSource: imported '{fqn}'")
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

            self._after_node_write(self._module_file(library, name))

        except Exception as e:
            self._add_log_entry("error", f"saveNodeSource: {e}")
            self._add_log_entry("error", traceback.format_exc()[:600])

    def _cmd_new_node_template(self, payload: str):
        try:
            opts = json.loads(payload) if payload.strip() else {}
            file_path = opts.get("file_path", "")

            template = (
                "from aiflow.core import as_function_node\n"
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
                full_code = (
                    "from aiflow.core import as_function_node\n" + new_func_template
                )
            elif "as_function_node" not in existing_code:
                full_code = (
                    existing_code.rstrip()
                    + "\nfrom aiflow.core import as_function_node\n"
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
                            "read_only": not self._editor_may_save(file_path),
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
                            "read_only": not self._editor_may_save(file_path),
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

            target = self._custom_target(file_path, "deleteNodeFromFile")
            if target is None:
                return
            library, name = target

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

            fqn = self._discovery().write_module(name, new_source)
            self._add_log_entry(
                "info",
                f"deleteNodeFromFile: removed '{node_name}' from "
                f"'{file_path.name}' (lines {first_line}–{end_line})",
            )

            if fqn in sys.modules:
                try:
                    self._import_fresh(fqn)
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

            self._after_node_write(self._module_file(library, name))

        except Exception as e:
            self._add_log_entry("error", f"deleteNodeFromFile: {e}")
            self._add_log_entry("error", traceback.format_exc()[:600])

    def _cmd_create_node_directory(self, payload: str):
        """Create a package in the custom package (``NodeDiscovery.create_package``)."""
        try:
            opts = json.loads(payload)
            name = opts["name"].strip()
            if not name:
                self._add_log_entry("warning", "createNodeDirectory: empty name")
                return
            if not name.isidentifier():
                self._add_log_entry(
                    "error",
                    f"createNodeDirectory: '{name}' is not a package name — refused",
                )
                return
            target = self._custom_target(
                opts["parent_path"], "createNodeDirectory", root=True
            )
            if target is None:
                return
            package = ".".join(filter(None, [target[1], name]))
            created = self._discovery().create_package(package)
            self._add_log_entry("info", f"Created package: {created}")
            self._after_node_write()
        except Exception as e:
            self._add_log_entry("error", f"createNodeDirectory: {e}")

    def _cmd_create_node_module(self, payload: str):
        """Create a node module in the custom package
        (``NodeDiscovery.write_module``)."""
        try:
            opts = json.loads(payload)
            name = opts["name"].strip().removesuffix(".py")
            if not name.isidentifier():
                self._add_log_entry(
                    "error",
                    f"createNodeModule: '{name}' is not a module name — refused",
                )
                return
            target = self._custom_target(
                opts["dir_path"], "createNodeModule", root=True
            )
            if target is None:
                return
            library, package = target
            module = ".".join(filter(None, [package, name]))
            if self._module_file(library, module).exists():
                self._add_log_entry(
                    "warning",
                    f"createNodeModule: '{name}.py' already exists",
                )
                return
            created = self._discovery().write_module(
                module,
                f'"""\n{name} — node functions.\n"""\n'
                f"from aiflow.core import as_function_node\n",
            )
            self._add_log_entry("info", f"Created module: {created}")
            self._after_node_write()
        except Exception as e:
            self._add_log_entry("error", f"createNodeModule: {e}")

    def _cmd_drop_node(self, payload: str):
        """Add the node a sidebar row was dropped as: by its import path.

        A node of a server that is not installed is never added from here:
        the sidebar asks first, and adds it through ``useNodeLocally``.  Any
        source in *payload* is ignored.
        """
        opts: dict = {}
        try:
            opts = json.loads(payload)
            import_path = opts.get("import_path", "")
            name = opts.get("name", "")
            x = float(opts.get("x", 100))
            y = float(opts.get("y", 100))
            if not name or not import_path:
                self._add_log_entry("warning", "dropNode: missing name or import_path")
                return
            self._add_log_entry("info", f"dropNode: '{name}' at ({x:.0f},{y:.0f})")
            self.add_node(f"{import_path}:{name}", name, position={"x": x, "y": y})
        except Exception as e:
            self._add_log_entry("error", f"dropNode failed: {e}")
            self._add_log_entry("error", traceback.format_exc()[:400])
            self._show_cannot_add(opts.get("name", "?"), str(e))

    def _cmd_use_node_locally(self, payload: str):
        """Use a server's node locally, which the user has just confirmed in
        the sidebar's dialog, and add it to the canvas.

        *payload* names the node the dialog showed (``server``, ``atlas_id``,
        ``source_sha256``, optionally ``x``, ``y``).  What is written is the
        source of the search entry it names (``self._offered``), so the
        user consented to exactly that code; nothing is fetched again, and no
        source comes from the frontend.
        """
        opts: dict = {}
        try:
            opts = json.loads(payload)
            key = (opts["server"], opts["atlas_id"], opts["source_sha256"])
            entry = self._offered.get(key)
            if entry is None:
                raise LookupError(
                    "this search result is no longer offered; search again"
                )
            import_path = self._discovery().use_locally(entry, consent=True)
            self._add_log_entry("info", f"useNodeLocally: {import_path}")
            self._after_node_write()
            position = {"x": float(opts.get("x", 100)), "y": float(opts.get("y", 100))}
            self.add_node(f"{import_path}:{entry.name}", entry.name, position=position)
        except (Exception, SystemExit) as e:  # a source may exit at import
            self._add_log_entry("error", f"useNodeLocally failed: {e!r}")
            hint = opts.get("install_hint", "")
            self._show_cannot_add(
                opts.get("name", "?"),
                f"{e}" + (f"\n\nInstall it instead: {hint}" if hint else ""),
            )

    @staticmethod
    def _source_sha256(source: str) -> str:
        return hashlib.sha256(source.encode()).hexdigest()

    def _show_cannot_add(self, name: str, reason: str) -> None:
        self._set_mime_output(
            [
                {
                    "mime_type": "text/plain",
                    "data": f"Cannot add node '{name}'\n\n{reason}",
                    "metadata": {"error": True},
                }
            ]
        )

    def _clone_node_for_paste(self, node: Node) -> Node:
        """Duplicate ``node`` (type, function/state, and current port
        values) as a standalone ``Node`` not yet attached to any graph: the
        caller (paste) adds the clone into the *existing* graph.
        """
        if isinstance(node, GroupNode):
            return node.copy(name=node.label)
        return node.copy(detached=True)

    def _clipboard_owner(self):
        """The object that actually holds ``_clipboard_nodes`` /
        ``_clipboard_edges``.

        Each open tab is a separate ``PyironFlowWidget`` with its own
        ``graph``; storing the clipboard on ``self`` would make it
        invisible to a Paste issued after switching tabs. ``main_widget``
        (the shared ``PyironFlow`` coordinator) is common to every tab, so
        the clipboard lives there instead. Falls back to ``self`` when
        there is no ``main_widget`` (e.g. a widget built standalone in
        tests).
        """
        return getattr(self, "main_widget", None) or self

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
                self._add_log_entry("info", f"Copied {_fmt_node_list(sorted(labels))}")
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

            if removed:
                self._add_log_entry("info", f"Cut {_fmt_node_list(removed)}")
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

            owner = self._clipboard_owner()

            label_map: dict[str, str] = {}
            drop_positions: dict[str, dict] = {}
            for item in items:
                old_label = item.get("id", "")
                if not old_label or "::" in old_label:
                    continue
                source_node = owner._clipboard_nodes.get(old_label)
                if source_node is None:
                    continue

                clone = self._clone_node_for_paste(source_node)
                clone.label = old_label
                self.graph.add_copy(clone)  # dedups the label if taken
                label_map[old_label] = clone.label

                x = float(item.get("x", 100)) + 60
                y = float(item.get("y", 100)) + 60
                drop_positions[clone.label] = {"x": x, "y": y}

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

            if label_map:
                self._add_log_entry(
                    "info", f"Pasted {_fmt_node_list(list(label_map.values()))}"
                )
            self.update_gui(drop_positions=drop_positions)
        except Exception as e:
            self._add_log_entry("error", f"pasteNodes: {e}")
            self._add_log_entry("error", traceback.format_exc()[:400])

    def _in_workflow_roots(self, path: pathlib.Path) -> bool:
        """Whether *path* lies in one of the workflow roots."""
        return any(
            path.resolve().is_relative_to(root)
            for root in self._allowed_workflow_roots()
        )

    def _cmd_delete_tree_item(self, payload: str):
        """Delete a workflow file or folder, or a module or package of the
        custom package (``NodeDiscovery.remove_module``)."""
        try:
            import shutil

            opts = json.loads(payload)
            path = pathlib.Path(opts["path"])
            if self._in_workflow_roots(path):
                if path.is_dir():
                    shutil.rmtree(path)
                    self._add_log_entry("info", f"Deleted directory: {path.name}")
                elif path.is_file():
                    path.unlink()
                    self._add_log_entry("info", f"Deleted file: {path.name}")
                self._refresh_tree_data()
                return
            target = self._custom_target(path, "deleteTreeItem")
            if target is None:
                return
            self._discovery().remove_module(target[1])
            self._add_log_entry("info", f"Deleted: {path.name}")
            self._after_node_write()
        except Exception as e:
            self._add_log_entry("error", f"deleteTreeItem: {e}")

    def _cmd_rename_tree_item(self, payload: str):
        """Rename a workflow file or folder, or a module or package of the
        custom package (``NodeDiscovery.rename_module``)."""
        try:
            opts = json.loads(payload)
            old_path = pathlib.Path(opts["old_path"])
            new_name = opts["new_name"].strip()
            if self._in_workflow_roots(old_path):
                # Preserve the original extension if the user omitted it
                orig_ext = old_path.suffix
                if orig_ext and not pathlib.Path(new_name).suffix:
                    new_name = new_name + orig_ext
                new_path = old_path.parent / new_name
                old_path.rename(new_path)
                self._add_log_entry("info", f"Renamed '{old_path.name}' → '{new_name}'")
                self._refresh_tree_data()
                return
            target = self._custom_target(old_path, "renameTreeItem")
            if target is None:
                return
            old = target[1]
            if not new_name.removesuffix(".py").isidentifier():
                self._add_log_entry(
                    "error",
                    f"renameTreeItem: '{new_name}' is not a module name — refused",
                )
                return
            new = ".".join(
                filter(None, [old.rpartition(".")[0], new_name.removesuffix(".py")])
            )
            renamed = self._discovery().rename_module(old, new)
            self._add_log_entry("info", f"Renamed '{old_path.name}' → '{renamed}'")
            self._after_node_write()
        except Exception as e:
            self._add_log_entry("error", f"renameTreeItem: {e}")

    def _cmd_duplicate_workflow_file(self, payload: str):
        try:
            import shutil

            opts = json.loads(payload) if payload.startswith("{") else {"path": payload}
            src = pathlib.Path(opts["path"]).resolve()
            target_dir_str = opts.get("target_dir")

            wp = pathlib.Path(self.workflow_path).resolve()
            allowed = [wp] + [
                pathlib.Path(p).resolve() for p in self.extra_workflow_paths
            ]
            if not any(src.is_relative_to(a) for a in allowed):
                self._add_log_entry(
                    "error",
                    f"duplicateWorkflowFile: '{src.name}' is outside allowed workflow paths",
                )
                return
            if not src.is_file():
                self._add_log_entry(
                    "error", f"duplicateWorkflowFile: '{src}' not found"
                )
                return

            if target_dir_str:
                dest_dir = pathlib.Path(target_dir_str).resolve()
                if not any(dest_dir.is_relative_to(a) for a in allowed):
                    self._add_log_entry(
                        "error",
                        f"duplicateWorkflowFile: target '{dest_dir.name}' is outside allowed workflow paths",
                    )
                    return
                if not dest_dir.is_dir():
                    self._add_log_entry(
                        "error",
                        f"duplicateWorkflowFile: target '{dest_dir}' is not a directory",
                    )
                    return
            else:
                dest_dir = src.parent

            stem, ext = src.stem, src.suffix
            same_dir = dest_dir.resolve() == src.parent.resolve()
            if same_dir:
                dst = dest_dir / f"{stem}_copy{ext}"
                counter = 2
                while dst.exists():
                    dst = dest_dir / f"{stem}_copy{counter}{ext}"
                    counter += 1
            else:
                dst = dest_dir / f"{stem}{ext}"
                counter = 2
                while dst.exists():
                    dst = dest_dir / f"{stem}_{counter}{ext}"
                    counter += 1
            shutil.copy2(src, dst)
            self._add_log_entry(
                "info",
                f"Duplicated '{src.name}' → '{dst.relative_to(wp.parent) if dst.is_relative_to(wp.parent) else dst.name}'",
            )
            self._refresh_tree_data()
        except Exception as e:
            self._add_log_entry("error", f"duplicateWorkflowFile: {e}")

    # -----------------------------------------------------------------------
    # Helpers
    # -----------------------------------------------------------------------

    def _force_reload(self) -> bool | None:
        return getattr(self.main_widget, "force_module_reload", None)

    # -----------------------------------------------------------------------
    # Per-node commands
    # -----------------------------------------------------------------------

    def _dispatch_node_command(self, command: str, node_name: str):
        from aiflow.core.graph_utils import find_node

        target_node, _ = find_node(self.graph, node_name)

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
                    from aiflow.core.graph_to_workflow import group_node_definition_code

                    code = group_node_definition_code(node)
                    code = f"# {node.module_path}\n{code}"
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
                        lines.append(f"#   {cl}  ({cn.module_path})")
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
                code = f"# {node.module_path}\n{node.source}"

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
                            "module_path": node.module_path,
                        },
                    }
                ]
            )
            self._hide_ipy_output()

        elif command in ("queue_info", "retry"):
            # The canvas half of the Database panel's 🔍 and ↻ buttons: a node
            # left ``Submitted`` or ``Failed`` is where the user is looking, so
            # the job behind it has to be reachable from there too.
            from aiflow.core.remote_cache import (
                clear_submission,
                job_report,
                recovery_hash,
            )

            node_hash = recovery_hash(node) or ""
            cache_dir = node._queue_cache_directory(self.db)
            if not node_hash or not cache_dir:
                self._add_log_entry(
                    "warning",
                    f"'{node.label}' has no queue history: it was not run on a "
                    f"cluster executor with a cache directory.",
                )
                return

            if command == "queue_info":
                self._show_job_report(cache_dir, node_hash, node.label)
                return

            report = job_report(cache_dir, node_hash, label=node.label)
            if report["verdict"] not in ("failed", "vanished"):
                self._add_log_entry(
                    "warning",
                    f"retry: nothing to clear — "
                    f"{self._queue_verdict(cache_dir, node_hash, node.label)}.",
                )
                return
            outcome = clear_submission(cache_dir, node_hash, report)
            kept = (
                f" The dead job's files are kept in {outcome['archived']}."
                if outcome["archived"]
                else ""
            )
            self._add_log_entry(
                "info",
                f"retry: cleared the failed submission of '{node.label}'.{kept} "
                f"Press Run to submit it again — raise the executor's limits "
                f"first if that is what killed it.",
            )
            self.update_gui()

        elif command == "run":
            if self._run_active:
                self._add_log_entry(
                    "warning",
                    f"'{self._run_label}' is still running — press Stop first.",
                )
                return

            self._run_and_report(
                node,
                lambda cancel: self.graph.pull_node(
                    node.label,
                    logger=self._add_log_entry,
                    status_cb=self._on_node_status,
                    cancel=cancel,
                ),
                lambda outputs, elapsed: self._finish_node_run(node, outputs, elapsed),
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
    # Run results — always invoked on the main thread, see the `run` branch
    # -----------------------------------------------------------------------

    def _finish_node_run(self, node, out_dict: dict, execution_time: float):
        """Render the result of a completed node run into the Output panel."""
        try:
            if len(out_dict) > 1:
                self._render_multi_output(node, out_dict, execution_time)
            else:
                self._render_single_output(node, out_dict, execution_time)

            self._add_log_entry(
                "info", f"'{node.label}' completed in {execution_time:.2f}s"
            )
        except Exception as e:
            # Rendering the result failed — report it the same way a failed run
            # is reported, rather than losing it on the worker's callback.
            self._report_run_failed(node, e, traceback.format_exc())

    def _render_multi_output(self, node, out_dict: dict, execution_time: float):
        """Render one MIME group per output port, for the panel's port tabs.

        Each port goes through the same rich-output machinery a single-output
        node uses, so a DataFrame port still comes back as a table and a
        structure port as a viewer — which is what collapsing the ports into
        one tuple used to throw away.

        The execution time is a part of its own with no ``port``, so the panel
        can show it under the tabs rather than inside the last port's.
        """
        parts: list = []
        for label, value in out_dict.items():
            parts.extend(_mime_parts_for_port(label, value))

        self._add_log_entry(
            "info",
            f"'{node.label}' returned {len(out_dict)} ports: "
            + ", ".join(f"{k}={type(v).__name__}" for k, v in out_dict.items()),
        )

        parts.append(
            {
                "mime_type": "text/plain",
                "data": f"⏱️ Execution time: {execution_time:.2f}s",
                "metadata": {"exec_time": True},
            }
        )
        self._set_mime_output(parts)
        self._hide_ipy_output()

    def _render_single_output(self, node, out_dict: dict, execution_time: float):
        """Render a single-port (or zero-port) run — the long-standing path."""
        out = next(iter(out_dict.values()), None)

        self._add_log_entry(
            "info",
            f"'{node.label}' returned: {type(out).__name__}",
        )

        if isinstance(out, Graph):
            if self.main_widget:
                main_gui = self.main_widget
                # A node that returns a graph and has a ``workflow_name``
                # input (``GetUpstreamGraph``) names the tab to merge into.
                name_port = node.inputs.ports.get("workflow_name")
                target_workflow = None if name_port is None else name_port.value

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
                        self._clear_output()
                        self._hide_ipy_output()
                        target_widget.update_gui(export_data=True, sleep_time=0)
                        main_gui._broadcast_app_state()
                        self._add_log_entry(
                            "info",
                            f"Graph merged into existing tab: {target_workflow}",
                        )
                    else:
                        # No matching tab yet — create one with the given label.
                        self._open_graph_in_new_tab(out, label=target_workflow)
                else:
                    # Default: always open a fresh tab.
                    self._open_graph_in_new_tab(out)
            else:
                self.graph = out.copy()
                self.update_gui()
        elif _is_nglview_widget(out):
            self._add_log_entry(
                "info", f"[nglview] detected {type(out).__name__}, exporting to HTML."
            )
            html, err = _nglview_to_html(out)
            if html:
                self._add_log_entry(
                    "info",
                    f"[nglview] HTML export succeeded ({len(html)} bytes), rendering in Output panel.",
                )
                self._set_mime_output(
                    [
                        {
                            "mime_type": "application/x-widget-html",
                            "data": html,
                            "metadata": {},
                        }
                    ]
                )
                self._hide_ipy_output()
            else:
                self._add_log_entry(
                    "warning",
                    f"[nglview] HTML export failed, falling back to ipy_output: {err}",
                )
                self._clear_output()
                self._show_widget_in_ipy_output(out)
        elif _is_ipywidget(out):
            self._clear_output()
            self._show_widget_in_ipy_output(out)
        else:
            self._capture_and_display(lambda: out)

        try:
            current_output = (
                json.loads(self._tab_trait("output_mime"))
                if self._tab_trait("output_mime")
                and self._tab_trait("output_mime") != "[]"
                else []
            )
            exec_time_str = f"\n\n⏱️ Execution time: {execution_time:.2f}s"
            if current_output and current_output[-1].get("mime_type") == "text/plain":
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
            self._add_log_entry("info", f"⏱️ Execution time: {execution_time:.2f}s")

    def _report_run_failed(self, node, exc: Exception, tb: str):
        """Put a failed run's traceback in the log and the Output panel."""
        msg = f"Error running '{node.label}': {type(exc).__name__}: {exc}"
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

    def run_graph(self) -> None:
        """Run the whole graph on a worker thread, as Run does with one node."""
        graph = self.graph
        self._run_and_report(
            graph,
            lambda cancel: graph.run(status_cb=self._on_node_status, cancel=cancel),
            lambda result, elapsed: self._show_graph_run(graph, result, "", elapsed),
        )

    def _run_and_report(self, target, body, show) -> None:
        """Run ``body(cancel)`` for *target*, a node or the graph, with live status
        on the canvas; ``show(result, elapsed)`` renders the result of a run that
        completed."""
        self._clear_output()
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
                        f"<span>Running '{target.label}'...</span>"
                        "</div>"
                    ),
                    "metadata": {"running": True},
                }
            ]
        )

        self._add_log_entry("info", f"Running: {target.label}")

        # Clear badges from the previous run before the engine starts
        # announcing "Queued", so nothing stale is left on the canvas.
        self._node_status = {}
        self._push_node_status()

        def report(result, failure, cancelled, elapsed):
            if cancelled:
                self._report_run_stopped(target, elapsed)
            elif failure is not None and isinstance(failure[0], QueueJobFailed):
                # A blocking run over a node whose last job died.
                # News from the queue, reported as such — the
                # traceback of the refusal says nothing useful.
                self._report_run_submitted(target, [], elapsed, failures=[failure[0]])
            elif failure is not None:
                self._report_run_failed(target, *failure)
            elif self.graph.last_submissions or self.graph.last_job_failures:
                # Non-modal: the run ended because the work is in
                # the queue, not because it is done.  Rendering
                # the result here would show empty ports as results.
                self._report_run_submitted(
                    target,
                    self.graph.last_submissions,
                    elapsed,
                    failures=self.graph.last_job_failures,
                )
            else:
                show(result, elapsed)

        self._run_in_background(target.label, body, report)

    def _run_in_background(self, label: str, body, report) -> None:
        """Run ``body(cancel)`` on a worker thread, the one way the canvas runs a graph.

        ipykernel dispatches comm messages on the shell channel from the main
        IOLoop, so a run that blocks that loop also blocks the ``stop`` command
        that is meant to end it, and the browser's answer to a node that asks:
        both would only be delivered once the run had already finished.  So the
        graph runs off the loop, with a :class:`GuiInteractionHost` set for the
        thread, and Stop ends a wait.  Everything that touches an ipywidget is
        handed back to the main thread: ``report(result, failure, cancelled,
        elapsed)`` runs there, once, however the run ended (*failure* is
        ``(exception, traceback)`` or ``None``).  The constraint documented in
        gui.py (nglview opens a ZMQ comm in ``__init__``) still holds; only the
        run itself is off-loop.

        Same shape as _cmd_ai_request, which has run the assistant on a
        background thread with a cancel Event since it was written.
        """
        cancel = threading.Event()
        self._run_cancel = cancel
        self._run_label = label
        self._run_executing = None
        self._push_run_state(running=True, node=label, executing=None, stopping=False)
        host = GuiInteractionHost(
            lambda state: self._push_run_state(interaction=state), cancel
        )
        self._interaction_host = host
        start_time = time.time()

        def work():
            result = failure = None
            cancelled = False
            try:
                with use_host(host):
                    result = body(cancel)
            except GraphCancelled:
                cancelled = True
            except Exception as e:
                failure = (e, traceback.format_exc())
            elapsed = time.time() - start_time
            self._run_outcome = (result, failure, cancelled, elapsed)

            def finish():
                try:
                    report(result, failure, cancelled, elapsed)
                finally:
                    self._run_label = None
                    self._run_executing = None
                    self._push_run_state(
                        running=False, node=None, executing=None, stopping=False
                    )
                    # Clears this tab's marker in the tab bar.  `_run_label`
                    # has just been cleared, which is what `_tab_entry`
                    # reads — the thread itself is still alive here, since
                    # it is what scheduled this callback.
                    self._push_app_state()

            _run_on_main_thread(finish)

        self._run_thread = kernel_thread(work, name="aiflow-run")
        self._run_thread.start()
        # Light up this tab's "running" marker, now that `_run_active` is
        # true — a run in a tab the user is not looking at has to be
        # visible from the tab bar, which is the whole point of letting a
        # second one start.
        self._push_app_state()

    def _report_run_stopped(self, node, execution_time: float):
        """Report a run the user stopped.

        Deliberately not an error: the nodes that did run kept their results,
        so a traceback here would misrepresent what happened.
        """
        msg = (
            f"Run stopped by user after {execution_time:.2f}s. "
            f"Nodes that had already finished kept their results; "
            f"the rest were not started."
        )
        self._add_log_entry("info", msg)
        self._hide_ipy_output()
        self._set_mime_output(
            [{"mime_type": "text/plain", "data": f"⏹ {msg}", "metadata": {}}]
        )

    def _report_run_submitted(
        self, node, submissions, execution_time: float, failures=()
    ):
        """Report a run that ended by putting work in the queue.

        Also not an error, and not a result: the node is out on the cluster and
        this run chose not to wait for it.  Saying so — with the job id and
        what was skipped behind it — is the whole contract of the non-modal
        option, and it is what tells the user where to pick the result up.

        A job that died is reported here too, for the same reason: it is news
        about the queue, not a crash of this run, and a Python traceback would
        bury the one thing worth reading — what the scheduler said.
        """
        lines = []
        for submission in submissions:
            line = submission.describe()
            if submission.blocked:
                line += "; not run yet: " + ", ".join(
                    f"'{label}'" for label in submission.blocked
                )
            self._add_log_entry("info", line)
            lines.append(line)

        if submissions:
            lines.append(
                "This run did not wait for the queue. Collect the results with "
                "Recover in the Database panel, or run the workflow again once "
                "the jobs are done."
            )

        failure_lines = []
        for failure in failures:
            line = failure.describe()
            if failure.blocked:
                line += "; also not run: " + ", ".join(
                    f"'{label}'" for label in failure.blocked
                )
            self._add_log_entry("warning", line)
            failure_lines.append(line)
            if failure.working_directory:
                failure_lines.append(
                    f"  working directory: {failure.working_directory}"
                )
            failure_lines.append(
                "  Press Queue on the node (or 🔍 in the Database panel) for the "
                "full job report."
            )

        text = ""
        if lines:
            text = "⏳ " + "\n".join(lines)
        if failure_lines:
            text = (text + "\n\n" if text else "") + "⛔ " + "\n".join(failure_lines)

        self._hide_ipy_output()
        self._set_mime_output(
            [{"mime_type": "text/plain", "data": text, "metadata": {}}]
        )

    # -----------------------------------------------------------------------
    # Standard command implementations
    # -----------------------------------------------------------------------

    def _cmd_toggle_recording(self, payload: str = ""):
        """Switch database storage on or off for *this* graph only.

        Deliberately not a settings write.  ``Settings → recording_enabled`` is
        the default new tabs start from; this is a per-graph switch, so turning
        storage off while exploring one workflow must not disturb the others or
        rewrite the config file.
        """
        enabled = self.graph._recording_enabled is False
        self.graph._recording_enabled = enabled
        where = self._storage_state()["label"] or "the configured database"
        if enabled:
            self._add_log_entry(
                "info", f"Storage ON for '{self.graph.label}' → {where}"
            )
        else:
            self._add_log_entry(
                "info",
                f"Storage OFF for '{self.graph.label}' — results are not stored",
            )
        if self.main_widget is not None:
            self.main_widget._broadcast_app_state()
        else:
            self._push_app_state()

    def _cmd_create_workflow_directory(self, payload: str):
        """Create a subdirectory inside one of the workflow roots.

        Separate from ``_cmd_create_node_directory`` because that one is
        confined to the custom package and makes a Python package — a
        workflow folder is a plain directory, not a Python package.
        """
        try:
            opts = json.loads(payload)
            parent = pathlib.Path(opts["parent_path"])
            name = opts["name"].strip()
            if not name:
                self._add_log_entry("warning", "createWorkflowDirectory: empty name")
                return
            if not any(
                parent.resolve().is_relative_to(a)
                for a in self._allowed_workflow_roots()
            ):
                self._add_log_entry(
                    "error",
                    f"createWorkflowDirectory: '{parent}' is outside the "
                    f"workflow roots",
                )
                return
            new_dir = parent / name
            new_dir.mkdir(parents=True, exist_ok=True)
            self._add_log_entry("info", f"Created directory: {new_dir}")
            self._refresh_tree_data()
        except Exception as e:
            self._add_log_entry("error", f"createWorkflowDirectory: {e}")

    def _save_directory(self) -> pathlib.Path:
        """Where the next Save writes.

        An explicitly picked root wins over the directory a workflow happened
        to be loaded from: choosing one from the dropdown is a deliberate act,
        whereas ``_loaded_from_path`` is only a side effect of opening a file.
        """
        if self._save_root is not None:
            return self._save_root
        if self._loaded_from_path is not None:
            return self._loaded_from_path.parent
        return pathlib.Path(self.workflow_path)

    def _cmd_set_save_root(self, payload: str):
        """Point Save/Load at one of the configured workflow roots."""
        try:
            opts = (
                json.loads(payload)
                if payload.strip().startswith("{")
                else {"path": payload}
            )
            target = expand_user_path(str(opts.get("path", "")).strip())
            if not target.is_dir():
                self._add_log_entry(
                    "error", f"setSaveRoot: '{target}' is not a directory"
                )
                return
            resolved = target.resolve()
            if not any(
                resolved.is_relative_to(a) for a in self._allowed_workflow_roots()
            ):
                self._add_log_entry(
                    "error",
                    f"setSaveRoot: '{target}' is outside the workflow roots — "
                    f"add it under Settings → Paths → extra workflow paths first",
                )
                return
            self._save_root = resolved
            # A root chosen by hand replaces the sticky load directory;
            # otherwise the next Save would quietly ignore the choice.
            self._loaded_from_path = None
            self._add_log_entry("info", f"Save directory: {resolved}")
            self._push_app_state()
        except Exception as e:
            self._add_log_entry("error", f"setSaveRoot: {e}")

    def _cmd_save_flow(self):
        try:
            self._write_flow()
        except Exception as e:
            self._add_log_entry("error", f"Save failed: {e}")

    def _write_flow(self) -> pathlib.Path:
        """Save the graph as code (``.py``, human-readable) under its label in
        :meth:`_save_directory`, and return the file."""
        p = self._save_directory() / f"{self.graph.label}.py"
        self.graph.save_as_code(p)
        self._add_log_entry("info", f"Saved → {p}")
        try:
            self._refresh_tree_data()
        except Exception as e:
            # The file is written; a stale tree is no reason to report it lost.
            self._add_log_entry(
                "warning", f"Saved, but the file tree was not refreshed: {e}"
            )
        return p

    def _cmd_restore_flow(self):
        # Look for .py first (default), fall back to legacy .json.
        # Search order: _save_root → _loaded_from_path → workflow_path →
        # extra_workflow_paths.  A picked root leads for the same reason it
        # does on Save: it is the directory the user pointed at.
        label = self.graph.label
        # The tab keeps its store whatever workflow it shows.
        previous_store = self.graph.store
        candidate_dirs: list[pathlib.Path] = []
        if self._save_root is not None:
            candidate_dirs.append(self._save_root)
        if self._loaded_from_path is not None:
            candidate_dirs.append(self._loaded_from_path.parent)
        candidate_dirs.append(pathlib.Path(self.workflow_path))
        candidate_dirs.extend(self.extra_workflow_paths)

        p: pathlib.Path | None = None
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
                self.graph = _load_workflow(p, force_module_reload=self._force_reload())
                self.graph.store = self._tab_store(previous_store)
                self._seed_recording(self.graph)
                self._loaded_from_path = p
                self._add_log_entry("info", f"Restored ← {p}")
                if (mismatch := _workflow_name_mismatch(p, self.graph)) is not None:
                    self._add_log_entry("warning", mismatch)
                self._show_workflow_description()
            except Exception as e:
                self._add_log_entry("error", f"Restore failed: {e}")
                if p.suffix == ".py":
                    self._add_log_entry(
                        "info",
                        "Source opened for editing — fix the error and click Apply to reload.",
                    )
                    self._show_file_source(p)
        else:
            searched = ", ".join(str(d) for d in candidate_dirs)
            self._add_log_entry(
                "warning", f"No file '{label}.py/.json' found in: {searched}"
            )
        self.update_gui()

    def _cmd_load_workflow(self, filename: str):
        # The tab keeps its store whatever workflow it shows.
        previous_store = self.graph.store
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
                self.graph = _load_workflow(p, force_module_reload=self._force_reload())
                self.graph.store = self._tab_store(previous_store)
                self._seed_recording(self.graph)
                self._loaded_from_path = p
                self._add_log_entry("info", f"[load] loaded: {p.name}")
                if (mismatch := _workflow_name_mismatch(p, self.graph)) is not None:
                    self._add_log_entry("warning", mismatch)
                self._show_workflow_description()
                if self.main_widget:
                    self.main_widget._broadcast_app_state()
            except Exception as e:
                self._add_log_entry("error", f"[load] failed for {p.name}: {e}")
                self._add_log_entry("error", traceback.format_exc()[:600])
                if p.suffix == ".py":
                    self._add_log_entry(
                        "info",
                        "Source opened for editing — fix the error and click Apply to reload.",
                    )
                    self._show_file_source(p)
        else:
            self._add_log_entry("warning", f"[load] not found: {p}")
        self.update_gui()

    def _cmd_toggle_reserved_port(self, command: str, node_label: str):
        try:
            from aiflow.core.node import RESERVED_PORTS
        except ImportError:
            RESERVED_PORTS = frozenset({"store", "executor", "debug"})

        port_name = command.split(":", 1)[1]
        if port_name not in RESERVED_PORTS:
            self._add_log_entry(
                "warning", f"toggle_reserved_port: unknown port '{port_name}'"
            )
            return
        node = self.graph.nodes.get(node_label)
        if node is None:
            self._add_log_entry(
                "warning", f"toggle_reserved_port: node '{node_label}' not found"
            )
            return

        if port_name in node.inputs.keys():
            del node.inputs.ports[port_name]
            self._add_log_entry(
                "info", f"Removed reserved port '{port_name}' from '{node_label}'"
            )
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
            self._add_log_entry(
                "info", f"Added reserved port '{port_name}' to '{node_label}'"
            )
        self.update_gui()

    def _cmd_toggle_isolate(self, node_label: str):
        """Flip a node's "Run isolated" flag.

        Isolation is a node attribute rather than a port, so unlike
        :meth:`_cmd_toggle_reserved_port` there is nothing to add or delete —
        just the flag the engine reads in ``FunctionNode._executor_for_this_run``
        when a stoppable run is in progress.
        """
        node = self.graph.nodes.get(node_label)
        if node is None:
            self._add_log_entry(
                "warning", f"toggle_isolate: node '{node_label}' not found"
            )
            return
        if not isinstance(node, FunctionNode):
            # A GroupNode runs its children one at a time through the graph, and
            # Stop already reaches it between them; forking the whole subgraph
            # would isolate the database handle along with it.
            self._add_log_entry(
                "warning",
                f"toggle_isolate: '{node_label}' is a group — isolate its "
                f"individual nodes instead",
            )
            return

        node.isolate = not getattr(node, "isolate", False)
        if node.isolate:
            self._add_log_entry(
                "info",
                f"'{node_label}' will run in a separate process, so Stop can "
                f"cancel it. Its result must be picklable.",
            )
        else:
            self._add_log_entry(
                "info",
                f"'{node_label}' will run in this process; Stop cannot "
                f"interrupt it once it has started.",
            )
        self.update_gui()

    # ------------------------------------------------------------------
    #  Dynamic (PortList) ports
    # ------------------------------------------------------------------

    def _resolve_node(self, node_label: str, what: str):
        """Locate *node_label* and the Graph that directly owns it.

        Uses ``find_node`` rather than ``self.graph.nodes.get`` so
        nodes inside (possibly nested) groups are reachable — the reserved-port
        handler uses the plain lookup and therefore silently fails for those.
        """
        from aiflow.core.graph_utils import find_node

        node, host = find_node(self.graph, node_label)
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
        self._add_log_entry("info", f"Added port '{label}' to '{node_label}.{parent}'")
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
        self._add_log_entry("info", f"Renamed port '{node_label}.{old}' to '{new}'")
        self.update_gui()

    def _cmd_migrate(self, payload: str):
        """Handle 'migrate' command from the migration panel.

        Payload JSON:
          { "kind": "node_type",
            "old_path": "...", "new_path": "...",
            "targets": [...] | null, "dry_run": false }
          { "kind": "port",
            "node_path": "...", "old_port": "...", "new_port": "...",
            "is_input": true,
            "targets": [...] | null, "dry_run": false }
        """
        try:
            from aiflow.core.migration import rename_node_type, rename_port

            d = json.loads(payload)
            kind = d.get("kind", "node_type")
            dry_run = bool(d.get("dry_run", False))
            db = self.db

            # Resolve scan targets: explicit override > tree-view roots > cwd
            raw_targets = d.get("targets") or None
            if raw_targets:
                targets = raw_targets
            else:
                try:
                    # ``_tree_full``, not the published view: a scan must not
                    # narrow just because the sidebar is filtered.  The
                    # workflow roots and the custom package: the Nodes section
                    # is no folder, and aiflow writes no other node library.
                    targets = [
                        node["path"]
                        for node in self._tree_full
                        if node.get("path") and node.get("section") == "workflow"
                    ] + [
                        str(library.root)
                        for library in self._discovery().libraries()
                        if library.writable
                    ] or None
                except Exception:
                    targets = None

            if kind == "node_type":
                report = rename_node_type(
                    d["old_path"],
                    d["new_path"],
                    targets=targets,
                    db=db,
                    dry_run=dry_run,
                )
            elif kind == "port":
                report = rename_port(
                    d["node_path"],
                    d["old_port"],
                    d["new_port"],
                    is_input=bool(d.get("is_input", True)),
                    targets=targets,
                    db=db,
                    dry_run=dry_run,
                )
            else:
                self._add_log_entry("error", f"migrate: unknown kind {kind!r}")
                return

            prefix = "[dry-run] " if dry_run else ""
            for change in report.changes:
                self._add_log_entry("info", f"{prefix}[migrate] {change}")
            for err in report.errors:
                self._add_log_entry("error", f"[migrate] {err}")
            total = len(report.changes)
            self._add_log_entry(
                "info",
                f"{prefix}Migration complete: {total} change(s), "
                f"{len(report.errors)} error(s).",
            )
        except Exception as exc:
            self._add_log_entry("error", f"migrate: {exc}")

    def _cmd_clear_flow(self):
        self.graph = Graph(
            label=self.graph.label, store=self._tab_store(self.graph.store)
        )
        self._loaded_from_path = None
        if self.main_widget:
            self.main_widget._broadcast_app_state()
        self.update_gui()

    def _cmd_convert_to_code(self):
        try:
            from aiflow.core.graph_to_workflow import graph_to_workflow_code

            code = graph_to_workflow_code(self.graph)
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
                        "metadata": {"editor_mode": "view"},
                    }
                ]
            )
            self._hide_ipy_output()
            self._add_log_entry("info", "Converted to Python code.")
        except Exception as e:
            self._add_log_entry("error", f"convert_to_code: {e}")

    # -----------------------------------------------------------------------
    # The assistant's host: ``aiflow.ai.host.AssistantHost``
    # -----------------------------------------------------------------------
    # What the workflow assistant sees of this widget.  Each member is the
    # command the GUI runs for the same action, so the assistant and the user
    # edit the canvas the same way.

    @property
    def lock(self) -> threading.RLock:
        """The command lock: the assistant's edits and the GUI's commands take
        turns on the graph."""
        return self._cmd_lock

    @property
    def is_running(self) -> bool:
        """Whether a node run is executing on its worker thread."""
        return self._run_active

    @property
    def workflow_dirs(self) -> list[pathlib.Path]:
        """The workflow directory, then the extra ones from the settings."""
        return [
            pathlib.Path(self.workflow_path),
            *map(pathlib.Path, self.extra_workflow_paths),
        ]

    def save_path(self, name: str) -> pathlib.Path:
        """Where :meth:`save` writes *name*: the directory Save writes to (a
        root picked by hand, else the one the workflow was loaded from, else
        the workflow directory)."""
        return self._save_directory() / f"{pathlib.Path(name).stem}.py"

    def log(self, level: str, message: str) -> None:
        self._add_log_entry(level, message)

    def refresh(self) -> None:
        self.update_gui()

    def clear(self) -> None:
        self._cmd_clear_flow()

    def apply_workflow_code(self, code: str) -> None:
        self._cmd_apply_workflow_code(code)

    def save(self, name: str) -> pathlib.Path:
        """Label the graph *name* (its stem) and save it, as Save does."""
        previous = self.graph.label
        self.graph.label = pathlib.Path(name).stem
        try:
            return self._write_flow()
        except Exception:
            self.graph.label = previous
            raise

    def load(self, name: str) -> None:
        path = find_workflow_file(name, self.workflow_dirs)
        if path is None:
            searched = ", ".join(str(d) for d in self.workflow_dirs)
            self._add_log_entry("warning", f"No workflow {name!r} found in: {searched}")
            return
        self._cmd_load_workflow(str(path))

    def emit(self, role: str, text: str, **meta) -> None:
        self._ai_emit(role, text, **meta)

    def request_confirmation(self, request) -> None:
        self._ai_request_confirmation(request)

    # -----------------------------------------------------------------------
    # AI assistant
    # -----------------------------------------------------------------------

    def _ai_messages(self) -> list:
        try:
            return json.loads(self._tab_trait("ai_data") or "[]")
        except json.JSONDecodeError:
            return []

    def _ai_emit(self, role: str, content: str, **extra):
        """Post one message to the chat panel.

        Called from the assistant's background thread; writing a traitlet is how
        the widget already ships progress out of a worker, so the chat updates
        while the run is still going instead of all at once at the end.
        """
        message = {
            "id": f"{time.time():.6f}-{len(self._ai_messages())}",
            "role": role,
            "content": content,
            "timestamp": datetime.datetime.now().isoformat(),
        }
        message.update({k: v for k, v in extra.items() if v is not None})
        _lift_code_out_of_tool_args(message)
        self._push_tab_trait("ai_data", json.dumps(self._ai_messages() + [message]))

    def _push_ai_state(self, **changes):
        """Merge *changes* into the ``ai_state`` traitlet the chat reads."""
        try:
            state = json.loads(self._tab_trait("ai_state") or "{}")
        except json.JSONDecodeError:
            state = {}
        state.update(changes)
        self._push_tab_trait("ai_state", json.dumps(state))

    def _ai_request_confirmation(self, pending):
        """Ask the user, in the chat, to approve a destructive tool call.

        The assistant thread is blocked on ``pending.event`` while this message
        sits there, and ``_cmd_ai_confirm`` releases it.
        """
        self._ai_emit(
            "confirm",
            f"The assistant wants to run **{pending.tool}**.",
            tool=pending.tool,
            toolArgs=json.dumps(pending.args, default=repr),
            pendingId=pending.id,
            status="pending",
        )

    def _cmd_ai_request(self, payload: str):
        """Start an assistant run on a background thread.

        Threaded because a run takes minutes and holds no useful state in the
        kernel meanwhile: blocking here would freeze the notebook, the canvas
        and the Stop button along with it.
        """
        from aiflow.ai.settings import AssistantConfig, load_config, save_config
        from aiflow.ai.workflow_assistant import AssistantSession

        if self._ai_thread is not None and self._ai_thread.is_alive():
            self._ai_emit(
                "system",
                "The assistant is still working on the previous request — "
                "press Stop first.",
                status="warn",
            )
            return

        try:
            options = json.loads(payload) if payload.strip().startswith("{") else {}
        except json.JSONDecodeError:
            options = {}
        prompt = options.pop("prompt", None) if options else None
        if prompt is None:
            prompt = payload

        if not str(prompt).strip():
            self._add_log_entry("warning", "[AI] empty request ignored")
            return

        stored = load_config().to_dict()
        stored.update(options)
        config = self._ai_canvas_mode(AssistantConfig.from_dict(stored))
        save_config(config)

        self._add_log_entry(
            "info",
            f"[AI] {config.mode} via {config.harness} ({config.model}), "
            f"verify={config.verify}, max_repairs={config.max_repairs}: {prompt}",
        )
        self._ai_emit("user", str(prompt))

        cancel = threading.Event()
        self._ai_cancel = cancel
        self._push_ai_state(running=True, config=config.to_dict())

        def work():
            built = False
            try:
                session = AssistantSession(self, config)
                self._ai_session = session
                self._ai_filed_session_dir = str(session.session_dir)
                result = session.run(str(prompt), cancel)
                built = result.stage == "complete"
                self._add_log_entry(
                    "info",
                    f"[AI] finished: stage={result.stage}, "
                    f"repairs={result.repair_cycles}, {result.seconds}s",
                )
            except Exception as e:
                self._add_log_entry("error", f"[AI] request failed: {e}")
                self._add_log_entry("error", traceback.format_exc()[:2000])
                self._ai_emit("system", f"The assistant failed: {e}", status="error")
            finally:
                # A run that ended with a workflow on the canvas makes the next
                # request an edit of it, so the Task setting follows it over.
                after = self._ai_canvas_mode(load_config(), created=built)
                # A call the agent left waiting for the user (it was killed, or
                # crashed) must not run on a click after the run is over.
                self._ai_release_confirmations()
                # Every run leaves the chat on disk, so the History tab has it
                # even if the kernel never gets a clean shutdown.
                self._ai_autosave()
                self._push_ai_state(
                    running=False,
                    config=after.to_dict(),
                    history=self._ai_history(),
                    conversation=self._ai_conversation or "",
                )

        self._ai_thread = kernel_thread(work, name="aiflow-assistant")
        self._ai_thread.start()

    def _cmd_ai_stop(self):
        """Ask a running assistant to stop at its next turn boundary."""
        if (
            self._ai_cancel is None
            or self._ai_thread is None
            or not self._ai_thread.is_alive()
        ):
            self._push_ai_state(running=False)
            return
        self._ai_cancel.set()
        # A tool waiting on a confirmation waits for an answer, and this is one.
        self._ai_release_confirmations()
        self._add_log_entry("info", "[AI] stop requested")
        self._ai_emit("system", "Stopping after the current step …", status="warn")

    def _cmd_ai_confirm(self, payload: str):
        """Answer a pending confirmation: ``{"id": ..., "approve": true}``."""
        try:
            data = json.loads(payload)
        except json.JSONDecodeError:
            self._add_log_entry(
                "warning", f"ai_confirm: unreadable payload {payload[:80]}"
            )
            return
        pending_id, approve = data.get("id", ""), bool(data.get("approve"))
        session = self._ai_session
        if session is None or not session.ctx.resolve(pending_id, approve):
            self._add_log_entry(
                "warning", f"ai_confirm: nothing waiting on '{pending_id}'"
            )
            return
        self._mark_ai_message(pending_id, status="approved" if approve else "declined")

    def _cmd_ai_apply_code(self, payload: str):
        """Put a workflow from further up the chat back on the canvas.

        Every version the assistant produced stays in the transcript, so a run
        that ended worse than it started is undone by restoring an earlier one
        instead of asking the model to try again.
        """
        try:
            code = json.loads(payload).get("code", "")
        except (json.JSONDecodeError, AttributeError):
            code = payload
        if not str(code).strip():
            self._add_log_entry("warning", "ai_apply_code: no code in the payload")
            return

        before = self.graph
        self._cmd_apply_workflow_code(str(code))
        if self.graph is before:
            # _cmd_apply_workflow_code logs the parse error and leaves the graph
            # alone; an unchanged object is how that shows up here.
            self._ai_emit(
                "system",
                "That version could not be applied — see the Log panel.",
                status="error",
            )
            return
        self._ai_emit(
            "system",
            f"Restored a workflow from the chat: {len(self.graph.nodes)} nodes, "
            f"{len(self.graph.edges)} connections.",
            status="ok",
        )

    def _ai_release_confirmations(self):
        """Close every question the assistant is waiting on, here and in the chat.

        The tool calls are released unapproved, and their chat messages are
        marked ``stopped`` so the buttons stop being live, including in the
        chat the History tab saves.
        """
        if self._ai_session is not None:
            self._ai_session.cancel_all()
        messages = self._ai_messages()
        waiting = [
            m
            for m in messages
            if m.get("role") == "confirm" and m.get("status") == "pending"
        ]
        if waiting:
            for message in waiting:
                message["status"] = "stopped"
            self._push_tab_trait("ai_data", json.dumps(messages))

    def _mark_ai_message(self, pending_id: str, **changes):
        """Update the chat message carrying *pending_id* — it is no longer live."""
        messages = self._ai_messages()
        for message in messages:
            if message.get("pendingId") == pending_id:
                message.update(changes)
        self._push_tab_trait("ai_data", json.dumps(messages))

    def _ai_canvas_mode(self, config, *, created: bool = False):
        """*config* with its Task setting brought in line with the canvas.

        Two things the user should never have to set by hand: there is nothing
        to edit on an empty canvas, and once the assistant has built a workflow
        the next request is about that workflow rather than a replacement for
        it.  Anything else — "New workflow" over a canvas the user means to
        replace — is a real choice and is left alone.

        The changed config is saved here so the panel and the next run agree
        with what is returned.
        """
        from aiflow.ai.settings import AssistantConfig, save_config

        if not getattr(self.graph, "nodes", None):
            wanted = "create"
        elif created:
            wanted = "edit"
        else:
            return config
        if wanted == config.mode:
            return config
        config = AssistantConfig(**{**config.to_dict(), "mode": wanted})
        save_config(config)
        return config

    def _cmd_ai_get_config(self):
        from aiflow.ai.settings import load_config
        from aiflow.ai.workflow_assistant import check_model

        config = self._ai_canvas_mode(load_config())
        running = self._ai_thread is not None and self._ai_thread.is_alive()
        self._push_ai_state(
            config=config.to_dict(),
            running=running,
            conversations=self._ai_conversations(),
            # So the History tab is populated the moment it is first opened.
            history=self._ai_history(),
            conversation=self._ai_conversation or "",
            models=self._ai_models(),
            model_check=check_model(config),
        )

    def _ai_models(self) -> dict:
        """The models each installed engine offers, keyed by harness name:
        the panel's engine list and its model combo box.  An engine whose list
        cannot be had is still offered, with no suggestions."""
        from aiflow.ai.harness import available_harnesses
        from aiflow.ai.workflow_assistant import available_models

        models = {}
        for name in available_harnesses():
            try:
                models[name] = available_models(name)
            except Exception as e:
                models[name] = []
                self._add_log_entry("warning", f"[AI] cannot list {name} models: {e}")
        return models

    def _cmd_ai_list_models(self, payload: str):
        """Ask the engines again for their models, and re-check the saved one.

        An engine's list can change with the settings (the endpoint, a key),
        so the panel asks after the user changed them.
        """

        def work():
            from aiflow.ai.settings import load_config
            from aiflow.ai.workflow_assistant import check_model

            models = self._ai_models()
            self._push_ai_state(models=models, model_check=check_model(load_config()))
            self._add_log_entry(
                "info", f"[AI] engines available: {', '.join(models) or 'none'}"
            )

        kernel_thread(work, name="aiflow-list-models").start()

    def _ai_conversations(self) -> list:
        from aiflow.ai.workflow_assistant import list_conversations

        try:
            return list_conversations()
        except Exception as e:
            self._add_log_entry("warning", f"[AI] cannot list conversations: {e}")
            return []

    def _ai_persistable(self) -> list:
        """The chat minus the panel's own housekeeping notices.

        "Saved as …", "Could not load …" and the like are feedback about the
        buttons, not part of the conversation.  Now that a chat is written to
        disk after every run and before it is cleared, leaving them in would
        grow a transcript a line of chatter at a time, each save capturing the
        confirmation printed by the one before it.
        """
        return [m for m in self._ai_messages() if not m.get("ephemeral")]

    def _ai_history(self) -> list:
        from aiflow.ai.workflow_assistant import conversation_entries

        try:
            return conversation_entries()
        except Exception as e:
            self._add_log_entry("warning", f"[AI] cannot read the history: {e}")
            return []

    def _ai_title(self) -> str:
        """The first thing the user asked in this chat — the history row's text."""
        for message in self._ai_messages():
            if message.get("role") == "user":
                return " ".join(str(message.get("content", "")).split())[:120]
        return ""

    def _ai_autosave(self) -> None:
        """Keep the current chat on disk, under the file it already has.

        Called after every run and before the transcript is thrown away.  A
        chat the user never saved by hand is exactly the one worth keeping —
        the history panel is useless if it only lists what somebody remembered
        to name.  The first call allocates the file name from the opening
        prompt; later ones overwrite it, so one session stays one file.

        Anything that goes wrong is logged and swallowed: an autosave is a side
        effect of finishing a run, and must not be able to fail the run.
        """
        from aiflow.ai.settings import load_config
        from aiflow.ai.workflow_assistant import (
            auto_conversation_name,
            save_conversation,
        )

        messages = self._ai_persistable()
        if not messages:
            return
        try:
            if not self._ai_conversation:
                self._ai_conversation = auto_conversation_name(self._ai_title())
                self._ai_conversation_named = False
            path = save_conversation(
                self._ai_conversation,
                messages,
                load_config(),
                session_dir=self._ai_filed_session_dir,
                title=self._ai_title(),
            )
            # conversation_name() may have changed the name; follow it, or the
            # next autosave allocates a second file for the same chat.
            self._ai_conversation = path.stem
        except Exception as e:
            self._add_log_entry("warning", f"[AI] could not autosave the chat: {e}")

    def _cmd_ai_history(self):
        """Publish the saved chats for the panel's History tab."""
        self._push_ai_state(
            history=self._ai_history(),
            conversation=self._ai_conversation or "",
            conversations=self._ai_conversations(),
        )

    def _ai_payload_names(self, payload: str) -> list:
        """The chats *payload* names — one under ``name``, or many under ``names``.

        The History tab deletes a row at a time and, for a clear-out, every
        chat that produced nothing.  Both are the same operation on a different
        number of files, so they are the same command.
        """
        text = (payload or "").strip()
        if text.startswith("{"):
            try:
                data = json.loads(text)
            except json.JSONDecodeError:
                return []
            names = data.get("names")
            if isinstance(names, list):
                return [str(n).strip() for n in names if str(n).strip()]
        name = self._ai_payload_name(payload)
        return [name] if name else []

    def _cmd_ai_delete_conversation(self, payload: str):
        """Delete saved chats, and the scratch directories they ran in."""
        from aiflow.ai.workflow_assistant import delete_conversation

        names = self._ai_payload_names(payload)
        if not names:
            self._add_log_entry(
                "warning", f"ai_delete_conversation: nothing named in {payload[:80]}"
            )
            return

        deleted, failed = [], []
        for name in names:
            try:
                removed = delete_conversation(name)
            except Exception as e:
                self._add_log_entry("warning", f"[AI] delete_conversation: {e}")
                failed.append(f"{name} ({e})")
                continue
            deleted.append(name)
            where = removed.get("session_dir")
            self._add_log_entry(
                "info",
                f"[AI] deleted conversation '{name}'"
                + (f" and its session directory {where}" if where else ""),
            )
            # Deleting from the history does not close the chat on screen — but
            # it no longer has a file, so the next autosave allocates one rather
            # than writing silently back into the name just removed.
            if self._ai_conversation == name:
                self._ai_conversation = None
                self._ai_conversation_named = False

        if failed:
            self._ai_emit(
                "system",
                "Could not delete " + ", ".join(failed) + ".",
                status="error",
                ephemeral=True,
            )
        # A single row speaks for itself — the row disappears.  A clear-out of
        # many is worth a line saying how many went.
        elif len(deleted) > 1:
            self._ai_emit(
                "system",
                f"Removed {len(deleted)} conversations.",
                status="ok",
                ephemeral=True,
            )
        self._cmd_ai_history()

    def _cmd_ai_open_workflow(self, payload: str):
        """Open a workflow out of a saved chat as a new canvas tab.

        A new tab rather than the current canvas: the point of reaching back
        into an old session is usually to compare it with what is on screen
        now, and overwriting that would defeat it.
        """
        from aiflow.ai.workflow_assistant import conversation_workflows
        from aiflow.core.workflow_to_graph import workflow_code_to_graph

        try:
            data = json.loads(payload or "{}")
            name = str(data.get("name", ""))
            version = int(data.get("version", 0))
        except (json.JSONDecodeError, TypeError, ValueError):
            self._add_log_entry(
                "warning", f"ai_open_workflow: unreadable payload {payload[:80]}"
            )
            return

        try:
            versions = conversation_workflows(name)
        except Exception as e:
            self._add_log_entry("warning", f"[AI] ai_open_workflow: {e}")
            self._ai_emit(
                "system",
                f"Could not read '{name}': {e}",
                status="error",
                ephemeral=True,
            )
            return

        match = next((v for v in versions if v["version"] == version), None)
        if match is None:
            self._ai_emit(
                "system",
                f"'{name}' has no workflow v{version}.",
                status="error",
                ephemeral=True,
            )
            return

        try:
            graph = workflow_code_to_graph(
                match["code"], force_module_reload=self._force_reload()
            )
        except Exception as e:
            self._add_log_entry("error", f"[AI] ai_open_workflow: {e}")
            self._ai_emit(
                "system",
                f"Workflow v{version} of '{name}' could not be built: {e}",
                status="error",
                ephemeral=True,
            )
            return

        self._open_graph_in_new_tab(graph, label=f"{name} v{version}")

    def _cmd_ai_save_conversation(self, payload: str):
        """Write the chat to ``AI_STORAGE/conversations/<name>.json``."""
        from aiflow.ai.settings import load_config
        from aiflow.ai.workflow_assistant import save_conversation

        name = self._ai_payload_name(payload)
        messages = self._ai_persistable()
        if not messages:
            self._ai_emit(
                "system",
                "There is nothing to save yet.",
                status="warn",
                ephemeral=True,
            )
            return
        try:
            path = save_conversation(
                name,
                messages,
                load_config(),
                session_dir=self._ai_filed_session_dir,
                title=self._ai_title(),
            )
        except Exception as e:
            self._add_log_entry("error", f"[AI] save_conversation: {e}")
            self._ai_emit(
                "system",
                f"Could not save the conversation: {e}",
                status="error",
                ephemeral=True,
            )
            return
        self._add_log_entry("info", f"[AI] conversation saved to {path}")
        self._ai_emit("system", f"Saved as **{path.stem}**.", ephemeral=True)
        # Naming an autosaved chat renames it rather than forking a second copy
        # — otherwise the history would list the same session twice, once under
        # a timestamp nobody can read.  A chat that already had a name the user
        # chose is left where it is: saving that one under a new name is asking
        # for a copy, and throwing the original away was never requested.
        previous, was_autosave = self._ai_conversation, not self._ai_conversation_named
        self._ai_conversation = path.stem
        self._ai_conversation_named = True
        if previous and previous != path.stem and was_autosave:
            self._ai_discard_autosave(previous)
        self._cmd_ai_history()

    def _ai_discard_autosave(self, name: str) -> None:
        """Drop the autosaved copy a hand-save has just superseded.

        Only ever called with a name this widget made up itself — never with
        one a user typed, which is theirs to delete from the History tab.
        """
        from aiflow.ai.workflow_assistant import delete_conversation

        try:
            # The scratch directory belongs to the renamed chat, which still
            # points at it; only the stale transcript goes.
            delete_conversation(name, with_session=False)
        except Exception as e:
            self._add_log_entry(
                "warning", f"[AI] could not remove the autosaved '{name}': {e}"
            )

    def _cmd_ai_load_conversation(self, payload: str):
        """Replace the chat with a saved one.

        The transcript is replaced rather than appended to: a chat is a single
        thread of one conversation, and splicing two of them together would
        leave the assistant answering questions it never saw asked.
        """
        from aiflow.ai.settings import AssistantConfig, save_config
        from aiflow.ai.workflow_assistant import conversation_name, load_conversation

        name = self._ai_payload_name(payload)
        try:
            payload_data = load_conversation(name)
        except Exception as e:
            self._add_log_entry("warning", f"[AI] load_conversation: {e}")
            self._ai_emit(
                "system",
                f"Could not load '{name}': {e}",
                status="error",
                ephemeral=True,
            )
            return

        # Whatever is on screen is about to be replaced, so it gets one last
        # write first — otherwise opening an old chat silently loses the one
        # the user was in the middle of.
        self._ai_autosave()

        messages = payload_data.get("messages") or []
        self._push_tab_trait("ai_data", json.dumps(messages))
        config = AssistantConfig.from_dict(payload_data.get("config"))
        save_config(config)
        # Carry on writing to the chat that was opened, and to the scratch
        # directory it originally ran in.
        self._ai_conversation = conversation_name(name)
        # Opening a chat from the history adopts whatever name it has, which is
        # a name on disk already — not one this widget is free to tidy away.
        self._ai_conversation_named = True
        self._ai_filed_session_dir = payload_data.get("session_dir") or None
        self._push_ai_state(
            config=config.to_dict(),
            conversations=self._ai_conversations(),
            conversation=self._ai_conversation,
            history=self._ai_history(),
        )
        self._add_log_entry(
            "info", f"[AI] loaded conversation '{name}' ({len(messages)} messages)"
        )

    def _cmd_ai_new_conversation(self):
        """Start an empty chat, keeping the one being replaced on disk."""
        self._ai_autosave()
        self._ai_conversation = None
        self._ai_conversation_named = False
        self._ai_filed_session_dir = None
        self._push_tab_trait("ai_data", "[]")
        self._cmd_ai_history()

    def _ai_payload_name(self, payload: str) -> str:
        """The conversation name in *payload*, whether JSON or a bare string."""
        text = (payload or "").strip()
        if text.startswith("{"):
            try:
                return str(json.loads(text).get("name", "")).strip()
            except json.JSONDecodeError:
                return ""
        return text

    def _cmd_ai_set_config(self, payload: str):
        from aiflow.ai.settings import AssistantConfig, load_config, save_config
        from aiflow.ai.workflow_assistant import check_model

        try:
            options = json.loads(payload)
        except json.JSONDecodeError:
            self._add_log_entry("warning", f"ai_set_config: unreadable {payload[:80]}")
            return
        stored = load_config().to_dict()
        stored.update(options)
        config = AssistantConfig.from_dict(stored)
        save_config(config)
        # The panel sends this on every control-bar edit, which makes it the
        # right place to answer "can the engine use that model?".
        self._push_ai_state(config=config.to_dict(), model_check=check_model(config))

    def _cmd_ai_send(self, message: str):
        """The original chat entry point, kept for compatibility.

        A user-supplied ``$AI_STORAGE/node_store.py`` still overrides the whole
        assistant, as it always could; otherwise this is ``ai_request`` with the
        saved settings.
        """
        try:
            mp = storage_paths().ai / "node_store.py"
            if mp.is_file():
                import importlib.util

                spec = importlib.util.spec_from_file_location("node_store_ai", mp)
                mod = importlib.util.module_from_spec(spec)
                sys.modules["node_store_ai"] = mod
                spec.loader.exec_module(mod)
                handle = getattr(mod, "handle_ai_send")
                handle(self, message)
                return
        except Exception as e:
            self._add_log_entry(
                "warning",
                f"[AI] custom node_store.py not usable ({e}); using the built-in assistant",
            )

        self._cmd_ai_request(message)

    def _cmd_get_module_functions(self, module_path: str):
        """Show the nodes of the node module at *module_path* (a file path)."""
        try:
            self._show_module_nodes(module_path)
        except Exception as e:
            self._add_log_entry(
                "error",
                f"get_module_functions for {module_path}: {e}",
            )
            self._add_log_entry("error", traceback.format_exc()[:600])

    # -----------------------------------------------------------------------
    # GUI update
    # -----------------------------------------------------------------------

    def update_gui(
        self,
        export_data=True,
        sleep_time=0.2,
        source: str | None = None,
        focus: dict | None = None,
        positions: dict | None = None,
        drop_positions: dict | None = None,
    ):
        """Push the current graph to the frontend.

        ``drop_positions`` (``{label: {"x": ..., "y": ...}}``) places nodes
        that were just dropped or pasted onto the canvas where they landed.

        ``source``, ``focus`` and ``positions`` are opaque bookkeeping for the
        frontend, not consumed here — all three are only ever set by undo/redo
        (see ``_cmd_undo``/``_cmd_redo``); every other caller leaves them
        ``None`` and gets the existing behaviour unchanged.

        ``source`` (``"undo"``/``"redo"``) tells the canvas to skip its usual
        ELK-layout-and-fitView, which would otherwise reset the whole
        viewport on every Ctrl+Z/Ctrl+Y. ``positions`` (``{node_id: {"x":
        ..., "y": ...}}``, see ``_current_frontend_positions``) is the full
        arrangement exactly as it looked immediately before the edit now
        being undone/redone — restoring *that*, rather than each node's own
        independently-remembered last position, is what keeps a deleted
        node's neighbours from drifting out of sync with it (they were very
        possibly auto-laid-out again the moment it was deleted). ``focus``
        (``{"node": ..., "port": ...}``, see ``_focus_for_command``) tells the
        canvas which node — and optionally which port's input field — the
        edit actually touched, so it can pan to it and, for a text field, put
        the cursor back in it.
        """
        data = {
            "nodes": _nodes_to_gui(self.graph, drop_positions=drop_positions),
            "edges": _edges_to_gui(self.graph),
            "date": str(self._counter),
            "source": source,
            "focus": focus,
            "positions": positions,
        }
        self._counter += 1

        errors = validate_gui_consistency(self.graph)
        if errors:
            for err in errors:
                self._add_log_entry("warning", f"GUI: {err}")
            return data

        time.sleep(sleep_time)
        if export_data:
            self._push_tab_trait("mydata", json.dumps(data))
            self._sync_node_status()
            self._push_app_state()
        return data

    # -----------------------------------------------------------------------
    # Add node
    # -----------------------------------------------------------------------

    def add_node(self, node_path: str, label: str, position: dict | None = None):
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
                self.update_gui(
                    drop_positions={unique_label: position} if position else None
                )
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

        self.update_gui(drop_positions={node.label: position} if position else None)
