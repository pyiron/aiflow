"""Tools the workflow assistant can call to act on a live graph.

One registry, :data:`TOOL_SPECS`, which every harness offers its agent in its
own way (see :meth:`aiflow.ai.harness.Harness.open`), so every harness sees an
identical tool surface.  Every tool is a thin wrapper over code the GUI already
runs when the user clicks the corresponding button.

Every handler is a *string in, string out* function.  Models read the result
text, so errors are returned as readable messages rather than raised — an
exception that escapes here would end the assistant's turn instead of giving it
something to recover from.

Destructive tools (anything that discards work, overwrites a file, or executes
the workflow) do not run until the user approves them in the chat; see
:class:`GraphToolContext.call`.
"""

from __future__ import annotations

import json
import tempfile
import threading
import traceback
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from aiflow.ai.host import AssistantHost
from aiflow.ai.node_index import node_line, write_node_index
from aiflow.discovery import NodeDiscovery, NodeEntry, get_discovery

#: How ``create_node_in_library`` starts a module it creates.
_NEW_MODULE_HEADER = "from aiflow.core import as_function_node\n\n\n"

#: What the library tools answer when no node library is configured.
_NO_LIBRARY = (
    "Error: no node library is configured, so there is nothing to search. "
    "Define the nodes the workflow needs in the workflow module itself."
)

# --------------------------------------------------------------------------- #
#  Registry                                                                    #
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class ToolSpec:
    """One callable tool, described once for both backends.

    Attributes
    ----------
    parameters :
        JSON Schema for the arguments, in the shape both the OpenAI tools API
        and MCP expect (``{"type": "object", "properties": {...}}``).
    destructive :
        ``True`` when the call discards work, overwrites a file or executes
        code.  Those need explicit approval in the chat before they run.
    """

    name: str
    description: str
    parameters: dict[str, Any]
    destructive: bool = False


def _schema(props: dict[str, Any], required: list[str] | None = None) -> dict[str, Any]:
    return {
        "type": "object",
        "properties": props,
        "required": required if required is not None else list(props),
        "additionalProperties": False,
    }


_STR = {"type": "string"}


TOOL_SPECS: tuple[ToolSpec, ...] = (
    # ── reading ────────────────────────────────────────────────────────────
    ToolSpec(
        "get_workflow_code",
        "Return the current workflow on the canvas as runnable Python source. "
        "Call this first when the user asks to modify an existing workflow.",
        _schema({}, []),
    ),
    ToolSpec(
        "list_nodes",
        "List the nodes on the canvas with their labels, classes, input ports "
        "(with current values) and output ports.",
        _schema({}, []),
    ),
    ToolSpec(
        "list_edges",
        "List the connections on the canvas as "
        "'source/source_port > target/target_port'.",
        _schema({}, []),
    ),
    ToolSpec(
        "get_node_source",
        "Return the Python source of one node class on the canvas, so you can "
        "check its exact ports and behaviour.",
        _schema({"label": {**_STR, "description": "Label of the node on the canvas"}}),
    ),
    ToolSpec(
        "search_node_library",
        "Search the node libraries (and any configured sim-atlas servers) for "
        "available node types. Returns matching entries as "
        "'package.module.NodeName(input: type, ...) -> outputs', best first; a "
        "node that is not installed is marked so. Always search before assuming "
        "a node exists.",
        _schema(
            {
                "query": {
                    **_STR,
                    "description": "Search words, e.g. 'bulk' or 'emt'",
                },
            }
        ),
    ),
    ToolSpec(
        "list_saved_workflows",
        "List the workflow files that can be loaded by name.",
        _schema({}, []),
    ),
    ToolSpec(
        "validate_workflow",
        "Check workflow source code without touching the canvas. Returns the "
        "tier it reached and the error, if any.",
        _schema(
            {
                "code": {**_STR, "description": "Complete workflow module source"},
                "stop_after": {
                    **_STR,
                    "enum": ["syntax", "constructs", "executes"],
                    "description": "Highest check to run; 'constructs' never "
                    "executes the workflow. Omit it to use the depth the user "
                    "asked for in the panel.",
                },
            },
            ["code"],
        ),
    ),
    # ── editing ────────────────────────────────────────────────────────────
    ToolSpec(
        "add_node",
        "Add a node from the library to the canvas.",
        _schema(
            {
                "node_path": {
                    **_STR,
                    "description": "Full import path, e.g. "
                    "'my_nodes.structure.build.Bulk'",
                },
                "label": {
                    **_STR,
                    "description": "Label for the new node on the canvas",
                },
            }
        ),
    ),
    ToolSpec(
        "add_edge",
        "Connect one node's output port to another node's input port.",
        _schema(
            {
                "source": {**_STR, "description": "Label of the upstream node"},
                "source_port": {
                    **_STR,
                    "description": "Output port on the upstream node",
                },
                "target": {**_STR, "description": "Label of the downstream node"},
                "target_port": {
                    **_STR,
                    "description": "Input port on the downstream node",
                },
            }
        ),
    ),
    ToolSpec(
        "set_node_input",
        "Set a literal value on a node's input port. The value is given as JSON "
        '(e.g. 4.05, "Al", [1, 2, 3], true).',
        _schema(
            {
                "label": _STR,
                "port": _STR,
                "value": {**_STR, "description": "JSON-encoded value"},
            }
        ),
    ),
    ToolSpec(
        "rename_node",
        "Rename a node on the canvas, keeping its connections.",
        _schema({"old_label": _STR, "new_label": _STR}),
    ),
    # ── destructive ────────────────────────────────────────────────────────
    ToolSpec(
        "delete_node",
        "Delete a node and its connections from the canvas.",
        _schema({"label": _STR}),
        destructive=True,
    ),
    ToolSpec(
        "delete_edge",
        "Remove one connection from the canvas.",
        _schema(
            {
                "source": _STR,
                "source_port": _STR,
                "target": _STR,
                "target_port": _STR,
            }
        ),
        destructive=True,
    ),
    ToolSpec(
        "clear_workflow",
        "Remove every node and connection from the canvas.",
        _schema({}, []),
        destructive=True,
    ),
    ToolSpec(
        "apply_workflow_code",
        "Replace everything on the canvas with the workflow described by this "
        "source code. Use this to deliver a workflow you wrote from scratch.",
        _schema({"code": {**_STR, "description": "Complete workflow module source"}}),
        destructive=True,
    ),
    ToolSpec(
        "run_workflow",
        "Execute the whole workflow on the canvas and return its result.",
        _schema({}, []),
        destructive=True,
    ),
    ToolSpec(
        "run_node",
        "Execute one node and everything it depends on, and return its outputs.",
        _schema({"label": _STR}),
        destructive=True,
    ),
    ToolSpec(
        "save_workflow",
        "Save the canvas to a workflow file. Overwriting an existing file needs "
        "the user's approval.",
        _schema({"name": {**_STR, "description": "File name without extension"}}),
        destructive=True,
    ),
    ToolSpec(
        "load_workflow",
        "Load a saved workflow onto the canvas, discarding what is there now.",
        _schema(
            {"name": {**_STR, "description": "File name, with or without extension"}}
        ),
        destructive=True,
    ),
    ToolSpec(
        "create_node_in_library",
        "Write a new @as_function_node permanently to the user's custom_nodes "
        "package, appending it to the given module. "
        "The code must be a complete Python function decorated with "
        "@as_function_node, with ALL imports inside the function body "
        "(never at module scope). "
        "module is a dot-separated path relative to the custom_nodes package "
        "(e.g. 'math_utils' or 'structure.custom'). "
        "After writing, NODE_INDEX.md is refreshed so the node appears in "
        "search_node_library immediately.",
        _schema(
            {
                "module": {
                    **_STR,
                    "description": "Target module, e.g. 'math_utils' or 'atomistic.structure.custom'",
                },
                "code": {
                    **_STR,
                    "description": "Full @as_function_node decorated function source",
                },
            }
        ),
        destructive=True,
    ),
)


TOOLS_BY_NAME: dict[str, ToolSpec] = {t.name: t for t in TOOL_SPECS}

#: Tools that only look at the canvas.  Everything else either mutates the graph
#: or executes it, and is refused while a node run is in flight — a run owns
#: ``host.graph`` on its worker thread for its whole duration.
#:
#: Listed as the *allowed* set rather than the blocked one so a tool added later
#: is refused by default: a new reader is a one-line addition here, whereas a new
#: mutator that silently raced the runner would be a bug nobody sees.
READ_ONLY_TOOLS: frozenset[str] = frozenset(
    {
        "get_workflow_code",
        "list_nodes",
        "list_edges",
        "get_node_source",
        "search_node_library",
        "list_saved_workflows",
        "validate_workflow",
    }
)


# --------------------------------------------------------------------------- #
#  Confirmation                                                                #
# --------------------------------------------------------------------------- #

#: How the answer to a destructive call that did not run begins, whatever the
#: reason, so the assistant loop can tell it from one that ran or failed.
NOT_RUN = "Not run: "


@dataclass
class PendingConfirmation:
    """A destructive call parked until the user answers in the chat."""

    id: str
    tool: str
    args: dict[str, Any]
    event: threading.Event = field(default_factory=threading.Event)
    approved: bool = False
    #: Released by :meth:`GraphToolContext.cancel_all`, not by the user.
    cancelled: bool = False


# --------------------------------------------------------------------------- #
#  Context                                                                     #
# --------------------------------------------------------------------------- #


def _render_outputs(outputs: dict) -> str:
    """A node's outputs for the model, each value cut to 200 characters."""
    return ", ".join(f"{port}={value!r:.200}" for port, value in outputs.items())


class GraphToolContext:
    """Binds :data:`TOOL_SPECS` to one :class:`~aiflow.ai.host.AssistantHost`.

    The assistant runs on a background thread while the host keeps working on
    its own (the GUI dispatching commands on the kernel's main thread), so
    every call takes the host's ``lock``.  Without it a user drag and an
    assistant ``add_edge`` could interleave inside the graph's bookkeeping.
    """

    def __init__(
        self,
        host: AssistantHost,
        confirm: Callable[[PendingConfirmation], None] | None = None,
        auto_approve: bool = False,
        auto_apply_code: bool = False,
        session_dir: Path | None = None,
        verify: str = "executes",
        discovery: NodeDiscovery | None = None,
    ):
        """
        Parameters
        ----------
        host :
            The host whose graph the tools act on.
        confirm :
            Called with a :class:`PendingConfirmation` when a destructive tool
            wants to run; it must eventually set ``approved`` and the event.
            An assistant run passes ``host.request_confirmation``.
        auto_approve :
            Skip confirmation entirely.  Used by tests and by headless callers
            that have no chat to ask in.
        auto_apply_code :
            Skip confirmation for ``apply_workflow_code`` only.  Set to
            ``True`` in edit mode: the user clicked Send, which is implicit
            consent to replacing the canvas with the edited result.
        session_dir :
            The scratch directory for this assistant session.  Used by
            ``create_node_in_library`` to refresh ``NODE_INDEX.md`` after
            writing a new node, and to hold the ``workflow.py`` the assistant
            loop validates.
        verify :
            How deep ``validate_workflow`` checks when the model does not say —
            the user's Verify setting, so a model checking its own work runs it
            exactly when the user asked for it to be run.
        discovery :
            Where the library tools find nodes and write new ones; the
            process's :func:`~aiflow.discovery.get_discovery` when not given.
        """
        self.host = host
        self._discovery = discovery
        self._confirm = confirm
        self.auto_approve = auto_approve
        self.auto_apply_code = auto_apply_code
        self.session_dir = Path(session_dir) if session_dir is not None else None
        self.verify = verify
        #: Whether any tool call has already changed the canvas this run.
        self.canvas_written = False
        self.pending: dict[str, PendingConfirmation] = {}
        #: Set by :meth:`cancel_all`; a stopped run asks the user nothing more.
        self.stopped = False
        self._n_calls = 0
        self._lock = host.lock

    # -- helpers ----------------------------------------------------------- #

    @property
    def discovery(self) -> NodeDiscovery:
        """Where the library tools find nodes and write new ones."""
        return self._discovery if self._discovery is not None else get_discovery()

    @property
    def graph(self):
        # Read through the host every time: applying code or loading a file
        # rebinds host.graph to a brand-new Graph object.
        return self.host.graph

    def _log(self, level: str, message: str) -> None:
        try:
            self.host.log(level, message)
        except Exception:
            pass

    def _refresh(self) -> None:
        try:
            self.host.refresh()
        except Exception:
            self._log("warning", "[ai] canvas refresh failed after a tool call")

    def _write_artifact(self, code: str) -> None:
        """Put *code* in the session's ``workflow.py``.

        That file is the deliverable the generation prompt asks for and the one
        the repair prompt says to fix in place, so a model that delivered
        through a tool instead still leaves the next turn something to edit.
        """
        if self.session_dir is None:
            return
        try:
            (self.session_dir / "workflow.py").write_text(code, encoding="utf-8")
        except OSError as exc:
            self._log("warning", f"[ai] could not write workflow.py: {exc}")

    def roundtrip_canvas(self) -> str:
        """Check that the canvas survives being stored and read back.

        Returns ``""`` when it does, otherwise the reason it does not.  This is
        not a tool: it is part of handing a workflow over, so the loop calls it
        directly rather than leaving it to the model to think of.

        The file the canvas is stored to is written from the graph, so it holds
        the nodes, their inputs and the connections and nothing else.  Source
        that leans on something standing beside the nodes — a constant at module
        level, a value computed once outside them — applies cleanly and then
        comes back a ``NameError``.  Finding that here puts it in front of a
        repair turn instead of in front of the user the next time they open the
        file.
        """
        with tempfile.TemporaryDirectory(prefix="aiflow_roundtrip_") as tmp:
            # Scratch, not the session directory: what is stored here is the
            # graph's own rendering of the workflow, not the source the loop
            # validates and the repair prompt edits, and the two must not be
            # confused for each other.
            return self.host.roundtrip_workflow(Path(tmp))

    # -- dispatch ---------------------------------------------------------- #

    def call(self, name: str, args: dict[str, Any] | str | None = None) -> str:
        """Run tool *name* with *args* and return the text the model should see.

        Never raises: an unknown tool, bad arguments or a handler traceback all
        come back as an ``Error: …`` string so the model can correct itself.
        """
        if isinstance(args, str):
            try:
                args = json.loads(args) if args.strip() else {}
            except json.JSONDecodeError as exc:
                return f"Error: arguments were not valid JSON ({exc})."
        args = dict(args or {})

        spec = TOOLS_BY_NAME.get(name)
        if spec is None:
            known = ", ".join(sorted(TOOLS_BY_NAME))
            return f"Error: no tool named {name!r}. Available tools: {known}."

        if name not in READ_ONLY_TOOLS and self.host.is_running:
            return (
                f"Error: a node run is in progress, so {name} cannot run — it "
                "would edit the graph the run is executing. Tell the user to "
                "press Stop on the running node first, then try again. Reading "
                "tools still work."
            )

        if self._needs_confirmation(spec, args) and not self.auto_approve:
            refusal = self._ask(spec.name, args)
            if refusal is not None:
                return refusal

        self._n_calls += 1
        handler = getattr(self, f"_tool_{name}")
        try:
            with self._lock:
                result = handler(**args)
        except TypeError as exc:
            # Wrong/missing arguments — tell the model the schema it broke.
            return (
                f"Error calling {name}: {exc}. Expected arguments: "
                f"{json.dumps(spec.parameters['properties'])}"
            )
        except Exception as exc:
            self._log("error", f"[ai] tool {name} failed: {exc}")
            return f"Error calling {name}: {exc}\n{traceback.format_exc()[-800:]}"
        return result if isinstance(result, str) else json.dumps(result, default=repr)

    def _needs_confirmation(self, spec: ToolSpec, args: dict[str, Any]) -> bool:
        """Whether *spec* must be approved before it runs.

        Two calls are conditional, on the same principle: interrupt the user
        when something they have is at risk, not when the destructive-looking
        call would in fact destroy nothing.  Writing a workflow file for the
        first time, or putting a graph on an empty canvas, is not a loss.

        ``apply_workflow_code`` is also skipped when ``auto_apply_code`` is
        set — edit mode treats clicking Send as implicit approval — and when
        this run is the only thing that has put anything on the canvas, since
        then it is its own work it would be overwriting.
        """
        if spec.name == "save_workflow":
            # A first save is harmless; only replacing a file puts work at risk.
            return self.host.save_path(str(args.get("name", ""))).is_file()
        if spec.name == "apply_workflow_code":
            if self.auto_apply_code or self.canvas_written:
                return False
            return bool(getattr(self.graph, "nodes", None))
        return spec.destructive

    def _ask(self, tool: str, args: dict[str, Any]) -> str | None:
        """Ask the user about *tool*: ``None`` once approved, else why it did not run.

        There is no time limit.  The call waits until the user answers or the
        run is stopped (:meth:`cancel_all`): a call given up on for want of an
        answer would reach the model, and the user through its summary, as a
        decision nobody made.
        """
        if self._confirm is None:
            # Refusing is the safe answer for a destructive call.
            return (
                f"{NOT_RUN}{tool} needs the user's approval and there is no one "
                "to ask. Do without it."
            )
        pending = PendingConfirmation(
            id=f"cf{self._n_calls}-{tool}", tool=tool, args=args
        )
        self.pending[pending.id] = pending
        try:
            # Registered before the check, so a concurrent cancel_all either
            # sees this call or has already set the flag.
            if self.stopped:
                pending.cancelled = True
            else:
                self._confirm(pending)
                pending.event.wait()
        finally:
            self.pending.pop(pending.id, None)
        if pending.approved:
            return None
        if pending.cancelled:
            return (
                f"{NOT_RUN}the run was stopped before the user answered whether "
                f"to run {tool}."
            )
        return (
            f"{NOT_RUN}the user declined {tool}. Do not retry it; ask what they "
            "would like instead."
        )

    def resolve(self, pending_id: str, approve: bool) -> bool:
        """Answer a parked confirmation; ``False`` when the id is unknown."""
        pending = self.pending.get(pending_id)
        if pending is None:
            return False
        pending.approved = approve
        pending.event.set()
        return True

    def cancel_all(self) -> None:
        """Release every parked confirmation unapproved and ask nothing more.

        Used by Stop, and when a run ends with a call still waiting.
        """
        self.stopped = True
        for pending in list(self.pending.values()):
            pending.approved = False
            pending.cancelled = True
            pending.event.set()

    # -- reading tools ----------------------------------------------------- #

    def _tool_get_workflow_code(self) -> str:
        from aiflow.core.graph_to_workflow import graph_to_workflow_code

        return graph_to_workflow_code(
            self.graph, workflow_name=self.graph.label or "workflow"
        )

    def _tool_list_nodes(self) -> str:
        nodes = self.graph.nodes
        if not nodes:
            return "The canvas is empty."
        lines = []
        for label, node in nodes.items():
            cls = node.module_path
            inputs = []
            for pname, port in node.inputs.ports.items():
                value = getattr(port, "value", None)
                if value is None or (
                    hasattr(value, "__class__")
                    and value.__class__.__name__ == "NotData"
                ):
                    inputs.append(pname)
                else:
                    inputs.append(f"{pname}={value!r:.60}")
            outputs = list(node.outputs.ports.keys())
            lines.append(f"{label}: {cls}({', '.join(inputs)}) -> {', '.join(outputs)}")
        return "\n".join(lines)

    def _tool_list_edges(self) -> str:
        edges = list(self.graph.edges)
        if not edges:
            return "There are no connections."
        return "\n".join(
            f"{e.source}/{e.sourceHandle} > {e.target}/{e.targetHandle}" for e in edges
        )

    def _tool_get_node_source(self, label: str) -> str:
        import inspect

        from aiflow.core import GroupNode

        node = self.graph.nodes.get(label)
        if node is None:
            return f"Error: no node labelled {label!r}. {self._labels_hint()}"
        if isinstance(node, GroupNode):
            from aiflow.core.graph_to_workflow import graph_to_workflow_code

            return graph_to_workflow_code(node.subgraph, workflow_name=label)
        entry = NodeEntry(
            name=label,
            import_path=node.module_path,
            kind="function",
            library="",
            installed=True,
        )
        try:
            source = self.discovery.source(entry)
        except Exception:
            source = ""
        if source:
            return source
        # A node of no library: defined in the workflow, or restored from source.
        for target in (getattr(node, "node_function", None), type(node)):
            if target is None:
                continue
            try:
                return inspect.getsource(target)
            except (OSError, TypeError):
                continue
        return f"Error: the source of {label!r} is not available."

    def _tool_search_node_library(self, query: str) -> str:
        query = query.strip()
        if not query:
            return "Error: give a non-empty search query."
        discovery = self.discovery
        if not discovery.libraries() and not discovery.config.servers:
            return _NO_LIBRARY
        try:
            hits = discovery.search(query, limit=40)
        except Exception as exc:
            return f"Error: the node search failed ({exc})."
        if not hits:
            return (
                f"No node matches {query!r}. Try other words, or look through "
                "NODE_INDEX.md, which lists every installed node."
            )
        return "\n".join(
            node_line(entry, entry.import_path)
            + ("" if entry.installed else f" [not installed; from {entry.library}]")
            + (f" install: `{entry.install_hint}`" if entry.install_hint else "")
            for entry in hits
        )

    def _tool_list_saved_workflows(self) -> str:
        names: list[str] = []
        for directory in self.host.workflow_dirs:
            if not directory.is_dir():
                continue
            for path in sorted(directory.glob("*.py")) + sorted(
                directory.glob("*.json")
            ):
                names.append(path.stem)
        unique = sorted(set(names))
        return "\n".join(unique) if unique else "No saved workflows found."

    def _tool_validate_workflow(self, code: str, stop_after: str = "") -> str:
        from aiflow.ai.validation import validate_workflow_source

        # No answer from the model means the user's Verify setting decides: with
        # "Run it" chosen, a self-check that stopped at "constructs" would be
        # exactly the shallower check they turned off.
        stop_after = stop_after or self.verify
        result = validate_workflow_source(code, stop_after=stop_after, timeout_s=300)
        if result.stage == "complete":
            return f"OK — reached '{stop_after}' with {result.n_nodes} nodes."
        return f"Failed at {result.stage}:\n{result.error}"

    # -- editing tools ----------------------------------------------------- #

    def _tool_add_node(self, node_path: str, label: str) -> str:
        before = set(self.graph.nodes)
        self.host.add_node(node_path, label)
        added = set(self.graph.nodes) - before
        self._refresh()
        if not added:
            remote = self._remote_entry(node_path)
            if remote is not None:
                # The assistant cannot consent to running a server's source.
                return (
                    f"Error: {node_path!r} is a node of {remote.library} that is "
                    "not installed, so it cannot be added. "
                    + (
                        f"The user can install it (`{remote.install_hint}`) or "
                        if remote.install_hint
                        else "The user can "
                    )
                    + 'use it locally from the sidebar\'s search ("Use locally").'
                )
            return (
                f"Error: {node_path!r} could not be added — check the import "
                "path with search_node_library."
            )
        # add_node de-duplicates labels, so report the label that was really used.
        actual = label if label in added else added.pop()
        node = self.graph.nodes[actual]
        return (
            f"Added '{actual}' with inputs "
            f"({', '.join(node.inputs.ports)}) and outputs "
            f"({', '.join(node.outputs.ports)})."
        )

    def _remote_entry(self, import_path: str) -> NodeEntry | None:
        """The servers' node *import_path* if it is not installed, else
        ``None``."""
        if not self.discovery.config.servers:
            return None
        try:
            entries = self.discovery.search(import_path, mode="contains", limit=25)
        except Exception:
            return None
        return next(
            (e for e in entries if e.import_path == import_path and not e.installed),
            None,
        )

    def _tool_add_edge(
        self, source: str, source_port: str, target: str, target_port: str
    ) -> str:
        from aiflow.core.graph import Edge

        for label in (source, target):
            if label not in self.graph.nodes:
                return f"Error: no node labelled {label!r}. {self._labels_hint()}"
        src_node, tgt_node = self.graph.nodes[source], self.graph.nodes[target]
        if source_port not in src_node.outputs:
            return (
                f"Error: '{source}' has no output port {source_port!r}; it has "
                f"({', '.join(src_node.outputs.ports)})."
            )
        if target_port not in tgt_node.inputs:
            return (
                f"Error: '{target}' has no input port {target_port!r}; it has "
                f"({', '.join(tgt_node.inputs.ports)})."
            )
        self.graph.add_edge(
            Edge(
                source=source,
                sourceHandle=source_port,
                target=target,
                targetHandle=target_port,
            )
        )
        self._refresh()
        return f"Connected {source}/{source_port} > {target}/{target_port}."

    def _tool_set_node_input(self, label: str, port: str, value: str) -> str:
        if label not in self.graph.nodes:
            return f"Error: no node labelled {label!r}. {self._labels_hint()}"
        try:
            parsed = json.loads(value) if isinstance(value, str) else value
        except (json.JSONDecodeError, TypeError):
            parsed = value  # a bare string the model did not quote
        self.graph.change_node_input(label, port, parsed)
        self._refresh()
        return f"Set {label}.{port} = {parsed!r}."

    def _tool_rename_node(self, old_label: str, new_label: str) -> str:
        if old_label not in self.graph.nodes:
            return f"Error: no node labelled {old_label!r}. {self._labels_hint()}"
        self.graph.rename_node(old_label, new_label)
        self._refresh()
        return f"Renamed '{old_label}' to '{new_label}'."

    # -- destructive tools ------------------------------------------------- #

    def _tool_delete_node(self, label: str) -> str:
        if label not in self.graph.nodes:
            return f"Error: no node labelled {label!r}. {self._labels_hint()}"
        self.graph.delete_node(label)
        self._refresh()
        return f"Deleted '{label}'."

    def _tool_delete_edge(
        self, source: str, source_port: str, target: str, target_port: str
    ) -> str:
        before = len(self.graph.edges)
        self.graph.delete_edge(source, source_port, target, target_port)
        self._refresh()
        if len(self.graph.edges) == before:
            return (
                f"Error: no connection {source}/{source_port} > "
                f"{target}/{target_port} exists."
            )
        return f"Removed {source}/{source_port} > {target}/{target_port}."

    def _tool_clear_workflow(self) -> str:
        self.host.clear()
        return "The canvas is now empty."

    def _tool_apply_workflow_code(self, code: str) -> str:
        before = self.graph
        self.host.apply_workflow_code(code)
        if self.host.graph is before:
            # The host logs why code did not build and keeps the graph, so an
            # unchanged graph object is how a parse failure shows up here.
            return (
                "Error: the code could not be turned into a graph. Check the "
                "Log panel; the canvas is unchanged."
            )
        # This tool is the assistant's other way of delivering a workflow, and
        # on its own it reaches the canvas without ever being run.  Mirroring
        # the source to the file the loop judges puts it back on the ladder.
        self.canvas_written = True
        self._write_artifact(code)
        return (
            f"Applied. The canvas now holds {len(self.graph.nodes)} nodes and "
            f"{len(self.graph.edges)} connections."
        )

    def _tool_run_workflow(self) -> str:
        result = self.graph.run()
        self._refresh()
        rendered = "\n".join(
            f"  {label}: {_render_outputs(ports)}" for label, ports in result.items()
        )
        return f"Ran the workflow. Outputs:\n{rendered}"

    def _tool_run_node(self, label: str) -> str:
        if label not in self.graph.nodes:
            return f"Error: no node labelled {label!r}. {self._labels_hint()}"
        outputs = self.graph.pull_node(label, logger=self._log)
        self._refresh()
        return f"Ran '{label}'. Outputs: {_render_outputs(outputs)}"

    def _tool_create_node_in_library(self, module: str, code: str) -> str:
        # Validate syntax before touching the filesystem.
        try:
            compile(code, "<node>", "exec")
        except SyntaxError as exc:
            return f"Error: syntax error in the provided code — {exc}."
        if "@as_function_node" not in code:
            return (
                "Error: the code does not contain @as_function_node. "
                "Only @as_function_node decorated functions can be added."
            )
        module = module.strip()
        discovery = self.discovery
        # The new node is appended to the module's nodes, if it has any; a new
        # module imports the decorator first.
        custom = next((lib for lib in discovery.libraries() if lib.writable), None)
        previous = None
        # The module, or the outermost package, the write creates.
        created = module
        if custom is not None and f"{custom.name}.{module}" in discovery.modules(
            custom.name
        ):
            path = custom.root.joinpath(*module.split(".")).with_suffix(".py")
            previous = path.read_text(encoding="utf-8")
        elif custom is not None:
            parts = module.split(".")
            created = next(
                (
                    ".".join(parts[:i])
                    for i in range(1, len(parts))
                    if not custom.root.joinpath(*parts[:i]).exists()
                ),
                module,
            )
        before = (
            _NEW_MODULE_HEADER if previous is None else previous.rstrip() + "\n\n\n"
        )
        try:
            written = discovery.write_module(module, before + code.strip() + "\n")
        except (PermissionError, ValueError) as exc:
            return f"Error: {exc}"
        broken = [e.error for e in discovery.nodes(written) if e.kind == "error"]
        if broken:
            # Put the module back as it was, so its other nodes keep working.
            if previous is None:
                discovery.remove_module(created)
            else:
                discovery.write_module(module, previous)
            return (
                f"Error: the node was not added; with it, module {written} "
                f"cannot be imported: {broken[0]}"
            )

        # Refresh NODE_INDEX.md so the model can discover the new node immediately.
        if self.session_dir is not None:
            try:
                write_node_index(discovery, self.session_dir)
            except Exception as exc:
                return (
                    f"Node written to module {written}, but NODE_INDEX.md could "
                    f"not be refreshed ({exc}). Use search_node_library to verify."
                )
        return (
            f"Node written to module {written}; import it from there. "
            "NODE_INDEX.md refreshed — use search_node_library to confirm."
        )

    def _tool_save_workflow(self, name: str) -> str:
        self.host.save(name)
        return f"Saved as '{Path(name).stem}'."

    def _tool_load_workflow(self, name: str) -> str:
        before = self.host.graph
        self.host.load(name)
        if self.host.graph is before:  # a load that happens replaces the graph
            return (
                f"Error: no workflow {name!r} could be loaded; the canvas is "
                "unchanged. list_saved_workflows gives the names, and the log "
                "says why a file failed."
            )
        return (
            f"Loaded '{name}': {len(self.graph.nodes)} nodes, "
            f"{len(self.graph.edges)} connections."
        )

    # -- small shared helpers ---------------------------------------------- #

    def _labels_hint(self) -> str:
        labels = ", ".join(self.graph.nodes) or "(none)"
        return f"Nodes on the canvas: {labels}."
