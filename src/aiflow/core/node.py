"""
node.py
────────
Node hierarchy and node-creation decorators for the graph system.

Public API
----------
    Node                    Base graph node
    GroupNode               Node wrapping an executable subgraph
    FunctionNode            Node that wraps a plain Python function
    as_function_node        Decorator: function  → FunctionNode class
    as_inp_dataclass_node   Decorator: dataclass → input  Node class
    as_out_dataclass_node   Decorator: dataclass → output Node class
    as_macro_node           Placeholder passthrough decorator
    get_node_from_path      Import a node class from a dotted path or .py file
    run_closure_with_input  Execute a partially-wired node with extra kwargs
"""

from __future__ import annotations

import ast
import copy
import importlib
import inspect
import logging
import textwrap
import weakref
from dataclasses import MISSING, dataclass, fields
from typing import TYPE_CHECKING, Any

from .ports import (
    NotData,
    Port,
    PortCollection,
    PortList,
    declared_port_list,
    get_port_list,
    is_port_list_port,
)

if TYPE_CHECKING:
    from collections.abc import Callable
    from datetime import datetime

    from .graph import BoundaryPort, Graph

__all__ = [
    "Node",
    "GroupNode",
    "FunctionNode",
    "as_function_node",
    "as_inp_dataclass_node",
    "as_out_dataclass_node",
    "as_macro_node",
    "get_node_from_path",
    "create_node_from_source",
    "create_node_from_source_or_path",
    "run_closure_with_input",
]


# ---------------------------------------------------------------------------
# Import helper
# ---------------------------------------------------------------------------


def _node_wants_storage(node: "Node") -> bool:
    """
    Return True if this node has opted into hash-based storage.
    A node opts in by having an input port named 'store' with value True.
    Nodes without a 'store' port never interact with the database.
    The 'store' port is intentionally excluded from hash computation so
    that toggling store=True never invalidates existing cached results.
    """
    store_port = node.inputs.ports.get("store")
    if store_port is None:
        return False
    val = store_port._value
    return val is True or val == "True"


def get_node_from_path(
    import_path: str,
    log=None,
    graph=None,
    debug: bool = False,
) -> Node | None:
    """Import and instantiate a node from a dotted path or ``.py`` file.

    Parameters
    ----------
    import_path:
        Dotted module path (``pkg.sub.ClassName``), a plain module name,
        or a filesystem path to a ``.py`` file.
    log:
        Optional logger with an ``append_stderr`` method.
    graph:
        Optional :class:`~graph.Graph`; used for ``force_module_reload``.
    debug:
        When ``True``, print debug information to *stdout* in addition to
        emitting a :mod:`logging` DEBUG record.
    """
    import importlib.util
    import os
    import sys

    # ── Determine reload policy ───────────────────────────────────────────
    if graph is not None and getattr(graph, "force_module_reload", None) is not None:
        force_reload = graph.force_module_reload
    else:
        force_reload = os.getenv("PYIRONFLOW_RELOAD_MODULES", "false").lower() == "true"

    # ── Case 1: filesystem .py file ───────────────────────────────────────
    if os.path.isfile(import_path) and import_path.endswith(".py"):
        module_name = os.path.splitext(os.path.basename(import_path))[0]
        spec = importlib.util.spec_from_file_location(module_name, import_path)
        if spec is None or spec.loader is None:
            _log_error(log, f"Cannot create module spec for: {import_path}")
            return None
        module = importlib.util.module_from_spec(spec)
        try:
            spec.loader.exec_module(module)  # type: ignore[union-attr]
        except Exception as exc:
            _log_error(log, f"Error loading module from {import_path}: {exc}")
            return None
        node = module()
        return as_function_node(node.outputs.keys())(node._func)()

    # ── Case 2: dotted path or plain module name ──────────────────────────
    module_path, _, attr_name = import_path.rpartition(".")

    if debug:
        # Use print() so that pytest's capsys captures the output.
        # logging.debug() is also emitted for library consumers who
        # configure a log handler.
        debug_lines = [
            "[get_node_from_path] DEBUG:",
            f"  import_path   = {import_path}",
            f"  module_path   = {module_path}",
            f"  attr_name     = {attr_name}",
            f"  force_reload  = {force_reload}",
            f"  in sys.modules= {module_path in sys.modules}",
        ]
        debug_msg = "\n".join(debug_lines)
        print(debug_msg)  # → captured.out in tests
        logging.debug(debug_msg)  # → log handlers if configured

    try:
        if module_path:
            if force_reload and module_path in sys.modules:
                if debug:
                    print(f"  -> RELOADING module: {module_path}")
                module = importlib.reload(sys.modules[module_path])
                if debug:
                    print(f"  -> Reloaded from: {module.__file__}")
            else:
                if debug:
                    print(f"  -> IMPORTING module: {module_path}")
                module = importlib.import_module(module_path)
                if debug:
                    print(f"  -> Imported from: {module.__file__}")

            node_class = getattr(module, attr_name)
            if debug:
                print(f"  -> node_class  : {node_class}")
                print(f"  -> node_class module: {node_class.__module__}")
            node = node_class()
            if debug:
                print(f"  -> instance id : {id(node)}")
            return node

        else:
            # Plain module name → return module object
            if force_reload and attr_name in sys.modules:
                return importlib.reload(sys.modules[attr_name])
            return importlib.import_module(attr_name)

    except Exception as exc:
        _log_error(log, f"Error importing '{import_path}': {exc}")
        return None


def _log_error(log, message: str) -> None:
    if log is None:
        logging.error(message)
    else:
        log.append_stderr(message)


# ---------------------------------------------------------------------------
# Source-based node creation helpers
# ---------------------------------------------------------------------------


def create_node_from_source(
    source: str, qualname: str
) -> "tuple[Node | None, str | None]":
    """Exec stored source code and return ``(node_instance, error_reason)``.

    On success ``error_reason`` is ``None``.  On failure ``node_instance`` is
    ``None`` and ``error_reason`` is a human-readable description of what went
    wrong, suitable for inclusion in a ``RuntimeError`` message.

    The source is executed in a namespace that already contains the most
    commonly needed decorators and base types so that simple ``@as_function_node``
    and ``@group_node`` snippets work without additional imports inside the
    source.

    Parameters
    ----------
    source:
        Raw Python source code that defines the node class.
    qualname:
        The simple name of the class/function to look up after exec (e.g.
        ``"MyNode"``).

    Returns
    -------
    (node, None)
        On success.
    (None, reason_string)
        On failure.
    """
    try:
        import linecache

        from .groups import group_node

        ns: dict = {
            "__name__": "__main__",
            "as_function_node": as_function_node,
            "as_inp_dataclass_node": as_inp_dataclass_node,
            "as_out_dataclass_node": as_out_dataclass_node,
            "group_node": group_node,
            "Node": Node,
        }
        # PEP 563: make all annotations lazy strings so that references to
        # types not present in the exec namespace (e.g. "pd.DataFrame",
        # "Atoms") do not raise NameError at function-definition time.
        src = "from __future__ import annotations\n" + source

        # Populate linecache so that inspect.getsource() can find the source
        # of functions defined by this exec — identical to how IPython makes
        # notebook-cell source discoverable.  Without this, the @as_function_node
        # decorator's inference of output port names from return-variable names
        # silently fails (OSError from inspect.getsource → _captured_source=None
        # → no labels inferred → ValueError at decoration time).
        _filename = "<node_source>"
        _lines = src.splitlines(True)
        linecache.cache[_filename] = (len(src), None, _lines, _filename)

        exec(compile(src, _filename, "exec"), ns)  # noqa: S102
        cls = ns.get(qualname)
        if cls is None:
            available = [k for k in ns if not k.startswith("_")]
            return None, (
                f"exec succeeded but '{qualname}' was not defined in the namespace "
                f"(available names: {available})"
            )
        return cls(), None
    except Exception as e:
        return None, f"{type(e).__name__}: {e}"


def create_node_from_source_or_path(
    name: str,
    import_path: str | None = None,
    source: str | None = None,
    graph=None,
    log=None,
) -> "Node":
    """Create a node by trying source first, then falling back to import path.

    Parameters
    ----------
    name:
        The simple name (qualname) of the node class, used for source
        reconstruction and logging.
    import_path:
        Dotted Python import path (``pkg.sub.ClassName``).  Used as fallback
        when *source* is not provided or when exec fails.
    source:
        Raw Python source code that defines the node.  Tried first when
        non-empty.
    graph:
        Optional :class:`~graph.Graph` forwarded to :func:`get_node_from_path`.
    log:
        Optional logger with an ``append_stderr`` method.

    Returns
    -------
    Node
        The instantiated node.

    Raises
    ------
    RuntimeError
        When neither source nor import path yields a node, with a message that
        includes both failure reasons.
    """
    # Normalise empty strings to None
    source = source or None
    import_path = import_path or None

    src_err: str | None = None

    if source is not None:
        node, src_err = create_node_from_source(source, name)
        if node is not None:
            logging.info(
                f"create_node_from_source_or_path: '{name}' created from source"
            )
            return node
        logging.warning(
            f"create_node_from_source_or_path: source exec failed for '{name}': {src_err}"
        )

    if import_path is not None:
        node = get_node_from_path(import_path, log=log, graph=graph)
        if node is not None:
            logging.info(
                f"create_node_from_source_or_path: '{name}' created via import fallback"
            )
            return node

    # Both failed — compose a clear error message
    parts = []
    if source is not None:
        parts.append(f"source exec: {src_err}")
    else:
        parts.append("source: not provided")
    if import_path is not None:
        parts.append(f"import path '{import_path}': failed (check logs for details)")
    else:
        parts.append("import path: not provided")

    raise RuntimeError(
        f"Cannot create node '{name}'. Both strategies failed.\n"
        + "\n".join(f"  • {p}" for p in parts)
    )


# ---------------------------------------------------------------------------
# Reserved port names
# ---------------------------------------------------------------------------

#: Ports that control execution behaviour and must never affect the node hash.
RESERVED_PORTS: frozenset[str] = frozenset({"store", "executor", "debug"})

#: Canonical (port_type, default) for each reserved port, used when auto-creating
#: a reserved port that was not declared in the function/dataclass signature.
_RESERVED_PORT_DEFAULTS: dict[str, tuple] = {
    "store": (bool, False),
    "executor": (object, None),
    "debug": (bool, False),
}


def set_reserved_port(node: "Node", name: str, value: Any) -> None:
    """Set a reserved port on *node*, creating it if it is not there yet.

    A reserved port only exists when it was passed to the constructor, which is
    fine while you are writing the node down — but a node rebuilt from the
    instance database has no reserved ports at all: they are excluded from the
    hash, and therefore from what is stored.  ``node.inputs.executor = ex``
    then raises, and a recovered workflow silently runs locally, recomputing
    the very job it was supposed to collect.  This is how a caller puts one
    back.
    """
    if name not in RESERVED_PORTS:
        raise ValueError(
            f"{name!r} is not a reserved port; use node.inputs[{name!r}].value"
        )
    if name in node.inputs:
        node.inputs[name].value = value
        return
    port_type, default = _RESERVED_PORT_DEFAULTS[name]
    node.inputs.add(
        name,
        port_type=port_type,
        default=default,
        value=value,
        has_explicit_default=True,
    )


# ---------------------------------------------------------------------------
# Port default comparison
# ---------------------------------------------------------------------------


def _differs_from_default(value: Any, default: Any) -> bool:
    """Return ``True`` when *value* is meaningfully different from *default*.

    Serialisation needs to know which ports still carry their declared default
    (and can therefore be omitted) and which carry user data.  A bare
    ``value != default`` is not safe for that test: numpy arrays, pandas frames
    and similar objects return an element-wise result from ``__ne__``, and
    ``bool()`` of it raises ``ValueError: The truth value of an array with more
    than one element is ambiguous``.  That happens for *any* default — numpy
    broadcasts against ``None``, ``0`` and ``"x"`` alike — so the failure is on
    the value side and cannot be avoided by constraining defaults.

    Defaults are restricted to JSON primitives (see
    :func:`~aiflow.core.ports.validate_port_default`), so a value whose comparison
    does not yield a plain ``bool`` is necessarily not that primitive and
    therefore differs.
    """
    if value is default:
        return False
    try:
        return bool(value != default)
    except (ValueError, TypeError):
        return True


# ---------------------------------------------------------------------------
# Execution status
# ---------------------------------------------------------------------------


class NodeStatus:
    """Execution state of a node, recorded on ``Node.last_run_status``.

    Plain strings rather than an ``Enum``: the values travel verbatim through
    the GUI data payload to the React canvas, where ``NODE_STATE_COLOR`` in
    ``theme.ts`` maps them to an indicator colour.  Any new member here needs a
    matching entry there.
    """

    NOT_RUN = "NotRun"
    QUEUED = "Queued"
    RUNNING = "Running"
    #: Handed to a cluster executor and check-pointed in the database.  Unlike
    #: RUNNING this outlives the session: a canvas reopened after the kernel
    #: died shows it on any node whose job is still out there, so the work in
    #: the queue is visible without running anything.
    SUBMITTED = "Submitted"
    SUCCESS = "Success"
    CACHED = "LoadedFromCache"
    #: Input just changed and the new hash is already in the cache — the next
    #: run will restore the stored result rather than recompute it.
    WILL_LOAD_FROM_CACHE = "WillLoadFromCache"
    FAILED = "Failed"
    #: Queued, but the run was stopped before this node started.  Distinct from
    #: FAILED: nothing went wrong, the user simply asked the run to end.
    CANCELLED = "Cancelled"


# ---------------------------------------------------------------------------
# Node
# ---------------------------------------------------------------------------


class Node:
    """Base graph node with hierarchical parent reference.

    Parameters
    ----------
    label:
        Human-readable node identifier.
    parent:
        Parent :class:`GroupNode` when nested; ``None`` for top-level nodes.
    """

    #: Execution state of the most recent run — see :class:`NodeStatus`.
    #: Class-level so nodes built by ``__new__`` (``copy()``, unpickling) also
    #: have it without an ``__init__`` pass.
    last_run_status: str = NodeStatus.NOT_RUN
    #: Run metadata recorded in the database row; set by :meth:`run`.
    _start_time: datetime | None = None
    _execution_time: float | None = None
    _user: str | None = None
    #: Hash of the node this one was derived from (a sweep's template, the
    #: previous run of a resubmitted job), stored as the row's ``master_hash``.
    _hash_parent: str | None = None
    #: Source code of the node definition, when it could be captured.
    _source: str | None = None

    #: Set on the classes the node decorators generate (``as_function_node``,
    #: ``as_inp_dataclass_node``, ``as_out_dataclass_node``).  Declared without a
    #: value: code tests for them with ``hasattr``.
    node_type: str
    _original_func: Callable[..., Any]
    _isolate_default: bool
    _is_inp_dataclass_node: bool
    _original_dataclass: type

    def __init__(self, label: str, parent: GroupNode | None = None):
        self.label = label
        self.parent = parent
        self._graph: Graph | None = None
        self.expanded: bool = False
        self.inputs = PortCollection(self)
        self.outputs = PortCollection(self)

    # ------------------------------------------------------------------ #
    #  Port registration helpers                                           #
    # ------------------------------------------------------------------ #

    def add_input(
        self,
        name: str,
        port_type: type | str | None = None,
        default: Any = None,
        value: Any = None,
        has_explicit_default: bool = False,
    ) -> None:
        """Add an input port; raises if name already exists."""
        if name in self.inputs.ports:
            raise ValueError(
                f"Input port '{name}' already exists on node '{self.label}'"
            )
        self.inputs.add(name, port_type, default, value, has_explicit_default)

    def add_output(
        self,
        name: str,
        port_type: type | str | None = None,
        default: Any = None,
        value: Any = None,
        has_explicit_default: bool = False,
    ) -> None:
        """Add an output port; raises if name already exists."""
        if name in self.outputs.ports:
            raise ValueError(
                f"Output port '{name}' already exists on node '{self.label}'"
            )
        self.outputs.add(name, port_type, default, value, has_explicit_default)

    # ------------------------------------------------------------------ #
    #  Execution                                                           #
    # ------------------------------------------------------------------ #

    def execute(self) -> None:
        """Run node logic. Must be implemented by concrete subclasses."""
        raise NotImplementedError("Subclasses must implement execute()")

    def run(self, db=None) -> Any:
        import getpass
        from datetime import datetime

        try:
            from aiflow import database
        except ImportError:
            database = None

        wants_storage = _node_wants_storage(self)

        # ── Attempt restore (only if store=True AND outputs were stored) ──
        if wants_storage and database is not None and db is not None:
            try:
                restored = database.restore_node_outputs(self, db)
                if restored:
                    self.last_run_status = NodeStatus.CACHED
                    return self._collect_outputs()
            except Exception:
                pass

        # ── Execute ───────────────────────────────────────────────────────
        # Status is also driven by Graph._execute_nodes() when this node runs
        # as part of a graph; setting it here covers standalone node.run().
        self._start_time = datetime.now()
        # Who ran it is known before it runs, and the two rows that most need
        # saying so — a submission check-point and a failure — never reach the
        # success path below.  ``_execution_time`` genuinely cannot be set here;
        # this one can.
        self._user = getpass.getuser()
        from .remote_cache import NodeSubmitted

        try:
            self.execute()
        except NodeSubmitted:
            # The work is in the queue and this run is not waiting for it.
            # Nothing failed — marking it Failed here would both lie on the
            # canvas and overwrite the check-point row the submission wrote.
            self.last_run_status = NodeStatus.SUBMITTED
            raise
        except Exception:
            self.last_run_status = NodeStatus.FAILED
            raise
        self.last_run_status = NodeStatus.SUCCESS
        out = self._collect_outputs()
        self._execution_time = (datetime.now() - self._start_time).total_seconds()

        # Storage is now handled entirely by Graph.run() which has access
        # to the full graph needed for upstream hash resolution.
        # Node.run() no longer calls store directly.

        return out

    def _collect_outputs(self) -> Any:
        """Return single value or tuple depending on output count."""
        outputs = list(self.outputs.values())
        if len(outputs) == 1:
            return outputs[0].value
        return tuple(p.value for p in outputs)

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        """Functional-style invocation: set inputs then :meth:`run`."""
        input_names = list(self.inputs.ports.keys())
        if len(args) > len(input_names):
            raise TypeError(
                f"{self.__class__.__name__} takes at most "
                f"{len(input_names)} positional arguments ({len(args)} given)"
            )
        for name, value in zip(input_names, args):
            self.inputs[name].value = value
        for key, value in kwargs.items():
            if key not in self.inputs:
                raise TypeError(f"Unexpected keyword argument '{key}'")
            self.inputs[key].value = value
        return self.run()

    def pull(self) -> Any:
        """Pull-based execution. Returns same format as run().

        When called as a standalone calculator (e.g. from MapCalculatorOnStructures),
        this node must execute unconditionally even if the top-level graph
        classifies it as reference-only. The force_execute flag overrides
        the _is_node_reference_only skip for this specific node label.
        """
        if self._graph is None:
            self.execute()
            outputs = list(self.outputs.ports.values())
            if len(outputs) == 1:
                return outputs[0].value
            return {p.label: p.value for p in outputs if p.label != "self"}

        result = self._graph.pull_node(self.label, force_execute=self.label)
        if len(result) == 1:
            return list(result.values())[0]
        return tuple(result.values())

    # ------------------------------------------------------------------ #
    #  Looking at the queue job behind this node                          #
    # ------------------------------------------------------------------ #

    def _queue_cache_directory(self) -> str:
        """Where the queue would have written this node's result, or ``""``.

        First from the executor wired to this node, which is authoritative and
        needs nothing else; failing that from the database, which remembers the
        executor of a node submitted in an earlier session (see
        :func:`aiflow.core.remote_cache.cache_directory_for`).
        """
        from .remote_cache import cache_directory_for, executor_cache_directory

        port = self.inputs.ports.get("executor")
        executor = getattr(port, "_value", None)
        if executor is not None:
            directory = executor_cache_directory(executor)
            if directory:
                return directory

        db = getattr(getattr(self, "_graph", None), "_db", None)
        if db is None:
            return ""
        from .remote_cache import recovery_hash

        node_hash = recovery_hash(self)
        if node_hash is None:
            return ""
        try:
            return cache_directory_for(db, db.read(node_hash))
        except Exception:
            return ""

    def job_report(self, quiet: bool = False) -> dict:
        """What became of the queue job for this node.

        The notebook half of the GUI's job button, and the answer to the
        question a ``Submitted`` node always raises: is it still running, did it
        finish and only need collecting, or did it die?  Prints the report —
        scheduler state, exit code, requested versus used memory, the working
        directory's files and the tail of what the job wrote — and returns it as a
        dict, so it is as useful in an ``if`` as it is on screen.

        ``{}`` when this node has no cluster history: no executor, no cache
        directory, or no hash to look one up with.
        """
        from .remote_cache import format_job_report, job_report, recovery_hash

        node_hash = recovery_hash(self)
        cache_directory = self._queue_cache_directory()
        if not node_hash or not cache_directory:
            if not quiet:
                print(
                    f"'{self.label}' has no queue history: it was not run on a "
                    f"cluster executor with a cache directory."
                )
            return {}

        report = job_report(cache_directory, node_hash, label=self.label)
        if not quiet:
            print(format_job_report(report))
        return report

    def job_file(self, name: str, lines: int = 200, quiet: bool = False) -> str:
        """Print the tail of one file from this node's job working directory.

        Bounded on purpose — see :func:`aiflow.core.remote_cache.read_working_file`;
        ``job_report()`` lists what is there to read, including the sizes that
        explain why only the tail is offered.
        """
        from .remote_cache import read_working_file, recovery_hash

        chunk = read_working_file(
            self._queue_cache_directory(),
            recovery_hash(self) or "",
            name,
            tail_lines=lines,
        )
        if not quiet:
            print(chunk["error"] or chunk["text"])
        return chunk["text"]

    # ------------------------------------------------------------------ #
    #  Value resolution (used by FunctionNode and executor)               #
    # ------------------------------------------------------------------ #

    def _get_value(self, inp_port: Any, inp_type: Any) -> Any:
        """Resolve the actual argument value for a port during execution."""
        if isinstance(inp_port, Node):
            val = (
                inp_port.copy()
                if inp_type == "Node"
                else inp_port.outputs.data["value"][0]
            )
        elif isinstance(inp_port, Port):
            val = inp_port.node if inp_type in ("Node", Node) else inp_port.value
        elif hasattr(inp_port, "data"):
            val = inp_port.data["node"][0]
        else:
            val = inp_port

        if isinstance(val, Node):
            try:
                try:
                    import aiflow.database as _pdb
                except ImportError:
                    _pdb = None
                val._hash_parent = _pdb.get_hash(val) if _pdb else None
            except Exception as exc:
                logging.warning(
                    "Error hashing node %s: %s", getattr(val, "label", None), exc
                )
                val._hash_parent = None

        return val

    # ------------------------------------------------------------------ #
    #  Copy / serialisation                                                #
    # ------------------------------------------------------------------ #

    def copy(self) -> "Node":
        """Deep-copy without graph association (for closure semantics)."""
        cls = self.__class__
        new_node: Node = cls.__new__(cls)
        new_node.label = self.label
        new_node.parent = self.parent
        new_node._graph = self._graph
        new_node.expanded = getattr(self, "expanded", False)
        for attr in ("func", "state", "_module_path"):
            if hasattr(self, attr):
                setattr(new_node, attr, getattr(self, attr))

        new_node.inputs = PortCollection(new_node)
        for name, port in self.inputs.ports.items():
            new_node.inputs.add(
                name,
                port.type,
                port.default,
                port.value,
                has_explicit_default=port._has_explicit_default,
            )
            new_node.inputs[name].ready = port.ready

        new_node.outputs = PortCollection(new_node)
        for name, port in self.outputs.ports.items():
            new_node.outputs.add(
                name,
                port.type,
                port.default,
                port.default,
                has_explicit_default=port._has_explicit_default,
            )
            new_node.outputs[name].ready = False

        if self._graph is not None:
            new_node._graph = self._graph.copy()
            new_node._graph.nodes[self.label] = new_node
        else:
            new_node._graph = None
        return new_node

    def __getstate__(self) -> dict:
        return {
            "type": getattr(
                self,
                "_module_path",
                f"{self.__class__.__module__}.{self.__class__.__name__}",
            ),
            "label": self.label,
            "parent": (
                self.parent
                if isinstance(self.parent, str)
                else getattr(self.parent, "label", None)
                if self.parent
                else None
            ),
            "expanded": getattr(self, "expanded", None),
            "inputs": {
                name: {"value": port.value}
                for name, port in self.inputs.ports.items()
                if _differs_from_default(port.value, port.default)
                and not isinstance(port.value, (Node, Port))
                and not port.connected
            },
        }

    def __setstate__(self, state: dict) -> None:
        self.label = state.get("label", "")
        self.parent = None
        self.expanded = state.get("expanded", False)
        if "type" in state:
            self._module_path = state["type"]
        # Guard: inputs may not exist if __init__ was bypassed via __new__
        if not hasattr(self, "inputs"):
            self.inputs = PortCollection(self)
            self.outputs = PortCollection(self)
            self._graph = None
        for inp_name, inp_data in state.get("inputs", {}).items():
            if inp_name in self.inputs:
                self.inputs[inp_name].value = inp_data["value"]
        if "state" in state:
            self.state = state["state"]


# ---------------------------------------------------------------------------
# GroupNode
# ---------------------------------------------------------------------------


def _reconstruct_group_node() -> "GroupNode":
    """Pickle reconstruction helper for GroupNode — returns uninitialised shell."""
    return object.__new__(GroupNode)


_PICKLE_SCALAR_TYPES = (str, int, float, bool, type(None))


def _live_nonscalar_group_inputs(group: "GroupNode") -> dict:
    """Surface input values of *group* that the save format would drop.

    Port-object chain references (stored by add_edge) are resolved to the
    concrete value, as in GroupNode._push_value.  Reserved ports are skipped:
    a live executor is not picklable, and the worker must not resubmit.
    """
    live = {}
    for name, port in group.inputs.ports.items():
        if name in RESERVED_PORTS or is_port_list_port(port):
            continue
        val = port._value
        depth = 0
        while isinstance(val, Port) and depth < 100:
            val = val._value
            depth += 1
        if val is NotData or isinstance(val, Port):
            continue
        if isinstance(val, _PICKLE_SCALAR_TYPES):
            continue
        live[name] = val
    return live


def _serialise_port(port) -> dict:
    """
    Convert a Port to a JSON/pickle-safe dict.

    Always includes 'value' and 'default' keys even when None so that
    _restore_port_from_dict can distinguish 'explicitly set to None'
    from 'key absent'.
    """
    type_hint = port.type
    if type_hint is not None and not isinstance(type_hint, str):
        if isinstance(type_hint, type):
            try:
                type_hint = f"{type_hint.__module__}.{type_hint.__qualname__}"
            except AttributeError:
                type_hint = str(type_hint)
        else:
            # A subscripted typing construct is not a class, and its
            # __qualname__ is the bare name — "Optional" for Optional[str] —
            # so going through it would silently drop the argument and bring
            # the port back as an unrenderable non-primitive.  str() keeps it.
            type_hint = str(type_hint)
    value = port._value
    if not isinstance(value, (str, int, float, bool, type(None))):
        value = None
    default = port.default
    if not isinstance(default, (str, int, float, bool, type(None))):
        default = None
    out = {
        "type": type_hint,
        "value": value,  # always present, may be None
        "default": default,  # always present, may be None
        "has_explicit_default": port._has_explicit_default,
        "ready": port.ready,
    }
    # A PortList is not a primitive, so the nulling above would erase the
    # declaration; carry it separately.
    port_list = get_port_list(port)
    if port_list is not None:
        out["portlist"] = port_list.to_dict()
    if getattr(port, "_portlist_parent", None):
        out["portlist_parent"] = port._portlist_parent
    return out


def _repair_unsubscripted_port_types(node) -> None:
    """Give back type arguments that an older save dropped.

    ``_serialise_port`` used to write every hint through ``__qualname__``,
    which collapses ``Optional[str]`` to the bare special form
    ``typing.Optional``.  A port carrying that reads as non-primitive, so the
    GUI shows no field to type into — and rows written before the fix still
    hold it.  The factory signature has the real annotation, so take it there.
    """
    import typing as _typing

    special = getattr(_typing, "_SpecialForm", ())
    damaged = [
        name
        for name, port in node.inputs.ports.items()
        if isinstance(port.type, special)
    ]
    if not damaged:
        return
    try:
        factory = getattr(
            importlib.import_module(node._factory_module), node._factory_name
        )
        hints = _typing.get_type_hints(getattr(factory, "_fn", factory))
    except Exception:
        return
    for name in damaged:
        if name in hints:
            node.inputs.ports[name].type = hints[name]


def _restore_port_from_dict(collection, port_name: str, pdata: dict) -> None:
    import importlib as _importlib

    type_hint = pdata.get("type")
    if isinstance(type_hint, str):
        try:
            module_path, _, cls_name = type_hint.rpartition(".")
            if module_path:
                mod = _importlib.import_module(module_path)
                type_hint = getattr(mod, cls_name, type_hint)
        except Exception:
            pass
    if isinstance(type_hint, str):
        # Still a string: either a subscripted generic, which no attribute
        # lookup can produce, or a name that did not import.  _resolve_type
        # evaluates the former and hands the latter straight back.
        from .ports import _resolve_type

        type_hint = _resolve_type(type_hint)

    if port_name not in collection.ports:
        # Add port WITHOUT value — Port.__init__ loses None
        collection.add(
            port_name,
            port_type=type_hint,
            default=pdata.get("default"),
            has_explicit_default=pdata.get("has_explicit_default", False),
            # value intentionally omitted
        )

    p = collection.ports[port_name]

    # Set all fields directly — bypasses Port.__init__ None-fallback
    if "value" in pdata:
        p._value = pdata["value"]  # None preserved
    if "default" in pdata:
        p.default = pdata["default"]
    p.ready = pdata.get("ready", False)
    p._has_explicit_default = pdata.get("has_explicit_default", False)
    if type_hint is not None:
        p.type = type_hint

    if "portlist" in pdata:
        p.type = PortList
        p._value = PortList.from_dict(pdata["portlist"])
        p.default = p._value.copy()
        p.ready = True
        p._has_explicit_default = True
    if pdata.get("portlist_parent"):
        p._portlist_parent = pdata["portlist_parent"]


def _resolve_upstream_node(
    node: "Node",
    port_name: str,
    graph: "Graph",
) -> "Node | None":
    """
    Find the upstream node that feeds ``node.port_name`` via an edge.

    Parameters
    ----------
    node:
        The node whose input port we want to trace upstream.
    port_name:
        The name of the input port on *node*.
    graph:
        The graph that contains the edges to search.

    Returns
    -------
    Node or None
        The upstream source node, or ``None`` if the port has no incoming
        edge or the source node is not found in the graph.
    """
    for edge in graph.edges:
        if edge.target == node.label and edge.targetHandle == port_name:
            return graph.nodes.get(edge.source)
    return None


def _get_node_hash(node: "Node", graph: "Graph") -> str:
    """
    Return a stable hash string for *node*.

    Resolution order
    ----------------
    1. ``node.get_canonical_hash(graph)`` — used when the node is a
       :class:`GroupNode` (or any node that implements the method).
    2. ``aiflow.database.get_hash(node)`` — used for plain
       :class:`FunctionNode` instances when aiflow.database is available.
    3. A fallback SHA-256 over the node's ``_module_path`` and the
       current values of all scalar input ports — always available and
       deterministic for nodes without mutable state.

    Parameters
    ----------
    node:
        The node to hash.
    graph:
        The containing graph (passed to ``get_canonical_hash`` when used).

    Returns
    -------
    str
        A hex-digest hash string.
    """
    import hashlib
    import json

    # Priority 1: node implements its own canonical hash
    if isinstance(node, GroupNode):
        try:
            return node.get_canonical_hash(graph)
        except Exception:
            pass

    # Priority 2: aiflow.database
    try:
        from aiflow import database

        return database.get_hash(node)
    except Exception:
        pass

    # Priority 3: deterministic fallback
    module_path = getattr(
        node,
        "_module_path",
        f"{node.__class__.__module__}.{node.__class__.__name__}",
    )
    scalar_inputs = {
        pname: port._value
        for pname, port in node.inputs.ports.items()
        if pname not in RESERVED_PORTS
        and isinstance(port._value, (str, int, float, bool, type(None)))
    }
    fingerprint = {
        "module_path": module_path,
        "label": node.label,
        "inputs": scalar_inputs,
    }
    canonical = json.dumps(fingerprint, sort_keys=True, default=str)
    return hashlib.sha256(canonical.encode()).hexdigest()


class GroupNode(Node):
    """Node wrapping an executable subgraph with boundary port propagation.

    Parameters
    ----------
    label:
        Node identifier.
    subgraph:
        The internal :class:`~graph.Graph` to execute.
    parent:
        Optional parent label (string) or GroupNode.
    """

    def __init__(
        self,
        label: str = "",
        subgraph: "Graph | None" = None,
        parent=None,
        # Legacy WorkflowGroup.__init__ kwargs accepted for database
        # reconstruction compatibility — aiflow.database calls
        # recreate_obj(GroupNode, **init_args) where init_args was recorded
        # from WorkflowGroup.__init__(name, graph, node_map).
        name: str | None = None,
        graph: "Graph | None" = None,
        node_map: dict | None = None,
    ):
        # Reconcile old WorkflowGroup parameter names with new ones.
        # Priority: explicit label > name kwarg > empty string.
        if not label and name:
            label = name
        # Reconcile subgraph: explicit subgraph > graph kwarg > empty Graph.
        if subgraph is None:
            if graph is not None:
                subgraph = graph
            else:
                from .graph import Graph as _Graph

                subgraph = _Graph()

        super().__init__(label, parent)
        self.subgraph = subgraph

        # Boundary metadata
        self._input_boundaries: dict[str, "BoundaryPort"] = {}
        self._output_boundaries: dict[str, "BoundaryPort"] = {}
        self._exposed_input_map: dict[str, tuple] = {}
        self._exposed_output_map: dict[str, tuple] = {}
        # Extra child ports sharing the same alias as the primary boundary port.
        # Populated by WorkflowGroupFactory when the same parameter is wired into
        # more than one child node; _forward_inputs pushes values into all of them.
        self._extra_exposed_input_map: dict[str, list] = {}

        # Named alias registries — lazy import to avoid circular dependency
        from .groups import GroupPortRegistry

        self.input_aliases = GroupPortRegistry("inputs", self)
        self.output_aliases = GroupPortRegistry("outputs", self)

        # Factory metadata
        self._factory_name: str | None = None
        self._factory_module: str | None = None
        self._factory_nested: bool = False
        self._factory_source: str | None = None
        self._factory_version: str | None = None
        self._factory_inputs: dict = {}

        # exec()'d classes have __module__=None; treat them as __main__ so that
        # the stored module path is consistent with notebook-defined classes
        # and produces the same hash regardless of how the workflow was loaded.
        _cls_module = self.__class__.__module__ or "__main__"
        self._module_path = f"{_cls_module}.{self.__class__.__name__}"

        for node in subgraph.nodes.values():
            node.parent = label

    # ------------------------------------------------------------------ #
    #  Properties                                                          #
    # ------------------------------------------------------------------ #

    @property
    def node_labels(self) -> list[str]:
        """Labels of all child nodes in the subgraph."""
        return list(self.subgraph.nodes.keys())

    @property
    def interface(self) -> dict:
        """Summary of all boundary input and output port aliases."""
        inputs: dict[str, tuple] = {}
        for gport, bp in self._input_boundaries.items():
            inputs[gport] = (bp.internal_node_label, bp.internal_port_name)
        for gport, (nl, pl) in self._exposed_input_map.items():
            if gport not in inputs:
                inputs[gport] = (nl, pl)
        # Include named aliases set by the user via input_aliases
        for alias, port in self.input_aliases:
            nl, pl = port.node.label, port.label
            if nl == self.label:
                # Stored as a boundary port — resolve back to internal node/port
                internal = self._exposed_input_map.get(pl) or (
                    (bp.internal_node_label, bp.internal_port_name)
                    if (bp := self._input_boundaries.get(pl))
                    else None
                )
                if internal:
                    nl, pl = internal
            inputs[alias] = (nl, pl)

        outputs: dict[str, tuple] = {}
        for gport, bp in self._output_boundaries.items():
            outputs[gport] = (bp.internal_node_label, bp.internal_port_name)
        for gport, (nl, pl) in self._exposed_output_map.items():
            if gport not in outputs:
                outputs[gport] = (nl, pl)
        # Include named aliases set by the user via output_aliases
        for alias, port in self.output_aliases:
            nl, pl = port.node.label, port.label
            if nl == self.label:
                internal = self._exposed_output_map.get(pl) or (
                    (bp.internal_node_label, bp.internal_port_name)
                    if (bp := self._output_boundaries.get(pl))
                    else None
                )
                if internal:
                    nl, pl = internal
            outputs[alias] = (nl, pl)

        return {"inputs": inputs, "outputs": outputs}

    @property
    def internal_edges(self) -> list:
        """Edges within the subgraph."""
        return list(self.subgraph.edges)

    @property
    def incoming_edges(self) -> list:
        """Edges in the parent graph that target this group."""
        graph = getattr(self, "_graph", None)
        if graph is None:
            return []
        return [e for e in graph.edges if getattr(e, "target", None) == self.label]

    @property
    def outgoing_edges(self) -> list:
        """Edges in the parent graph that originate from this group."""
        graph = getattr(self, "_graph", None)
        if graph is None:
            return []
        return [e for e in graph.edges if getattr(e, "source", None) == self.label]

    @property
    def boundary_edges(self) -> dict:
        return {"incoming": self.incoming_edges, "outgoing": self.outgoing_edges}

    # ── Port access helpers ──────────────────────────────────────────── #

    def get_input_port(self, name: str):
        return self.inputs.ports.get(name)

    def get_output_port(self, name: str):
        return self.outputs.ports.get(name)

    def as_subgraph(self):
        return self.subgraph

    # ── Python data model ────────────────────────────────────────────── #

    def __contains__(self, item) -> bool:
        label = item if isinstance(item, str) else getattr(item, "label", None)
        return label in self.subgraph.nodes

    def __iter__(self):
        yield from self.subgraph.nodes.values()

    def __len__(self) -> int:
        return len(self.subgraph.nodes)

    # ------------------------------------------------------------------ #
    #  Alias binding helpers                                               #
    # ------------------------------------------------------------------ #

    def _bind_input_alias(self, alias: str, child_port: "Port") -> None:
        """
        Register *alias* as an input boundary port backed by *child_port*.

        Adds to:
        - self.inputs PortCollection     (used by graph execution engine)
        - self._input_boundaries         (BoundaryPort metadata)
        - self._exposed_input_map        (child node/port mapping)
        - self.input_aliases              (named alias API)
        """
        from .graph import BoundaryPort

        if alias in self.inputs.ports:
            # Port already exists — update value directly
            p = self.inputs.ports[alias]
            if is_port_list_port(child_port):
                # Assigning _value here would make both sides share one labels
                # list; _sync_port_list_boundary installs a copy instead.
                self.input_aliases._aliases[alias] = child_port
                self._sync_port_list_boundary(alias, child_port)
                return
            p._value = child_port._value  # direct assignment — None preserved
            p.ready = child_port.ready
            self.input_aliases._aliases[alias] = child_port
            return

        # Create port WITHOUT passing value through Port.__init__
        # (Port.__init__ loses None via "value if value is not None else default")
        self.inputs.add(
            alias,
            port_type=child_port.type,
            default=child_port.default,
            has_explicit_default=child_port._has_explicit_default,
        )
        p = self.inputs.ports[alias]
        p._value = child_port._value  # direct assignment — None preserved
        p.ready = child_port.ready

        bp = BoundaryPort(
            group_port_name=alias,
            internal_node_label=child_port.node.label,
            internal_port_name=child_port.label,
            is_input=True,
        )
        self._input_boundaries[alias] = bp
        self._exposed_input_map[alias] = (child_port.node.label, child_port.label)
        self.input_aliases._aliases[alias] = child_port

        self._sync_port_list_boundary(alias, child_port)

    def _sync_port_list_boundary(
        self, alias: str, inner_parent: Port | None = None
    ) -> None:
        """Mirror an inner PortList's dynamic ports onto the group surface.

        A PortList declaration carries labels rather than a value, so binding it
        alone would give the group a boundary port nothing can connect to.  Each
        inner dynamic port therefore gets its own surface port and
        ``BoundaryPort`` entry, which is what lets edges, ``_forward_inputs``
        and expand/collapse work with no further special-casing.

        Idempotent and used as a resync: ``GroupNode.copy`` re-binds aliases,
        and the GUI's add/remove/rename handlers mutate the inner node and then
        call this to bring the surface back in step.
        """
        if inner_parent is None:
            owner = self._exposed_input_map.get(alias)
            if owner is None:
                return
            inner_node = self.subgraph.nodes.get(owner[0])
            if inner_node is None:
                return
            inner_parent = inner_node.inputs.ports.get(owner[1])
            if inner_parent is None:
                return

        inner_list = get_port_list(inner_parent)
        if inner_list is None:
            return

        surface = self.inputs.ports[alias]
        surface_list = get_port_list(surface)
        if surface_list is None or surface_list is inner_list:
            # Never share the labels list with the inner node: mutating one
            # would silently desync the other side's ports.
            surface_list = inner_list.copy()
            surface._value = surface_list
            surface.ready = True
        surface._has_explicit_default = True

        inner_ports = inner_parent.node.inputs.ports
        inner_label = inner_parent.node.label
        names: list[str] = []
        for lbl in inner_list.labels:
            inner_child = inner_ports.get(lbl)
            if inner_child is None:
                continue
            name = lbl
            bound = (inner_label, lbl)
            if name in self.inputs.ports and self._exposed_input_map.get(name) != bound:
                # Collision with an unrelated surface port — same escape hatch
                # as Graph._make_group_port_name.
                name = f"{alias}__{lbl}"
            if self._exposed_input_map.get(name) != bound:
                # Only bind what isn't bound yet.  Re-binding copies the inner
                # value back onto the surface, which would undo values and
                # connections set from outside every time this resyncs.
                self._bind_input_alias(name, inner_child)
            self.inputs.ports[name]._portlist_parent = alias
            names.append(name)

        for stale in [n for n in surface_list.labels if n not in names]:
            self._drop_boundary_port(stale)

        surface_list.labels = names
        self.inputs._reorder_port_list(alias)

        # Replaying the factory is one of the ways a group is rebuilt, so the
        # recorded call arguments have to track the labels rather than stay at
        # whatever they were when the group was first constructed.
        factory_inputs = getattr(self, "_factory_inputs", None)
        if factory_inputs is not None and alias in factory_inputs:
            factory_inputs[alias] = list(names)

    def _drop_boundary_port(self, name: str) -> None:
        """Forget a surface input port and every record that references it."""
        self.inputs.ports.pop(name, None)
        self._input_boundaries.pop(name, None)
        self._exposed_input_map.pop(name, None)
        self.input_aliases._aliases.pop(name, None)

    def _bind_output_alias(self, alias: str, child_port: "Port") -> None:
        """
        Register *alias* as an output boundary port backed by *child_port*.

        Adds to:
        - self.outputs PortCollection    (used by graph execution engine)
        - self._output_boundaries        (BoundaryPort metadata)
        - self._exposed_output_map       (child node/port mapping)
        - self.output_aliases             (named alias API)
        """
        from .graph import BoundaryPort

        if alias in self.outputs.ports:
            self.output_aliases._aliases[alias] = child_port
            return

        self.outputs.add(
            alias,
            port_type=child_port.type,
            default=child_port.default,
            value=child_port._value,
            has_explicit_default=child_port._has_explicit_default,
        )
        self.outputs.ports[alias].ready = child_port.ready

        bp = BoundaryPort(
            group_port_name=alias,
            internal_node_label=child_port.node.label,
            internal_port_name=child_port.label,
            is_input=False,
        )
        self._output_boundaries[alias] = bp
        self._exposed_output_map[alias] = (child_port.node.label, child_port.label)
        self.output_aliases._aliases[alias] = child_port

    def _resolve_to_boundary_port(self, kind: str, port: "Port") -> "Port":
        """
        Find the group surface port corresponding to a child port.

        Parameters
        ----------
        kind:
            ``"inputs"`` or ``"outputs"``.
        port:
            The child node's port to look up.

        Returns
        -------
        Port
            The matching group surface port, or *port* unchanged if not found.
        """
        boundaries = (
            self._output_boundaries if kind == "outputs" else self._input_boundaries
        )
        exposed = (
            self._exposed_output_map if kind == "outputs" else self._exposed_input_map
        )
        ports = self.outputs if kind == "outputs" else self.inputs

        for gport, bp in boundaries.items():
            if (
                bp.internal_node_label == port.node.label
                and bp.internal_port_name == port.label
            ):
                return ports.ports[gport]
        for gport, (nl, pl) in exposed.items():
            if nl == port.node.label and pl == port.label:
                return ports.ports[gport]
        return port

    # ------------------------------------------------------------------ #
    #  Execution                                                           #
    # ------------------------------------------------------------------ #

    def execute(self) -> None:
        """Forward inputs → run subgraph → collect outputs."""
        self._reset_injected_flags()
        self._forward_inputs()
        self._unmark_boundary_connected()

        # Check for a reserved executor port.
        external_executor = None
        _executor_port = self.inputs.ports.get("executor")
        if _executor_port is not None and _executor_port._value is not None:
            external_executor = _executor_port._value

        if external_executor is not None:
            # Inject executor resource kwargs (e.g. threads_per_core) into any
            # inner FunctionNode whose function signature declares them.
            inject_executor_resource_kwargs(self, external_executor)

            # Capture: static schema (structure + edges + primitive defaults)
            # and dynamic runtime state (boundary-injected non-primitive values).
            _graph_state = self.subgraph.__getstate__()
            _dynamic_inputs = {
                _label: {
                    _name: _port._value
                    for _name, _port in _node.inputs.ports.items()
                    if getattr(_port, "_injected", False)
                }
                for _label, _node in self.subgraph.nodes.items()
                if any(
                    getattr(_p, "_injected", False)
                    for _p in _node.inputs.ports.values()
                )
            }

            # Define the runner as a local function so cloudpickle serialises
            # it by value (bytecode), not by reference.  A module-level
            # function would be pickled as "aiflow.core.node._execute_subgraph_remotely"
            # and fail on a remote worker that runs the installed package
            # (which may not have this function yet).
            _required_labels = frozenset(self._output_source_labels())

            def _subgraph_runner(g_state, d_inputs):
                from aiflow.core.graph import Graph as _Graph
                from aiflow.core.ports import NotData as _NotData

                _graph = _Graph()
                _graph.__setstate__(g_state)
                _graph._required_labels = _required_labels
                for _nl, _pvs in d_inputs.items():
                    _n = _graph.nodes.get(_nl)
                    if _n is None:
                        continue
                    for _pn, _pv in _pvs.items():
                        _p = _n.inputs.ports.get(_pn)
                        if _p is not None:
                            _p._value = _pv
                            _p.ready = True
                            _p._injected = True
                _graph.run()
                return {
                    _nl: {
                        _pn: _p._value
                        for _pn, _p in _n.outputs.ports.items()
                        if _p._value is not _NotData
                    }
                    for _nl, _n in _graph.nodes.items()
                }

            # Submit the entire subgraph as one remote job.  Arguments go as
            # keywords so the submission can be routed through run_on_executor,
            # which is what makes Stop able to scancel this, what carries the
            # recovery cache key, and what implements the non-modal option —
            # see aiflow.core.remote_cache.
            from .remote_cache import run_on_executor

            _result_snapshot = run_on_executor(
                self,
                external_executor,
                _subgraph_runner,
                {"g_state": _graph_state, "d_inputs": _dynamic_inputs},
                label=self.label,
            )

            # Apply remote output values back to the local subgraph so that
            # _collect_subgraph_outputs() can pull them onto GroupNode ports.
            self._apply_subgraph_snapshot(_result_snapshot)
        else:
            # Propagate _db from the outer graph so inner nodes with store=True
            # can persist their results.  Done here (at execution time) so that
            # _db set after graph construction (e.g. by flow_widget) is picked up.
            outer_db = getattr(self._graph, "_db", None)
            if outer_db is not None:
                self.subgraph._db = outer_db
            # The run-status callback that lets child nodes report individually
            # on the canvas is lent to self.subgraph by the driving graph — see
            # Graph._status_reporting_subgraph_of.  Nothing to do here.
            self.subgraph._required_labels = frozenset(self._output_source_labels())
            self.subgraph.run()

        self._collect_subgraph_outputs()

    def _reset_injected_flags(self) -> None:
        """Clear _injected flags left over from the previous execution cycle."""
        for node in self.subgraph.nodes.values():
            for port in node.inputs.ports.values():
                port._injected = False

    def _unmark_boundary_connected(self) -> None:
        """
        Set ``_injected=True`` on all boundary-target child ports.

        After ``_forward_inputs()`` has injected group-surface values into
        child ports, those ports must not be re-wired by
        ``Graph._execute_nodes()`` from their original edge sources.
        """
        for bp in self._input_boundaries.values():
            child_node = self.subgraph.nodes.get(bp.internal_node_label)
            if child_node is None:
                continue
            child_port = child_node.inputs.ports.get(bp.internal_port_name)
            if child_port is not None:
                child_port._connected = False
                child_port._injected = True

        for child_label, child_port_name in self._exposed_input_map.values():
            child_node = self.subgraph.nodes.get(child_label)
            if child_node is None:
                continue
            child_port = child_node.inputs.ports.get(child_port_name)
            if child_port is not None:
                child_port._connected = False
                child_port._injected = True

        for extras in self._extra_exposed_input_map.values():
            for child_label, child_port_name in extras:
                child_node = self.subgraph.nodes.get(child_label)
                if child_node is None:
                    continue
                child_port = child_node.inputs.ports.get(child_port_name)
                if child_port is not None:
                    child_port._connected = False
                    child_port._injected = True

    # ------------------------------------------------------------------ #
    #  Private helpers                                                     #
    # ------------------------------------------------------------------ #

    def _forward_inputs(self) -> None:
        """Push GroupNode input values into the subgraph."""
        exposed = self._exposed_input_map

        for gport_name, bp in self._input_boundaries.items():
            if gport_name in exposed:
                continue
            self._push_value(
                self.inputs.ports.get(gport_name),
                self.subgraph.nodes.get(bp.internal_node_label),
                "inputs",
                bp.internal_port_name,
            )

        for gport_name, (child_label, child_port_name) in exposed.items():
            self._push_value(
                self.inputs.ports.get(gport_name),
                self.subgraph.nodes.get(child_label),
                "inputs",
                child_port_name,
            )

        for gport_name, extras in self._extra_exposed_input_map.items():
            gport = self.inputs.ports.get(gport_name)
            for child_label, child_port_name in extras:
                self._push_value(
                    gport,
                    self.subgraph.nodes.get(child_label),
                    "inputs",
                    child_port_name,
                )

    def _output_source_labels(self) -> set[str]:
        """Subgraph labels whose output ports the group publishes as its own.

        A child that feeds nothing but a group output port looks like a dead
        end to the subgraph's cache trimming: once the nodes downstream of it
        can be restored from storage it is pruned, never runs, and the group
        then publishes that port's default — ``None`` — instead of its value.
        :meth:`Graph._trim_to_needed` keeps whatever is named here.
        """
        labels = {bp.internal_node_label for bp in self._output_boundaries.values()}
        labels |= {label for label, _ in self._exposed_output_map.values()}
        return {label for label in labels if label in self.subgraph.nodes}

    def _apply_subgraph_snapshot(self, snapshot: dict) -> None:
        """Spread ``{inner label: {port: value}}`` back over the subgraph.

        What a remotely run subgraph hands back, and therefore also what its
        compute job leaves in the cache — so recovering a group node reads the
        same shape the run path does and has to unpack it the same way.
        """
        for node_label, port_values in snapshot.items():
            node = self.subgraph.nodes.get(node_label)
            if node is None:
                continue
            for port_name, value in port_values.items():
                port = node.outputs.ports.get(port_name)
                if port is not None:
                    port.set_value(value)

    def _collect_subgraph_outputs(self) -> None:
        """Pull subgraph output values back onto GroupNode ports."""
        exposed_out = self._exposed_output_map

        for gport_name, bp in self._output_boundaries.items():
            if gport_name in exposed_out:
                continue
            self._pull_value(
                self.outputs.ports.get(gport_name),
                self.subgraph.nodes.get(bp.internal_node_label),
                "outputs",
                bp.internal_port_name,
            )

        for gport_name, (child_label, child_port_name) in exposed_out.items():
            self._pull_value(
                self.outputs.ports.get(gport_name),
                self.subgraph.nodes.get(child_label),
                "outputs",
                child_port_name,
            )

    @staticmethod
    def _push_value(
        group_port: Port | None,
        child_node: Node | None,
        collection: str,
        port_name: str,
    ) -> None:
        if group_port is None or child_node is None:
            return
        if is_port_list_port(group_port):
            # A declaration carries labels, not a value.  Copying it across
            # would make both sides share one labels list and desync the moment
            # either grows a port; the children forward their own values.
            return
        child_port = getattr(child_node, collection).ports.get(port_name)
        if child_port is None:
            return
        if group_port.ready or group_port._has_explicit_default:
            # Resolve Port-object chain references stored by add_edge() so the
            # child receives the concrete value, not a Port proxy.  Without
            # resolution the value serialised into _dynamic_inputs would be a
            # Port object rather than the actual data, causing failures on
            # remote workers (e.g. SLURM via IterToDataFrame).
            val = group_port._value
            depth = 0
            while isinstance(val, Port) and depth < 100:
                val = val._value
                depth += 1
            child_port._value = val
            child_port.ready = group_port.ready
            child_port._connected = False
            child_port._injected = True

    @staticmethod
    def _pull_value(
        group_port: Port | None,
        child_node: Node | None,
        collection: str,
        port_name: str,
    ) -> None:
        if group_port is None or child_node is None:
            return
        child_port = getattr(child_node, collection).ports.get(port_name)
        if child_port:
            group_port._value = child_port._value
            group_port.ready = child_port.ready

    # ------------------------------------------------------------------ #
    #  Hash helpers                                                        #
    # ------------------------------------------------------------------ #

    def _get_pyiron_database(self):
        try:
            from aiflow import database

            return database
        except ImportError:
            return None

    def _node_wants_storage(self) -> bool:
        return _node_wants_storage(self)

    def _compute_subgraph_hash(self) -> str:
        import hashlib
        import json

        exposed_child_ports = set(self._exposed_input_map.values()) | {
            pair for extras in self._extra_exposed_input_map.values() for pair in extras
        }

        def _node_identity(n):
            base = getattr(
                n,
                "_module_path",
                f"{n.__class__.__module__}.{n.__class__.__name__}",
            )
            if isinstance(n, GroupNode):
                return f"{base}::{n._compute_subgraph_hash()}"
            return base

        structural = {
            "nodes": {
                label: _node_identity(n) for label, n in self.subgraph.nodes.items()
            },
            "edges": sorted(
                [
                    (e.source, e.sourceHandle, e.target, e.targetHandle)
                    for e in self.subgraph.edges
                ]
            ),
            "child_defaults": {
                label: {
                    pname: port._value
                    for pname, port in n.inputs.ports.items()
                    if not port._connected
                    and (label, pname) not in exposed_child_ports
                    and isinstance(port._value, (str, int, float, bool, type(None)))
                }
                for label, n in self.subgraph.nodes.items()
            },
        }
        canonical = json.dumps(structural, sort_keys=True, default=str)
        return hashlib.sha256(canonical.encode()).hexdigest()

    def get_canonical_hash(self, graph: "Graph") -> str:
        import hashlib
        import json

        subgraph_hash = self._compute_subgraph_hash()

        inputs = {}
        for pname, port in self.inputs.ports.items():
            if pname in RESERVED_PORTS:
                continue
            if port._connected:
                upstream = _resolve_upstream_node(self, pname, graph)
                if upstream is not None:
                    inputs[pname] = {
                        "type": "upstream_hash",
                        "hash": _get_node_hash(upstream, graph),
                    }
            elif isinstance(port._value, (str, int, float, bool, type(None))):
                inputs[pname] = {
                    "type": "value",
                    "value": port._value,
                }

        # Use factory_name when available (distinguishes two different
        # @group_node factories that happen to contain the same node types).
        # Fall back to module_path + label so plain GroupNode objects created
        # by Graph.group_nodes() are also uniquely identified.
        qualname = (
            self._factory_name
            if self._factory_name is not None
            else f"{self._module_path}::{self.label}"
        )

        hash_dict = {
            "qualname": qualname,
            "module": self._factory_module or self._module_path,
            "version": subgraph_hash,
            "inputs": inputs,
        }
        canonical = json.dumps(hash_dict, sort_keys=True, default=str)
        return hashlib.sha256(canonical.encode()).hexdigest()

    # ------------------------------------------------------------------ #
    #  Copy                                                                #
    # ------------------------------------------------------------------ #

    def copy(self, name: str | None = None) -> "GroupNode":
        """
        Create an independent copy of this group for use in another workflow.

        Copies all child nodes and edges, rebinds named aliases
        (``input_aliases`` / ``output_aliases``) and auto-exposed boundary
        ports to the fresh internal nodes.  Factory metadata is NOT preserved
        on the copy — the result is a plain ``GroupNode``.

        Parameters
        ----------
        name : str, optional
            Label for the new GroupNode.  Defaults to this node's label.
        """
        import copy as _copy

        from .graph import Graph as _Graph

        wg_name = name or self.label
        new_graph = _Graph(label=wg_name)
        node_map: dict[str, "Node"] = {}

        for lbl, original in self.subgraph.nodes.items():
            new_node = _copy.deepcopy(original)
            # A node class whose ports are built in __init__ but which defines
            # no __reduce__ comes back from deepcopy empty (Node.__setstate__
            # can only restore port *values*, not port *structure*).  Fail here
            # with an actionable message rather than handing back a corrupt
            # group that only breaks later, at execute() time.
            lost_in = set(original.inputs.ports) - set(new_node.inputs.ports)
            lost_out = set(original.outputs.ports) - set(new_node.outputs.ports)
            if lost_in or lost_out:
                raise RuntimeError(
                    f"Copying group '{self.label}': node '{lbl}' "
                    f"({type(original).__name__}) lost ports during deepcopy "
                    f"(inputs={sorted(lost_in)}, outputs={sorted(lost_out)}). "
                    f"Its class needs a __reduce__ that rebuilds its ports."
                )
            new_node.label = lbl
            new_node._workflow = None
            new_node.inputs.node = new_node
            new_node.outputs.node = new_node
            for port in new_node.inputs.ports.values():
                port.node = new_node
            for port in new_node.outputs.ports.values():
                port.node = new_node
            new_graph.add_node(new_node)
            node_map[lbl] = new_node

        for edge in self.subgraph.edges:
            new_graph.add_edge(_copy.deepcopy(edge))

        wg = GroupNode(label=wg_name, subgraph=new_graph)

        # Re-bind named input aliases (handle both boundary and child ports)
        for alias, original_port in self.input_aliases:
            node_lbl = original_port.node.label
            port_lbl = original_port.label
            if original_port.node is self:
                # Boundary port — resolve back to internal node/port
                internal = self._exposed_input_map.get(port_lbl)
                if internal is None:
                    bp = self._input_boundaries.get(port_lbl)
                    if bp is not None:
                        internal = (bp.internal_node_label, bp.internal_port_name)
                if internal is not None:
                    node_lbl, port_lbl = internal
            if node_lbl in node_map and port_lbl in node_map[node_lbl].inputs.ports:
                wg._bind_input_alias(alias, node_map[node_lbl].inputs.ports[port_lbl])
            else:
                import logging

                logging.warning(
                    "copy: could not rebind input alias '%s' → %s/%s",
                    alias,
                    node_lbl,
                    port_lbl,
                )

        # Re-bind named output aliases (same dual-lookup pattern)
        for alias, original_port in self.output_aliases:
            node_lbl = original_port.node.label
            port_lbl = original_port.label
            if original_port.node is self:
                internal = self._exposed_output_map.get(port_lbl)
                if internal is None:
                    bp = self._output_boundaries.get(port_lbl)
                    if bp is not None:
                        internal = (bp.internal_node_label, bp.internal_port_name)
                if internal is not None:
                    node_lbl, port_lbl = internal
            if node_lbl in node_map and port_lbl in node_map[node_lbl].outputs.ports:
                wg._bind_output_alias(alias, node_map[node_lbl].outputs.ports[port_lbl])
            else:
                import logging

                logging.warning(
                    "copy: could not rebind output alias '%s' → %s/%s",
                    alias,
                    node_lbl,
                    port_lbl,
                )

        # Copy auto-exposed boundary input ports
        for gport, bp in self._input_boundaries.items():
            if bp.internal_node_label in node_map:
                port = node_map[bp.internal_node_label].inputs.ports.get(
                    bp.internal_port_name
                )
                if port and gport not in wg.inputs.ports:
                    wg._bind_input_alias(gport, port)

        for gport, (nl, pl) in self._exposed_input_map.items():
            if nl in node_map:
                port = node_map[nl].inputs.ports.get(pl)
                if port and gport not in wg.inputs.ports:
                    wg._bind_input_alias(gport, port)

        for gport, extras in self._extra_exposed_input_map.items():
            wg._extra_exposed_input_map[gport] = [
                (nl, pl) for nl, pl in extras if nl in node_map
            ]

        # Copy auto-exposed boundary output ports
        for gport, bp in self._output_boundaries.items():
            if bp.internal_node_label in node_map:
                port = node_map[bp.internal_node_label].outputs.ports.get(
                    bp.internal_port_name
                )
                if port and gport not in wg.outputs.ports:
                    wg._bind_output_alias(gport, port)

        for gport, (nl, pl) in self._exposed_output_map.items():
            if nl in node_map:
                port = node_map[nl].outputs.ports.get(pl)
                if port and gport not in wg.outputs.ports:
                    wg._bind_output_alias(gport, port)

        # Transfer the current surface port values from the original to the copy.
        # _bind_input_alias above populates boundary ports from the child ports,
        # which hold NotData for externally-wired inputs (cleared by
        # _clear_sentinels in the @group_node factory). Override with the live
        # surface values so the copy can execute standalone — e.g. on a SLURM
        # worker dispatched by IterToDataFrame.
        for gport_name, orig_port in self.inputs.ports.items():
            copy_port = wg.inputs.ports.get(gport_name)
            if copy_port is not None and orig_port._value is not NotData:
                copy_port._value = orig_port._value
                copy_port.ready = orig_port.ready

        import logging

        logging.info(
            "GroupNode '%s' copied → '%s' (%d nodes, %d inputs, %d outputs)",
            self.label,
            wg_name,
            len(node_map),
            len(wg.inputs),
            len(wg.outputs),
        )
        return wg

    # ------------------------------------------------------------------ #
    #  Pickle support                                                      #
    # ------------------------------------------------------------------ #

    def __getstate__(self) -> dict:
        return {
            "type": self._module_path,
            "label": self.label,
            "parent": (
                self.parent
                if isinstance(self.parent, str)
                else getattr(self.parent, "label", None)
                if self.parent
                else None
            ),
            "expanded": getattr(self, "expanded", False),
            # Group surface ports
            "input_ports": {
                name: _serialise_port(port) for name, port in self.inputs.ports.items()
            },
            "output_ports": {
                name: _serialise_port(port) for name, port in self.outputs.ports.items()
            },
            # Boundary metadata
            "input_boundaries": {
                gport: bp.to_dict() for gport, bp in self._input_boundaries.items()
            },
            "output_boundaries": {
                gport: bp.to_dict() for gport, bp in self._output_boundaries.items()
            },
            "exposed_input_map": {
                k: list(v) for k, v in self._exposed_input_map.items()
            },
            "exposed_output_map": {
                k: list(v) for k, v in self._exposed_output_map.items()
            },
            "extra_exposed_input_map": {
                k: [list(pair) for pair in vs]
                for k, vs in self._extra_exposed_input_map.items()
            },
            # Registry aliases
            "input_aliases": {
                alias: (port.node.label, port.label)
                for alias, port in self.input_aliases._aliases.items()
                if port.node is not None
            },
            "output_aliases": {
                alias: (port.node.label, port.label)
                for alias, port in self.output_aliases._aliases.items()
                if port.node is not None
            },
            # Factory metadata
            "factory_name": self._factory_name,
            "factory_module": self._factory_module,
            "factory_nested": self._factory_nested,
            "factory_source": self._factory_source,
            "factory_version": self._factory_version,
            "factory_inputs": self._factory_inputs,
            # Nested subgraph
            "subgraph": self.subgraph.__getstate__(),
        }

    def __setstate__(self, state: dict) -> None:
        from .graph import BoundaryPort
        from .graph import Graph as _Graph

        has_new_format = "subgraph" in state

        if has_new_format:
            subgraph = _Graph()
            subgraph.__setstate__(state["subgraph"])
        else:
            # Old format: subgraph shell — Graph.__setstate__ Pass 2 populates it
            subgraph = _Graph()

        # __init__ sets up registries, factory attrs, _module_path, boundary
        # dicts, and calls node.parent = label for all subgraph children.
        GroupNode.__init__(self, label=state["label"], subgraph=subgraph)

        # __init__ computes _module_path from self.__class__, which is the base
        # GroupNode class (e.g. "aiflow.core.node.GroupNode") when restored via
        # object.__new__(GroupNode).  Overwrite with the original path recorded
        # at construction time (e.g. "__main__.LammpsMiniimze") so that
        # node_to_jsongroup produces the correct qualname/module and the hash
        # matches the one computed from the live node.
        if "type" in state:
            self._module_path = state["type"]

        self.parent = state.get("parent")
        self.expanded = state.get("expanded", False)

        # Boundary metadata
        self._input_boundaries = {
            gport: BoundaryPort.from_dict(d)
            for gport, d in state.get("input_boundaries", {}).items()
        }
        self._output_boundaries = {
            gport: BoundaryPort.from_dict(d)
            for gport, d in state.get("output_boundaries", {}).items()
        }
        self._exposed_input_map = {
            k: tuple(v) for k, v in state.get("exposed_input_map", {}).items()
        }
        self._exposed_output_map = {
            k: tuple(v) for k, v in state.get("exposed_output_map", {}).items()
        }
        self._extra_exposed_input_map = {
            k: [tuple(pair) for pair in vs]
            for k, vs in state.get("extra_exposed_input_map", {}).items()
        }

        # Group surface ports — handle both key naming conventions
        # "input_ports"       → new format (GroupNode.__getstate__)
        # "group_input_ports" → legacy format (old Graph.__getstate__)
        input_ports_key = (
            "input_ports" if "input_ports" in state else "group_input_ports"
        )
        output_ports_key = (
            "output_ports" if "output_ports" in state else "group_output_ports"
        )
        for port_name, pdata in state.get(input_ports_key, {}).items():
            _restore_port_from_dict(self.inputs, port_name, pdata)
        for port_name, pdata in state.get(output_ports_key, {}).items():
            _restore_port_from_dict(self.outputs, port_name, pdata)

        # Registry aliases — only restorable from new format
        if has_new_format:
            for alias, (node_lbl, port_lbl) in state.get("input_aliases", {}).items():
                child_node = subgraph.nodes.get(node_lbl)
                if child_node is not None:
                    child_port = child_node.inputs.ports.get(port_lbl)
                    if child_port is not None:
                        self.input_aliases._aliases[alias] = child_port

            for alias, (node_lbl, port_lbl) in state.get("output_aliases", {}).items():
                child_node = subgraph.nodes.get(node_lbl)
                if child_node is not None:
                    child_port = child_node.outputs.ports.get(port_lbl)
                    if child_port is not None:
                        self.output_aliases._aliases[alias] = child_port

        # Factory metadata
        self._factory_name = state.get("factory_name")
        self._factory_module = state.get("factory_module")
        self._factory_nested = state.get("factory_nested", False)
        self._factory_source = state.get("factory_source")
        self._factory_version = state.get("factory_version")
        self._factory_inputs = state.get("factory_inputs", {})

        _repair_unsubscripted_port_types(self)

        # Live non-scalar input values carried by __reduce__ (pickle only).
        for port_name, value in state.get("_pickle_live_inputs", {}).items():
            port = self.inputs.ports.get(port_name)
            if port is not None:
                port._value = value
                port.ready = True

    def __reduce__(self):
        # Pickling (executors, deepcopy) goes through the save format, whose
        # _serialise_port keeps only str/int/float/bool/None port values.  A
        # group sent to a worker as a sweep template (iterate/IterToDataFrame)
        # would then lose its Atoms/DataFrame/array inputs and fail there.
        # Carry the live non-scalar surface values in the pickle state only;
        # __getstate__ (saved files, DB) is unchanged.
        state = self.__getstate__()
        live = _live_nonscalar_group_inputs(self)
        if live:
            state["_pickle_live_inputs"] = live
        return (_reconstruct_group_node, (), state)

    def __repr__(self) -> str:
        members = ", ".join(self.node_labels)
        return (
            f"GroupNode('{self.label}', [{members}], "
            f"inputs={list(self.inputs.ports)}, "
            f"outputs={list(self.outputs.ports)})"
        )


# ---------------------------------------------------------------------------
# FunctionNode
# ---------------------------------------------------------------------------


class FunctionNode(Node):
    """Node that wraps a plain Python callable.

    Parameters
    ----------
    func:
        The function to wrap.
    output_labels:
        Output port name(s).  Inferred from the ``return`` statement when
        omitted.
    name:
        Node label; defaults to ``func.__name__``.
    parent:
        Optional parent :class:`GroupNode`.
    """

    def __init__(
        self,
        func,
        output_labels: list[str] | str | None = None,
        name: str | None = None,
        parent=None,
    ):
        super().__init__(name or func.__name__, parent)
        self.func = func
        #: Run this node in a killable child process so Stop can reach it.
        #: Configuration rather than data, hence an attribute and not a port:
        #: it has to be settable from the GUI without drawing an edge.  See
        #: :meth:`_executor_for_this_run` for when it actually takes effect.
        self.isolate: bool = False
        self._setup_ports(output_labels)

    def _executor_for_this_run(self, external_executor):
        """The executor this call should run on, or ``None`` to run in-process.

        An explicitly wired ``executor`` port always wins — the user asked for
        that executor, and silently forking instead would be wrong.

        Otherwise :attr:`isolate` forks, but *only* while a run has published a
        cancel event.  Outside a stoppable run — ``wf.run()`` from a script or a
        notebook — there is nobody to press Stop, so isolation would buy nothing
        and cost a fork, the requirement that the result be picklable, and the
        ability to reach the node with a debugger.  The flag is free until it
        can pay off.

        It is also declined when this interpreter cannot fork safely.  A node
        holding a TensorFlow-backed calculator deadlocks in the child on its
        first call and never comes back, which turns a three-second workflow
        into an unbounded hang — much worse than losing Stop for that one node.
        So the fork is skipped, the run continues in this process, and the
        reason is logged where the GUI will show it.
        """
        if external_executor is not None:
            return external_executor
        if not getattr(self, "isolate", False):
            return None

        from .cancellation import ForkExecutor, current_cancel, fork_unsafe_reason

        cancel = current_cancel()
        if cancel is None:
            return None

        reason = fork_unsafe_reason()
        if reason is not None:
            # Once per node per run: a higher-order node pulling this one for
            # every row of a DataFrame would otherwise repeat the warning
            # dozens of times.  Each run gets a fresh cancel event, so the event
            # itself is the "same run" key — held weakly, because remembering
            # that we warned must not keep the run's event alive.
            warned_for = getattr(self, "_isolation_declined_for", None)
            if warned_for is None or warned_for() is not cancel:
                self._isolation_declined_for = weakref.ref(cancel)
                logging.warning(
                    "Node '%s' is set to run isolated, but %s — a forked "
                    "worker would deadlock there. Running it in this process "
                    "instead; Stop cannot interrupt it part-way.",
                    self.label,
                    reason,
                )
            return None

        return ForkExecutor()

    def _setup_ports(self, output_labels: list[str] | str | None) -> None:
        # Reserved port names that conflict with Node/Workflow internals
        RESERVED_PORT_NAMES = {"label"}

        sig = inspect.signature(self.func)
        param_names = set(sig.parameters)
        for name, param in sig.parameters.items():
            # Check for reserved port names
            if name in RESERVED_PORT_NAMES:
                raise ValueError(
                    f"Cannot use reserved keyword '{name}' as an input port name. "
                    f"Reserved port names are: {', '.join(sorted(RESERVED_PORT_NAMES))}. "
                    f"Please rename the parameter in your function '{self.func.__name__}'."
                )

            # A PortList parameter becomes a hidden parent port; its labels
            # become the visible input ports.
            declared = declared_port_list(param)
            if declared is not None:
                self._setup_port_list(name, declared, param_names)
                continue

            port_type = (
                param.annotation
                if param.annotation != inspect.Parameter.empty
                else None
            )
            has_default = param.default != inspect.Parameter.empty
            if has_default:
                self.add_input(
                    name,
                    port_type=port_type,
                    default=param.default,
                    has_explicit_default=True,
                )
                self.inputs[name]._value = self.inputs[name].default
                self.inputs[name].ready = True
            else:
                self.add_input(name, port_type=port_type, has_explicit_default=False)
                self.inputs[name]._value = NotData
                self.inputs[name].ready = False

        return_type = sig.return_annotation
        if return_type == inspect.Parameter.empty:
            return_type = None

        labels = output_labels or self._infer_output_labels()
        if labels is None:
            raise ValueError(
                "Could not infer output labels — specify output_labels explicitly."
            )
        if not isinstance(labels, list):
            labels = [labels]
        for label in labels:
            self.add_output(label, port_type=return_type)

    def _setup_port_list(
        self, name: str, declared: PortList, param_names: set[str]
    ) -> None:
        """Create the hidden parent port for a PortList parameter and its children.

        *declared* is the instance from the function signature and is shared by
        every node of this class, so it is kept as the (read-only) ``default``
        — letting ``__reduce__`` detect divergence by comparison — while
        ``_value`` gets a per-node copy that is free to be mutated.
        """
        collisions = sorted(set(declared.labels) & (param_names - {name}))
        if collisions:
            raise ValueError(
                f"PortList '{name}' on '{self.func.__name__}' declares "
                f"label(s) {collisions} that clash with other parameters of the "
                f"same function.  Dynamic port names must be distinct from every "
                f"parameter name."
            )
        self.add_input(
            name,
            port_type=PortList,
            default=declared,
            has_explicit_default=True,
        )
        parent = self.inputs.ports[name]
        parent._value = declared.copy()
        parent.ready = True
        for label in list(parent._value.labels):
            self.inputs._validate_new_port_name(label, name)
            self.inputs._create_port_list_child(name, parent._value, label)
        self.inputs._reorder_port_list(name)

    def _infer_output_labels(self) -> list[str] | None:
        """Infer output port names from the function's return statement via AST."""
        try:
            source = textwrap.dedent(inspect.getsource(self.func))
            tree = ast.parse(source)
            for node in ast.walk(tree):
                if isinstance(node, ast.Return):
                    if isinstance(node.value, ast.Tuple):
                        names = []
                        for elt in node.value.elts:
                            if isinstance(elt, ast.Name):
                                names.append(elt.id)
                            else:
                                # Non-name element: use positional label
                                names.append(f"output_{len(names)}")
                        return names if names else None
                    if isinstance(node.value, ast.Name):
                        return [node.value.id]
                    # Return of a non-name expression: use "output"
                    if node.value is not None:
                        return ["output"]
        except (OSError, TypeError, SyntaxError):
            pass
        return None

    def _resolve_port_arg(self, port: Port) -> Any:
        """Return the value to pass to the wrapped function for *port*."""
        if _is_plain_node_type(port.type) or (
            isinstance(port.type, str) and port.type == "Node"
        ):
            val = (
                port.value.copy()
                if hasattr(port.value, "copy")
                else copy.copy(port.value)
            )
            if (
                hasattr(port.type, "_is_inp_dataclass_node")
                and port.type._is_inp_dataclass_node
                and hasattr(val, "get_value_as_dataclass")
            ):
                val = val.get_value_as_dataclass()
        else:
            val = port.value

        return val if port.ready else port.default

    def _call_inputs(self) -> tuple[dict[str, Any], Any]:
        """The keyword arguments :attr:`func` is called with, and the executor.

        Shared by :meth:`execute` and by sweeps that send this node's function
        to a cluster themselves (``aiflow.core.stdlib.controls``), so that a cell
        computed in a job receives exactly the arguments a local run would.
        The executor is the one wired to a reserved ``executor`` port that the
        function does not declare, or ``None``.
        """
        import inspect

        func_params = set(inspect.signature(self.func).parameters)
        external_executor = None

        port_lists = {
            name: pl
            for name, port in self.inputs.ports.items()
            if (pl := get_port_list(port)) is not None
        }
        child_of = {
            label: parent for parent, pl in port_lists.items() for label in pl.labels
        }
        collected: dict[str, dict[str, Any]] = {name: {} for name in port_lists}

        inputs: dict[str, Any] = {}
        for name, port in self.inputs.ports.items():
            # Reserved ports not declared in the function signature are handled
            # externally (executor dispatching, storage, debug) — skip them.
            if name in RESERVED_PORTS and name not in func_params:
                if name == "executor":
                    _executor = port._value
                    if isinstance(_executor, Port):
                        # An unresolved connection: the upstream executor node
                        # has not produced its object yet.
                        _executor = None
                    if _executor is not None:
                        external_executor = _executor
                    elif port.connected:
                        # Wired to an executor node that yielded nothing.  This
                        # happens to graphs rebuilt from the database, where the
                        # edge is restored but the executor node may not have
                        # run.  Falling through would run the node right here —
                        # silently recomputing locally the very work that was
                        # sent to the queue, which is the failure mode this
                        # whole recovery path exists to prevent.  Say so loudly.
                        raise ValueError(
                            f"Node '{self.label}' is wired to an executor, but "
                            f"that executor port resolved to None — the "
                            f"upstream executor node has not run. Run it first "
                            f"(``graph.nodes[<executor label>].run()``) or drop "
                            f"the connection to run in-process. Refusing to run "
                            f"locally, which would recompute work that may "
                            f"already be queued or finished."
                        )
                continue

            # PortList children are aggregated into their parent's dict rather
            # than splatted as separate kwargs — like the reserved ports above,
            # their names are not parameters of self.func.
            if name in child_of:
                if port._value is NotData:
                    raise ValueError(f"Input '{name}' is not ready and has no default")
                collected[child_of[name]][name] = self._resolve_port_arg(port)
                continue

            if name in port_lists:
                continue  # the hidden parent is assembled after the loop

            if port._value is NotData:
                raise ValueError(f"Input '{name}' is not ready and has no default")

            inputs[name] = self._resolve_port_arg(port)

        # Order comes from PortList.labels, which is authoritative.
        for parent, port_list in port_lists.items():
            values = collected[parent]
            inputs[parent] = {
                label: values[label] for label in port_list.labels if label in values
            }
        return inputs, external_executor

    def execute(self) -> None:
        """Evaluate the wrapped function and distribute results to output ports."""
        import inspect

        func_params = set(inspect.signature(self.func).parameters)
        inputs, external_executor = self._call_inputs()

        effective_executor = self._executor_for_this_run(external_executor)
        if effective_executor is not None:
            executor_kwargs = (getattr(effective_executor, "info", None) or {}).get(
                "executor_kwargs", {}
            )
            for key, val in executor_kwargs.items():
                if key in func_params:
                    inputs[key] = val

            # Give executorlib a cache key it can find again after a crash, put
            # the node on record before blocking, and — if this run is not
            # waiting — hand back a NodeSubmitted instead of a result.  See
            # aiflow.core.remote_cache.
            from .remote_cache import run_on_executor

            result = run_on_executor(
                self,
                effective_executor,
                self.func,
                inputs,
                label=self.label,
            )
        else:
            # No executor here — but this node may have been sent to a queue by
            # a session that died, and that job may still be running.  Running
            # it again in-process would quietly duplicate hours of work and
            # leave two jobs writing the same cache entry.
            from .remote_cache import live_submission

            _live = live_submission(self)
            if _live is not None:
                raise ValueError(
                    f"Node '{self.label}' was submitted to a queue and never "
                    f"collected (cache key {_live['hash'][:16]}, job "
                    f"{_live['queue_id']}, queue status "
                    f"'{_live['queue_status'] or 'unknown'}'"
                    f"{', result already written' if _live['result_ready'] else ''}"
                    f"). Refusing to recompute it locally. Recover it from the "
                    f"database panel, or wire its executor back up and re-run "
                    f"to re-attach. To discard the submission and start over, "
                    f"delete its row."
                )
            result = self.func(**inputs)

        set_node_outputs(self, result)


def set_node_outputs(node: "Node", result) -> None:
    """Spread *result* over *node*'s output ports.

    A single port takes the value whole; several ports require a tuple of
    matching length.  Shared by in-process execution and by recovery, which
    reads the same value back out of a compute job's cache file — the two must
    unpack it identically or a recovered node differs from a run one.

    A group node is the exception: what it leaves in the cache is a snapshot of
    its whole subgraph, keyed by inner node label, and its own ports are filled
    from that rather than from the value directly.
    """
    if isinstance(node, GroupNode) and isinstance(result, dict):
        node._apply_subgraph_snapshot(result)
        node._collect_subgraph_outputs()
        return

    output_ports = list(node.outputs.ports.values())
    if len(output_ports) == 1:
        output_ports[0].set_value(result)
    else:
        if not isinstance(result, tuple) or len(result) != len(output_ports):
            raise ValueError(
                f"Function '{node.label}' returned {type(result)}, "
                f"expected tuple of length {len(output_ports)}"
            )
        for port, value in zip(output_ports, result):
            port.set_value(value)


# ---------------------------------------------------------------------------
# Type helpers
# ---------------------------------------------------------------------------


def _apply_port_list_kwargs(node: "Node", kwargs: dict) -> None:
    """Apply PortList-parent keyword arguments to *node*.

    Accepted values for a parent port:

    * ``list``/``tuple`` of names — set the child labels to exactly that
    * ``dict`` — set the labels to its keys *and* assign the values
    * :class:`PortList` — replace the whole declaration
    * a group-factory sentinel — stored as-is; children materialise later

    Applied before ordinary keyword arguments so that a call may name both the
    declaration and its children (``Combine(items=["a"], a=1)``) in any order.
    """
    from .groups import _is_sentinel

    for name, value in kwargs.items():
        port = node.inputs.ports[name]

        if _is_sentinel(value):
            port._value = value
            port.ready = True
            continue

        if isinstance(value, (Port, Node)):
            labels = get_port_list(port)
            raise ValueError(
                f"Input port '{name}' on '{node.label}' is a PortList "
                f"declaration and cannot be connected.  Connect one of its "
                f"dynamic ports instead "
                f"({labels.labels if labels else []})."
            )

        if isinstance(value, PortList):
            # A wholesale replacement.  Clear the existing children *through*
            # the current declaration first: set_port_list diffs against
            # port_list.labels, so swapping _value before clearing would leave
            # the old children orphaned and un-dropped.  Clearing first also
            # means the new item_type/required apply to every child.
            if get_port_list(port) is not None:
                node.inputs.set_port_list(name, [])
            port._value = value.copy()
            port.ready = True
            node.inputs.set_port_list(name, port._value.labels)
            continue

        if isinstance(value, dict):
            node.inputs.set_port_list(name, list(value))
            for label, child_value in value.items():
                child = node.inputs.ports[label]
                if isinstance(child_value, (Port, Node)):
                    child._value = child_value
                    child.ready = True
                elif child_value is NotData:
                    child._value = NotData
                    child.ready = False
                else:
                    child.value = child_value
            continue

        if isinstance(value, (list, tuple)):
            node.inputs.set_port_list(name, list(value))
            continue

        raise ValueError(
            f"Input port '{name}' on '{node.label}' is a PortList declaration; "
            f"expected a list of port names, a dict of name -> value, or a "
            f"PortList, got {type(value).__name__}."
        )


def _is_plain_node_type(typ) -> bool:
    """True iff *typ* is a Node-reference type (not a dataclass-node wrapper).

    `as_out_dataclass_node` and `as_inp_dataclass_node` produce Node subclasses
    whose `node_type` marks them as dataclass wrappers.  Ports annotated with
    those classes carry plain data values, not node references, and must not
    trigger the "self"-edge / node-copy path.
    """
    if not (isinstance(typ, type) and issubclass(typ, Node)):
        return False
    return getattr(typ, "node_type", None) not in (
        "out_dataclass_node",
        "inp_dataclass_node",
    )


# ---------------------------------------------------------------------------
# Pickle helper (module-level so pickle can find it)
# ---------------------------------------------------------------------------


def _reconstruct_function_node(
    module_name: str,
    func_name: str,
    output_labels: list[str],
    label: str | None,
    args: list,
    kwargs: dict,
) -> "Node":
    """Reconstruct a :func:`as_function_node`-produced node during unpickling."""
    node = get_node_from_path(f"{module_name}.{func_name}")
    if label is not None:
        node.label = label

    # PortList declarations first: they create the dynamic child ports that the
    # remaining kwargs may name.  Without this the loop below would silently
    # drop every dynamic port, since `key in node.inputs` is False for ports
    # that only exist once the declaration has been applied.
    port_list_names = {
        name for name, port in node.inputs.ports.items() if is_port_list_port(port)
    }
    port_list_kwargs = {
        key: kwargs.pop(key) for key in list(kwargs) if key in port_list_names
    }
    if port_list_kwargs:
        _apply_port_list_kwargs(node, port_list_kwargs)

    for key, val in kwargs.items():
        if key in node.inputs:
            port = node.inputs[key]
            if isinstance(val, (Port, Node)):
                port._value = val
                port.ready = True
            else:
                port.value = val
    return node


def _reconstruct_original_dataclass_instance(module_path: str, field_values: dict):
    """Reconstruct an instance of the original dataclass after as_inp_dataclass_node decoration.

    The decorator replaces the module-level name with DataclassInputNode, so
    the original dataclass class is no longer directly importable.  We retrieve
    it via DataclassInputNode._original_dataclass.
    """
    import importlib

    module_name, _, class_name = module_path.rpartition(".")
    module = importlib.import_module(module_name)
    node_cls = getattr(module, class_name)  # the DataclassInputNode class
    original_cls = node_cls._original_dataclass
    return original_cls(**field_values)


def _reconstruct_dataclass_node(
    module_path: str,
    label: str | None,
    kwargs: dict,
) -> "Node":
    """Reconstruct an :func:`as_inp_dataclass_node`-produced node during unpickling."""
    node = get_node_from_path(module_path)
    if node is None:
        raise ImportError(
            f"Cannot reconstruct dataclass node from path: {module_path!r}"
        )
    if label is not None:
        node.label = label
    for key, val in kwargs.items():
        if key in node.inputs:
            port = node.inputs[key]
            if isinstance(val, (Port, Node)):
                port._value = val
                port.ready = True
            else:
                port.value = val
    return node


def _reconstruct_dataclass_output_node(
    module_path: str,
    label: str | None,
    kwargs: dict,
) -> "Node":
    """Reconstruct an :func:`as_out_dataclass_node`-produced node during unpickling."""
    node = get_node_from_path(module_path)
    if node is None:
        raise ImportError(
            f"Cannot reconstruct dataclass output node from path: {module_path!r}"
        )
    if label is not None:
        node.label = label
    for key, val in kwargs.items():
        if key in node.inputs:
            port = node.inputs[key]
            if isinstance(val, (Port, Node)):
                port._value = val
                port.ready = True
            else:
                port.value = val
    return node


# ---------------------------------------------------------------------------
# as_function_node
# ---------------------------------------------------------------------------


def as_function_node(output_label=None, *, isolate: bool = False):
    """Decorator that converts a function into a :class:`FunctionNode` class.

    Can be used with or without arguments::

        @as_function_node
        def add(a: int, b: int):
            return result          # output port name inferred as 'result'

        @as_function_node("out")
        def multiply(a: int, b: int):
            return a * b

    Parameters
    ----------
    output_label:
        Output port label(s) or the decorated function itself (bare decorator).
    isolate:
        Start the node with *Run isolated* switched on, so that pressing Stop
        in the GUI kills it instead of waiting for it to finish.  For nodes that
        spend minutes or hours in one uninterruptible call — an MD loop, a
        ``calphy`` routine.  Only for nodes whose **return value is picklable**:
        it is sent back from a child process, so a node returning a widget, an
        open file or a loaded calculator must leave this off.  Users can flip it
        per node from the node's toolbar menu.
    """

    def actual_decorator(func):
        inferred: list[str] | str | None = None
        # Capture source at decoration time while the function is freshly
        # defined and linecache (IPython) still has the cell.
        _captured_source: str | None = None
        try:
            _captured_source = textwrap.dedent(inspect.getsource(func))
        except (OSError, TypeError):
            pass

        if output_label is None:
            try:
                source = _captured_source or ""
                tree = ast.parse(source)
                for node in ast.walk(tree):
                    if isinstance(node, ast.Return):
                        if isinstance(node.value, ast.Tuple):
                            inferred = [
                                n.id for n in node.value.elts if isinstance(n, ast.Name)
                            ]
                        elif isinstance(node.value, ast.Name):
                            inferred = [node.value.id]
                        break
            except (SyntaxError, Exception):
                pass

        final_output: list[str] | str = (
            inferred if inferred is not None else output_label
        )
        if final_output is None:
            raise ValueError(
                "Could not infer output labels — specify output_label explicitly."
            )

            final_output: list[str] | str = (
                inferred if inferred is not None else output_label
            )

        class FunctionNodeClass(FunctionNode):
            def __init__(self, *pos_args, label: str | None = None, **kwargs):
                super().__init__(func, output_labels=final_output, name=label)

                # The node author's default; the GUI toggle and generated
                # workflow code both overwrite it afterwards.
                self.isolate = isolate

                # Use the decoration-time capture; avoids linecache misses
                # that occur when nodes are instantiated after the source cell
                # has been overwritten or when code was run via exec().
                self._source = _captured_source
                self._module_path = (
                    f"{func.__module__}.{func.__name__}"
                    if func.__module__
                    else func.__name__
                )

                # Handle "name" kwarg as label when 'name' is not an input port
                if label is None and "name" in kwargs and "name" not in self.inputs:
                    self.label = kwargs.pop("name")

                # Positional args → input ports
                param_names = [
                    p.name
                    for p in inspect.signature(func).parameters.values()
                    if p.kind
                    in (
                        inspect.Parameter.POSITIONAL_ONLY,
                        inspect.Parameter.POSITIONAL_OR_KEYWORD,
                    )
                ]
                port_list_names = {
                    name
                    for name, port in self.inputs.ports.items()
                    if is_port_list_port(port)
                }

                # PortList declarations are applied first so that a call may
                # name a declaration and its children in either order — code
                # generation emits all-keyword calls and relies on this.
                port_list_kwargs = {
                    key: kwargs.pop(key)
                    for key in list(kwargs)
                    if key in port_list_names
                }
                for arg_val, param_name in zip(pos_args, param_names):
                    if param_name in port_list_names:
                        port_list_kwargs[param_name] = arg_val
                if port_list_kwargs:
                    _apply_port_list_kwargs(self, port_list_kwargs)

                for arg_val, param_name in zip(pos_args, param_names):
                    if param_name in port_list_names:
                        continue
                    if param_name in self.inputs:
                        self.inputs[param_name].value = arg_val

                # Keyword args → input ports
                for key, val in kwargs.items():
                    if key in self.inputs:
                        port = self.inputs[key]
                        if isinstance(val, (Port, Node)):
                            port._value = val
                            port.ready = True
                        else:
                            port.value = val
                    elif key in RESERVED_PORTS:
                        port_type, default = _RESERVED_PORT_DEFAULTS[key]
                        self.inputs.add(
                            key,
                            port_type=port_type,
                            default=default,
                            value=val,
                            has_explicit_default=True,
                        )
                    else:
                        raise ValueError(
                            f'Input port "{key}" does not exist on "{self.label}"'
                        )

            def __reduce__(self):
                kwargs: dict[str, Any] = {}
                # A PortList parent is emitted as an ordered dict carrying both
                # the labels and the child values, so the children themselves
                # must be skipped.  Collect them up front rather than relying
                # on the parent being iterated before its children.
                port_lists = {
                    name: pl
                    for name, port in self.inputs.ports.items()
                    if (pl := get_port_list(port)) is not None
                }
                children = {label for pl in port_lists.values() for label in pl.labels}
                for name, port in self.inputs.ports.items():
                    if name in port_lists:
                        kwargs[name] = {
                            label: self.inputs.ports[label]._value
                            for label in port_lists[name].labels
                            if label in self.inputs.ports
                        }
                        continue
                    if name in children:
                        continue
                    if _differs_from_default(port._value, port.default):
                        kwargs[name] = port._value
                return (
                    _reconstruct_function_node,
                    (
                        func.__module__,
                        func.__name__,
                        final_output,
                        self.label,
                        [],
                        kwargs,
                    ),
                )

        FunctionNodeClass.__name__ = func.__name__
        FunctionNodeClass.__qualname__ = func.__qualname__
        # Without this the class claims to live in ``aiflow.core.node``, so module
        # scanners (e.g. the sim-atlas collector) skip it as an import.
        FunctionNodeClass.__module__ = func.__module__
        FunctionNodeClass.__doc__ = func.__doc__
        FunctionNodeClass.node_type = "function_node"
        FunctionNodeClass._original_func = func
        # What the node author declared, so code generation can tell a
        # user's toggle apart from the library's own default.
        FunctionNodeClass._isolate_default = isolate
        return FunctionNodeClass

    if callable(output_label):
        func, output_label = output_label, None
        return actual_decorator(func)
    return actual_decorator


# ---------------------------------------------------------------------------
# as_inp_dataclass_node
# ---------------------------------------------------------------------------


def as_inp_dataclass_node(cls):
    """Convert a dataclass into a Node with one input port per field and one
    output port ``'output'`` holding the constructed dataclass instance.

    Example
    -------
    ::

        @as_inp_dataclass_node
        @dataclass
        class Config:
            lr: float = 1e-3
            epochs: int = 10
    """
    if not hasattr(cls, "__dataclass_fields__"):
        cls = dataclass(cls)

    # The decorator replaces the module-level name with DataclassInputNode, so
    # instances of the original dataclass can no longer be pickled via the
    # default mechanism (identity check fails).  Give the original class a
    # __reduce__ that routes through the decorated class.
    _original_module_path = f"{cls.__module__}.{cls.__name__}"

    def _original_cls_reduce(self):
        return (
            _reconstruct_original_dataclass_instance,
            (
                _original_module_path,
                {f.name: getattr(self, f.name) for f in fields(cls)},
            ),
        )

    cls.__reduce__ = _original_cls_reduce

    class DataclassInputNode(Node):
        def __init__(self, *pos_args, label: str | None = None, **kwargs):
            # Reserved port names that conflict with Node/Workflow internals
            RESERVED_PORT_NAMES = {"label"}

            # Check for reserved port names in dataclass fields
            for field in fields(cls):
                if field.name in RESERVED_PORT_NAMES:
                    raise ValueError(
                        f"Cannot use reserved keyword '{field.name}' as a port name in dataclass '{cls.__name__}'. "
                        f"Reserved port names are: {', '.join(sorted(RESERVED_PORT_NAMES))}. "
                        f"Please rename the field in your dataclass."
                    )

            super().__init__(label or cls.__name__)
            for field in fields(cls):
                port_type = field.type if field.type is not MISSING else None
                has_default = field.default is not MISSING
                default = field.default if has_default else None
                if getattr(field, "default_factory", MISSING) is not MISSING:
                    default = field.default_factory()
                    has_default = True
                self.add_input(
                    field.name,
                    port_type=port_type,
                    default=default,
                    has_explicit_default=has_default,
                )
                if has_default:
                    self.inputs[field.name]._value = default
                    self.inputs[field.name].ready = True
                else:
                    self.inputs[field.name]._value = NotData
                    self.inputs[field.name].ready = False

            self.add_output("output", port_type=cls)
            try:
                self._source = inspect.getsource(cls)
            except Exception:
                self._source = None
            self._module_path = (
                f"{cls.__module__}.{cls.__name__}"
                if hasattr(cls, "__module__")
                else cls.__name__
            )
            for arg_val, field in zip(pos_args, fields(cls)):
                self.inputs[field.name].value = arg_val
            for key, val in kwargs.items():
                if key in self.inputs:
                    self.inputs[key].value = val
                elif key in RESERVED_PORTS:
                    port_type, default = _RESERVED_PORT_DEFAULTS[key]
                    self.inputs.add(
                        key,
                        port_type=port_type,
                        default=default,
                        value=val,
                        has_explicit_default=True,
                    )
                else:
                    raise ValueError(
                        f'Input port "{key}" does not exist on "{self.label}"'
                    )

        def execute(self) -> None:
            inputs = {
                f.name: (
                    self.inputs[f.name].value
                    if self.inputs[f.name].ready
                    else self.inputs[f.name].default
                )
                for f in fields(cls)
            }
            self.outputs["output"].set_value(cls(**inputs))

        def get_value_as_dataclass(self):
            """Return the underlying dataclass instance without executing the node."""
            inputs = {
                f.name: (
                    self.inputs[f.name].value
                    if self.inputs[f.name].ready
                    else self.inputs[f.name].default
                )
                for f in fields(cls)
            }
            return cls(**inputs)

        def __reduce__(self):
            field_names = {f.name for f in fields(cls)}
            kwargs: dict = {}
            for name in field_names:
                port = self.inputs.ports.get(name)
                if port is None:
                    continue
                val = port._value
                if val is NotData or isinstance(val, (Node, Port)):
                    continue
                if _differs_from_default(val, port.default):
                    kwargs[name] = val
            return (
                _reconstruct_dataclass_node,
                (f"{cls.__module__}.{cls.__name__}", self.label, kwargs),
            )

    DataclassInputNode.__name__ = cls.__name__
    DataclassInputNode.__module__ = cls.__module__  # see as_function_node
    DataclassInputNode.__doc__ = cls.__doc__
    DataclassInputNode.node_type = "inp_dataclass_node"
    DataclassInputNode._is_inp_dataclass_node = True
    DataclassInputNode._original_dataclass = cls
    return DataclassInputNode


# ---------------------------------------------------------------------------
# as_out_dataclass_node
# ---------------------------------------------------------------------------


def as_out_dataclass_node(cls):
    """Convert a dataclass into a Node with one input port ``'input'`` and one
    output port per field.

    Example
    -------
    ::

        @as_out_dataclass_node
        @dataclass
        class Point:
            x: float
            y: float = 0.0

        # Produces ports:  input → Point instance
        #                  x, y  → float values
    """
    if not hasattr(cls, "__dataclass_fields__"):
        cls = dataclass(cls)

    # Register the raw dataclass under a distinct name so pickle can resolve it.
    # as_out_dataclass_node returns DataclassOutputNode, which overwrites the
    # original class name in the module namespace. Instances of the raw dataclass
    # then share a (module, qualname) that resolves to DataclassOutputNode — a
    # different object — causing pickle to raise "it's not the same object".
    # Storing the raw class under a mangled name keeps it reachable for
    # pickle.loads on the other side of a ForkExecutor boundary.
    import sys as _sys

    # inspect.getsource locates a class by its __qualname__, so read the
    # source before the rename below makes the definition unfindable.
    try:
        _captured_source = inspect.getsource(cls)
    except Exception:
        _captured_source = None
    _dc_pickle_name = cls.__qualname__ + "__dataclass__"
    cls.__qualname__ = _dc_pickle_name
    if (_mod := _sys.modules.get(cls.__module__)) is not None:
        setattr(_mod, _dc_pickle_name, cls)

    class DataclassOutputNode(Node):
        _original_dataclass = cls
        dataclass_type = cls

        def __init__(self, *pos_args, label: str | None = None, **kwargs):
            super().__init__(label or cls.__name__)
            self.add_input("input", port_type=cls)
            for field in fields(cls):
                port_type = field.type if field.type is not MISSING else None
                self.add_output(field.name, port_type=port_type)
            self._source = _captured_source
            self._module_path = (
                f"{cls.__module__}.{cls.__name__}"
                if hasattr(cls, "__module__")
                else cls.__name__
            )
            if pos_args:
                self.inputs["input"].value = pos_args[0]
            if "input" in kwargs:
                self.inputs["input"].value = kwargs.pop("input")
            if kwargs:
                raise ValueError(
                    f'Unexpected keyword arguments for "{self.label}": '
                    f"{', '.join(kwargs)}"
                )

        def execute(self) -> None:
            inp_port = self.inputs["input"]
            if not inp_port.ready:
                raise ValueError(f'Input port "input" not ready on "{self.label}"')
            instance = inp_port.value
            if not isinstance(instance, cls):
                raise TypeError(
                    f"Expected {cls.__name__}, got {type(instance).__name__}"
                )
            for field in fields(cls):
                self.outputs[field.name].set_value(getattr(instance, field.name))

        def __reduce__(self):
            # Without this, copy/pickle fall back to ``cls.__new__`` +
            # ``Node.__setstate__``, which cannot rebuild the ports this class
            # creates in ``__init__`` — the copy would silently come back with
            # no ports at all and corrupt any enclosing GroupNode.
            kwargs: dict = {}
            for name, port in self.inputs.ports.items():
                val = port._value
                if val is NotData or isinstance(val, (Node, Port)):
                    continue
                if _differs_from_default(val, port.default):
                    kwargs[name] = val
            return (
                _reconstruct_dataclass_output_node,
                (f"{cls.__module__}.{cls.__name__}", self.label, kwargs),
            )

        @classmethod
        def dataclass(cls, **kwargs):
            """Convenience: create node pre-loaded with a dataclass instance."""
            return cls(cls._original_dataclass(**kwargs))

        @classmethod
        def pure_dataclass(cls, **kwargs):
            """Return the raw dataclass instance."""
            return cls._original_dataclass(**kwargs)

    DataclassOutputNode.__name__ = cls.__name__
    DataclassOutputNode.__module__ = cls.__module__  # see as_function_node
    DataclassOutputNode.__doc__ = cls.__doc__
    DataclassOutputNode.node_type = "out_dataclass_node"
    return DataclassOutputNode


# ---------------------------------------------------------------------------
# Placeholders and utilities
# ---------------------------------------------------------------------------


def as_macro_node(x):
    """Placeholder macro-node decorator. Returns the argument unchanged."""
    return x


def inject_executor_resource_kwargs(node: Node, executor: Any) -> None:
    """Set input ports on *node* — and, if *node* is a GroupNode, on its
    inner subgraph nodes — from ``executor``'s resource kwargs (e.g.
    ``threads_per_core``), wherever a port name matches a parameter the
    target function actually declares.

    Used by :meth:`GroupNode.execute` when an executor is wired directly to
    the GroupNode's own ``executor`` port, and by ``IterToDataFrame``'s
    parallel dispatch (``aiflow.core.stdlib.controls._iterate_node``) when the
    executor instead lives on the *iterating* node rather than on the
    GroupNode being iterated — the two are separate submission paths that
    would otherwise each need this logic duplicated.
    """
    if executor is None:
        return
    exec_kwargs = (getattr(executor, "info", None) or {}).get("executor_kwargs", {})
    if not exec_kwargs:
        return

    def _inject(n: Node) -> None:
        if not isinstance(n, FunctionNode):
            return
        func_params = set(inspect.signature(n.func).parameters)
        for key, val in exec_kwargs.items():
            if key in func_params and key in n.inputs.ports:
                port = n.inputs.ports[key]
                port._value = val
                port.ready = True
                port._injected = True

    _inject(node)
    if isinstance(node, GroupNode):
        for inner_node in node.subgraph.nodes.values():
            _inject(inner_node)


def run_closure_with_input(node: Node, **kwargs: Any) -> Any:
    """Execute a partially-wired *node* with additional input values.

    The node already has some inputs set (e.g. from a workflow graph).
    This function supplies the remaining variable inputs and calls
    :meth:`Node.run`, which is useful for parallel sweeps over the
    same node template.

    Parameters
    ----------
    node:
        Partially-initialised node.
    **kwargs:
        Extra input values keyed by port name.

    Returns
    -------
    Any
        Result of :meth:`Node.run`.
    """
    for input_label, value in kwargs.items():
        node.inputs.__setattr__(input_label, value)
    return node.run()
