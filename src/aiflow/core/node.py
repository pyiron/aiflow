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
    get_node_from_path      Import a node class from a dotted path
    run_closure_with_input  Execute a partially-wired node with extra kwargs
"""

from __future__ import annotations
import __future__

import ast
import copy
import dataclasses
import hashlib
import importlib
import inspect
import itertools
import linecache
import logging
import os
import sys
import textwrap
import types
import weakref
from dataclasses import MISSING, dataclass, fields
from typing import TYPE_CHECKING, Any

# Module references, not ``from .identity import get_hash``: both import this
# module, so either may be imported first.
from .ports import (
    NotData,
    Port,
    PortCollection,
    PortList,
    declared_port_list,
    get_port_list,
    is_port_list_port,
    resolve_port_types,
    resolve_port_value,
    values_equal,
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


def reload_requested(force_module_reload: bool | None) -> bool:
    """Whether node modules are reloaded: *force_module_reload*, or the
    ``PYIRONFLOW_RELOAD_MODULES`` environment variable when it is ``None``."""
    if force_module_reload is not None:
        return force_module_reload
    return os.getenv("PYIRONFLOW_RELOAD_MODULES", "false").lower() == "true"


def get_node_from_path(
    import_path: str,
    log=None,
    graph=None,
    debug: bool = False,
) -> Node | None:
    """Import and instantiate a node from a dotted path.

    Returns ``None``, with the error logged, when the import fails.

    Parameters
    ----------
    import_path:
        Dotted module path (``pkg.sub.ClassName``) or a plain module name.
    log:
        Optional logger with an ``append_stderr`` method.
    graph:
        Optional :class:`~graph.Graph`; used for ``force_module_reload``.
    debug:
        When ``True``, print debug information to *stdout* in addition to
        emitting a :mod:`logging` DEBUG record.
    """
    force_reload = reload_requested(getattr(graph, "force_module_reload", None))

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
# Running code as a module
# ---------------------------------------------------------------------------

#: Start of the names of the modules :func:`run_as_module` runs code in.
_CODE_MODULE = "_aiflow_code_"
_code_module_numbers = itertools.count()
#: Marks the namespace of a module :func:`run_as_module` ran.
_LOADED_CODE = "__aiflow_loaded_code__"


def run_as_module(code: str, *, flags: int = 0, **names: Any) -> dict[str, Any]:
    """Run *code* as a fresh module and return the module's namespace.

    *names* are defined before the code runs; *flags* are compiler flags.
    The module has a name of its own, so an ``if __name__ == "__main__":``
    block doesn't run, and leaves ``sys.modules`` once the code has run.  What
    the code defines reports ``__main__``: its nodes at once
    (:func:`_claim_for_main`), the rest when it has run (:func:`_move_to_main`).
    ``linecache`` keeps the code, so ``inspect.getsource`` finds definitions.
    """
    filename = f"<aiflow code {hashlib.sha256(code.encode()).hexdigest()[:12]}>"
    compiled = compile(code, filename, "exec", flags=flags, dont_inherit=True)
    linecache.cache[filename] = (
        len(code),
        None,
        code.splitlines(keepends=True),
        filename,
    )
    module = types.ModuleType(f"{_CODE_MODULE}{next(_code_module_numbers)}")
    module.__file__ = filename
    vars(module).update(names, **{_LOADED_CODE: True})
    sys.modules[module.__name__] = module
    try:
        exec(compiled, vars(module))  # noqa: S102
    finally:
        del sys.modules[module.__name__]
    _move_to_main(vars(module))
    return vars(module)


def _move_to_main(namespace: dict[str, Any]) -> None:
    """Give the module of *namespace*, and the functions and classes defined in
    it, the name ``__main__``.

    Values of such classes are hashed and stored with the class's module, so it
    must be the same each time the code is loaded, and one that can be imported.
    """
    loaded_as = namespace["__name__"]
    namespace["__name__"] = "__main__"  # for classes its functions define later
    definitions = list(namespace.values())
    while definitions:
        definition = definitions.pop()
        if (
            isinstance(definition, type | types.FunctionType)
            and definition.__module__ == loaded_as
        ):
            definition.__module__ = "__main__"
            definitions += vars(definition).values()  # nested classes


def _claim_for_main(definition: Any, namespace: dict | None = None) -> bool:
    """Give the function or class behind a node the module ``__main__`` if no
    import can reach it, and say so.

    That is code run by :func:`run_as_module`, or by a bare ``exec`` (no
    module at all).  A workflow file that is loaded then names its nodes, and
    hashes them, like the same file run as a script.  Every node decorator
    calls this, after it has read the definition's source: ``inspect`` finds a
    class through its module.  Code that runs after the module has run (a
    function of it, called later) reports ``__main__`` already; it is told from
    the real ``__main__`` by its globals: a function's own, else *namespace*,
    those of the code that applied the decorator.  A class imported from
    elsewhere keeps its module.
    """
    module = definition.__module__
    namespace = getattr(definition, "__globals__", namespace) or {}
    # A bare exec leaves a function no module, and a class "builtins".
    loaded = module in (None, "builtins") or module.startswith(_CODE_MODULE)
    if not (loaded or (module == "__main__" and namespace.get(_LOADED_CODE))):
        return False
    definition.__module__ = "__main__"
    return True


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

    This is the one way back from a stored definition to a node.  The source
    runs as a module (:func:`run_as_module`), like a workflow file, but it is
    only the definition, without the imports of the file it was taken from.  So
    the names of ``aiflow.core`` and of ``dataclasses`` decorators are defined
    for it, and its annotations are not evaluated when it runs: one that names
    something else (``pd.DataFrame``) stays a string.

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
    from aiflow import core

    try:
        names = {name: getattr(core, name) for name in core.__all__}
        ns = run_as_module(
            source,
            flags=__future__.annotations.compiler_flag,
            dataclass=dataclass,
            field=dataclasses.field,
            **names,
        )
        cls = ns.get(qualname)
        if cls is None:
            available = [k for k in ns if not k.startswith("_") and k not in names]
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
    """Return ``True`` unless *value* is the default itself.

    Serialisation uses this to leave out the ports that still carry their
    declared default, and rebuilds them from it.  That is only right when the
    rebuilt value is the same value: ``False``, ``0``, ``0.0``, ``-0.0``,
    ``np.int64(0)`` and a size-1 array all compare equal, yet they are different
    inputs (different types, different node hash, and ``-0.0`` serialises
    differently from ``0.0``).  So "the default" means the same type and value at
    every depth: floats compare by ``repr``, lists and tuples element by element,
    dicts by keys and values (see :func:`_same_value`).

    The comparison never raises.  numpy arrays, pandas frames and similar objects
    return an element-wise result from ``==`` whose ``bool()`` raises, for *any*
    default; defaults are JSON primitives or lists, tuples and dicts of them (see
    :func:`~aiflow.core.ports.validate_port_default`), so a value that cannot be
    compared to one is not that default and therefore differs.
    """
    return not _same_value(value, default)


def _same_value(a: Any, b: Any) -> bool:
    """Whether *a* and *b* are the same value of the same type, at every depth."""
    if a is b:
        return True
    if type(a) is not type(b):
        return False
    if isinstance(a, float):
        return repr(a) == repr(b)
    if isinstance(a, (list, tuple)):
        return len(a) == len(b) and all(_same_value(x, y) for x, y in zip(a, b))
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(_same_value(a[k], b[k]) for k in a)
    return values_equal(a, b)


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
    #: An interactive node has asked the user and is waiting for the answer.
    WAITING_FOR_INPUT = "WaitingForInput"


@dataclass
class RunInfo:
    """What the result store records about a node's most recent run.

    Set by :meth:`Node.run`, and put back when a run's result is collected
    later (a queue job), so the stored row describes the run, not the
    collection.
    """

    #: When the run started.
    start_time: datetime | None = None
    #: How long it took, in seconds.
    execution_time: float | None = None
    #: Who ran it.
    user: str | None = None
    #: Hash of the node this one was derived from (a sweep's template, the
    #: previous run of a resubmitted job), stored as the row's ``master_hash``.
    parent_hash: str | None = None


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
    #: Source code of the node definition, when it could be captured.
    _source: str | None = None

    #: Set on the classes the node decorators generate (``as_function_node``,
    #: ``as_inp_dataclass_node``, ``as_out_dataclass_node``).  Declared without a
    #: value: code tests for them with ``hasattr``.
    node_type: str
    _original_func: Callable[..., Any]
    _isolate_default: bool
    #: False for a node whose outputs are not a function of its inputs (it
    #: asks the user, reads a sensor).  Set by ``as_function_node(deterministic=)``;
    #: see :func:`aiflow.core.identity.is_deterministic`.
    _deterministic: bool = True
    #: True for a node that asks the user: it runs on the run's own thread.
    _interactive: bool = False
    _is_inp_dataclass_node: bool
    _original_dataclass: type

    def __init__(self, label: str, parent: GroupNode | None = None):
        self.label = label
        self.parent = parent
        self._graph: Graph | None = None
        self.expanded: bool = False
        self.inputs = PortCollection(self)
        self.outputs = PortCollection(self)

    @property
    def run_info(self) -> RunInfo:
        """The metadata of this node's most recent run, see :class:`RunInfo`.

        Each node has its own; a node built without ``__init__`` (a copy, an
        unpickled node) gets an empty one on first access.  :meth:`run`
        starts a new one, so whatever links the run to another node
        (``parent_hash``) is set after it starts.
        """
        info = self.__dict__.get("_run_info")
        if info is None:
            info = self.__dict__["_run_info"] = RunInfo()
        return info

    @property
    def source(self) -> str | None:
        """Source code of the node's definition, or ``None`` when it could not
        be captured."""
        return self._source

    @property
    def module_path(self) -> str:
        """Dotted path of the node's definition (``module.name``), part of the
        node's hash and its ``type`` in a saved workflow."""
        return getattr(
            self,
            "_module_path",
            f"{self.__class__.__module__}.{self.__class__.__name__}",
        )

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

    def run(self) -> Any:
        """Execute this node alone and return its outputs.

        A single node's run neither looks up nor stores results; a graph run
        does (see :meth:`aiflow.core.Graph.run`).
        """
        import getpass
        from datetime import datetime

        # Status is also driven by Graph._execute_nodes() when this node runs
        # as part of a graph; setting it here covers standalone node.run().
        # A new run starts a new record: what an earlier run, or the row this
        # node was restored from, said about it (its parent hash too) describes
        # another run.  Who ran it is known before it runs, and the two rows
        # that most need saying so — a submission check-point and a failure —
        # never reach the success path below.  ``execution_time`` genuinely
        # cannot be set here; this one can.
        self.__dict__["_run_info"] = RunInfo(
            start_time=datetime.now(), user=getpass.getuser()
        )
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
        self.run_info.execution_time = (
            datetime.now() - self.run_info.start_time
        ).total_seconds()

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

    def _queue_cache_directory(self, store=None) -> str:
        """Where the queue would have written this node's result, or ``""``.

        First from the executor wired to this node, which is authoritative and
        needs nothing else; failing that from the rows of *store* (by default
        the store a run of this node uses), which remember the executor of a
        node submitted in an earlier session (see
        :func:`aiflow.core.remote_cache.cache_directory_for`).
        """
        from .remote_cache import (
            cache_directory_for,
            executor_cache_directory,
            recovery_hash,
            run_store,
        )

        port = self.inputs.ports.get("executor")
        executor = getattr(port, "_value", None)
        if executor is not None:
            directory = executor_cache_directory(executor)
            if directory:
                return directory

        if store is None:
            store = run_store(self)
        return cache_directory_for(store, recovery_hash(self))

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

    # ------------------------------------------------------------------ #
    #  Copy / serialisation                                                #
    # ------------------------------------------------------------------ #

    def copy(self, *, detached: bool = False) -> "Node":
        """Copy the node: its type, definition and current input values.

        By default the copy sits in a copy of this node's graph, under the same
        parent (for closure semantics).  With ``detached=True`` it belongs to no
        graph and no parent, ready to be added to another graph.
        """
        cls = self.__class__
        new_node: Node = cls.__new__(cls)
        new_node.label = self.label
        new_node.parent = None if detached else self.parent
        new_node._graph = None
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
                has_explicit_default=port.has_explicit_default,
            )
            new_node.inputs[name].ready = port.ready

        new_node.outputs = PortCollection(new_node)
        for name, port in self.outputs.ports.items():
            new_node.outputs.add(
                name,
                port.type,
                port.default,
                port.default,
                has_explicit_default=port.has_explicit_default,
            )
            new_node.outputs[name].ready = False

        if self._graph is not None and not detached:
            new_node._graph = self._graph.copy()
            new_node._graph.nodes[self.label] = new_node
        return new_node

    def __getstate__(self) -> dict:
        return {
            "type": self.module_path,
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
        # Defaults the factory signature declared, by parameter.  Kept apart from
        # ``Port._has_explicit_default``, which is cleared on ports still at
        # their default so the node hash ignores the signature.
        self._factory_defaults: dict = {}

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

    # ── Python data model ────────────────────────────────────────────── #

    def __contains__(self, item) -> bool:
        label = item if isinstance(item, str) else getattr(item, "label", None)
        return label in self.subgraph.nodes

    def __iter__(self):
        yield from self.subgraph.nodes.values()

    def __len__(self) -> int:
        return len(self.subgraph.nodes)

    # ------------------------------------------------------------------ #
    #  Factory identity                                                    #
    # ------------------------------------------------------------------ #

    def _set_factory(
        self,
        name: str,
        module: str,
        *,
        nested: bool,
        inputs: dict,
        defaults: dict,
    ) -> None:
        """Make this group the call of the ``@group_node`` factory *name* in
        *module*, called with *inputs*, whose signature declares *defaults*.
        The hash reads the type set here."""
        self._factory_name = name
        self._factory_module = module
        # A factory defined inside a function cannot be imported from its module.
        self._factory_nested = nested
        self._module_path = f"{module}.{name}"
        self._factory_inputs = inputs
        self._factory_defaults = {
            name: default
            for name, default in defaults.items()
            if isinstance(default, (str, int, float, bool, type(None)))
        }

        # A factory call marks every parameter that has a default as
        # explicitly defaulted, which forces it into the node hash.  That makes
        # the hash depend on the factory signature rather than on the values:
        # adding a new defaulted parameter changes the hash of every existing
        # call, so DB entries written before the parameter existed stop
        # matching after a reload.  Clear the flag for ports still sitting at
        # their default so the hash covers only values that actually differ.
        # `ready` is set independently, so value forwarding into the subgraph
        # is unaffected.
        for alias, port in self.inputs.ports.items():
            if alias in RESERVED_PORTS:
                continue
            if port._has_explicit_default and values_equal(port._value, port.default):
                port._has_explicit_default = False

    def _set_factory_source(self, source: str | None) -> None:
        """Record *source* as the factory's, and its version."""
        self._factory_source = source
        self._factory_version = (
            "source_unavailable"
            if source is None
            else hashlib.sha256(source.encode()).hexdigest()[:16]
        )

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
            has_explicit_default=child_port.has_explicit_default,
            widget=child_port.widget,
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
            has_explicit_default=child_port.has_explicit_default,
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

            # Define the runner as a local function so cloudpickle serialises
            # it by value (bytecode), not by reference.  A module-level
            # function would be pickled as "aiflow.core.node._execute_subgraph_remotely"
            # and fail on a remote worker that runs the installed package
            # (which may not have this function yet).
            _required_labels = frozenset(self._output_source_labels())

            def _subgraph_runner(subgraph):
                from aiflow.core.ports import NotData as _NotData

                subgraph._required_labels = _required_labels
                subgraph.run()
                return {
                    _nl: {
                        _pn: _p._value
                        for _pn, _p in _n.outputs.ports.items()
                        if _p._value is not _NotData
                    }
                    for _nl, _n in subgraph.nodes.items()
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
                {"subgraph": self.subgraph},
                label=self.label,
            )

            # Apply remote output values back to the local subgraph so that
            # _collect_subgraph_outputs() can pull them onto GroupNode ports.
            self._apply_subgraph_snapshot(_result_snapshot)
        else:
            # The subgraph's run stores where the enclosing run does: it finds
            # the store through the run context (resolve_store).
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
        if group_port.ready or group_port.has_explicit_default:
            child_port._value = resolve_port_value(group_port)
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
    #  Copy                                                                #
    # ------------------------------------------------------------------ #

    def copy(self, name: str | None = None) -> "GroupNode":
        """
        Create an independent copy of this group for use in another workflow.

        The copy is what a deep copy is (every value, the factory metadata and
        the hash are kept), under a new label if one is given.

        Parameters
        ----------
        name : str, optional
            Label for the new GroupNode.  Defaults to this node's label.
        """
        import copy as _copy

        from .transport import group_state, reconstruct_group

        state = _copy.deepcopy(group_state(self, for_worker=False))
        state["parent"] = None
        if name:
            state["label"] = name
        new = reconstruct_group(state)
        # A node class whose ports are built in __init__ but which defines no
        # __reduce__ comes back from the copy empty (Node.__setstate__ can only
        # restore port *values*).  Fail here, with an actionable message, rather
        # than hand back a corrupt group that breaks later, at execute() time.
        for lbl, original in self.subgraph.nodes.items():
            lost_in = set(original.inputs.ports) - set(
                new.subgraph.nodes[lbl].inputs.ports
            )
            lost_out = set(original.outputs.ports) - set(
                new.subgraph.nodes[lbl].outputs.ports
            )
            if lost_in or lost_out:
                raise RuntimeError(
                    f"Copying group '{self.label}': node '{lbl}' "
                    f"({type(original).__name__}) lost ports during the copy "
                    f"(inputs={sorted(lost_in)}, outputs={sorted(lost_out)}). "
                    f"Its class needs a __reduce__ that rebuilds its ports."
                )
        return new

    # ------------------------------------------------------------------ #
    #  Save format, transport and copy                                      #
    # ------------------------------------------------------------------ #

    def to_dict(self) -> dict:
        """The group as a JSON-native, versioned document: the save format.

        See :mod:`aiflow.core.graph_format`.  The subgraph is nested in it.
        """
        from .graph_format import group_to_dict

        return group_to_dict(self)

    @classmethod
    def from_dict(cls, doc: dict) -> "GroupNode":
        """Rebuild a group from :meth:`to_dict`'s document.

        A document of an older version is upgraded.  Raises :class:`ValueError`
        for another format or a newer version.  Node definitions in the document are executed: load only documents you
        trust.
        """
        from .graph_format import group_from_dict

        return group_from_dict(cls, doc)

    # Transport and in-process copy: see aiflow.core.transport.  A copy sent to a
    # worker leaves the values of the ``store`` and ``executor`` ports behind;
    # an in-process copy keeps them.
    def __reduce__(self):
        from .transport import group_state, reconstruct_group

        return (reconstruct_group, (group_state(self, for_worker=True),))

    def __deepcopy__(self, memo):
        import copy

        from .transport import group_state, reconstruct_group

        state = copy.deepcopy(group_state(self, for_worker=False), memo)
        new = reconstruct_group(state)
        memo[id(self)] = new
        return new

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
        port_types = resolve_port_types(self.func)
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
            declared = declared_port_list(
                param.default, port_types.get(name, inspect.Parameter.empty)
            )
            if declared is not None:
                self._setup_port_list(name, declared, param_names)
                continue

            port_type = port_types.get(name)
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

        return_type = port_types.get("return")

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
        if _is_plain_node_type(port.type):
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
        to a cluster themselves (``aiflow.core.sweep``), so that a cell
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

        for port in self.inputs.ports.values():
            port.check_widget()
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


def _new_node(module_path: str, source: str | None) -> "Node":
    """A fresh node of the class at *module_path*, or defined by *source* when
    no import reaches the class (:func:`_claim_for_main`)."""
    if source is None:
        node = get_node_from_path(module_path)
        if node is None:
            raise ImportError(f"Cannot reconstruct node from path: {module_path!r}")
        return node
    name = module_path.rpartition(".")[2]
    node, why = create_node_from_source(source, name)
    if node is None:
        raise RuntimeError(
            f"Could not rebuild '{name}' from its own definition: {why}. "
            "A node written inside a workflow file has to stand on its own — "
            "check that it does not reach for anything declared beside it."
        )
    return node


def _reconstruct_function_node(
    module_name: str,
    func_name: str,
    output_labels: list[str],
    label: str | None,
    args: list,
    kwargs: dict,
    source: str | None = None,
) -> "Node":
    """Reconstruct a :func:`as_function_node`-produced node during unpickling."""
    node = _new_node(f"{module_name}.{func_name}", source)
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

    module_name, _, class_name = module_path.rpartition(".")
    module = importlib.import_module(module_name)
    node_cls = getattr(module, class_name)  # the DataclassInputNode class
    original_cls = node_cls._original_dataclass
    return original_cls(**field_values)


def _reconstruct_dataclass_node(
    module_path: str,
    label: str | None,
    kwargs: dict,
    source: str | None = None,
) -> "Node":
    """Reconstruct an :func:`as_inp_dataclass_node`-produced node during unpickling."""
    node = _new_node(module_path, source)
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
    source: str | None = None,
) -> "Node":
    """Reconstruct an :func:`as_out_dataclass_node`-produced node during unpickling."""
    node = _new_node(module_path, source)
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


def as_function_node(
    output_label=None,
    *,
    isolate: bool = False,
    deterministic: bool = True,
    interactive: bool = False,
):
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
    deterministic:
        ``False`` for a node whose outputs are not a function of its inputs: it
        asks the user, reads a sensor or the clock.  Such a node always runs,
        is never restored from or saved to a store, and the nodes downstream of
        it are keyed by the values it returned instead of by the node (see
        :class:`aiflow.core.identity.Keys`).  A node that draws from a seeded
        generator is deterministic.
    interactive:
        ``True`` for a node that asks the user (it implies
        ``deterministic=False``).  It runs on the thread of the run, never on
        an executor, because the answer comes from the run's host.
    """
    deterministic = deterministic and not interactive

    def actual_decorator(func):
        inferred: list[str] | str | None = None
        # Capture source at decoration time while the function is freshly
        # defined and linecache (IPython) still has the cell.
        _captured_source: str | None = None
        try:
            _captured_source = textwrap.dedent(inspect.getsource(func))
        except (OSError, TypeError):
            pass
        _rebuild_source = (_captured_source or "") if _claim_for_main(func) else None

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
                self._module_path = f"{func.__module__}.{func.__name__}"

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
                        _rebuild_source,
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
        FunctionNodeClass._deterministic = deterministic
        FunctionNodeClass._interactive = interactive
        return FunctionNodeClass

    if callable(output_label):
        func, output_label = output_label, None
        return actual_decorator(func)
    return actual_decorator


# ---------------------------------------------------------------------------
# as_inp_dataclass_node
# ---------------------------------------------------------------------------


def _defining_namespace(cls: type) -> dict | None:
    """The globals of the code that applied a dataclass node decorator to
    *cls*, if they aren't its module's: a class :func:`_claim_for_main` renamed
    has no module to look them up in.
    """
    namespace = sys._getframe(2).f_globals
    module = sys.modules.get(cls.__module__)
    return None if getattr(module, "__dict__", None) is namespace else namespace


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

    try:
        _captured_source = inspect.getsource(cls)
    except Exception:
        _captured_source = None
    _rebuild_source = (
        (_captured_source or "")
        if _claim_for_main(cls, sys._getframe(1).f_globals)
        else None
    )
    globalns = _defining_namespace(cls)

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
        _defining_globals = globalns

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
            port_types = resolve_port_types(cls, globalns)
            for field in fields(cls):
                port_type = port_types.get(field.name)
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
            self._source = _captured_source
            self._module_path = f"{cls.__module__}.{cls.__name__}"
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
                (
                    f"{cls.__module__}.{cls.__name__}",
                    self.label,
                    kwargs,
                    _rebuild_source,
                ),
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
    _rebuild_source = (
        (_captured_source or "")
        if _claim_for_main(cls, sys._getframe(1).f_globals)
        else None
    )
    globalns = _defining_namespace(cls)
    _dc_pickle_name = cls.__qualname__ + "__dataclass__"
    cls.__qualname__ = _dc_pickle_name
    cls._is_from_loaded_code = _rebuild_source is not None
    if (_mod := _sys.modules.get(cls.__module__)) is not None:
        # Loaded code reports __main__ too, but must not replace what the real
        # __main__ (a notebook, a script) defined under the same name.
        _registered = getattr(_mod, _dc_pickle_name, cls)
        if _registered._is_from_loaded_code or not cls._is_from_loaded_code:
            setattr(_mod, _dc_pickle_name, cls)

    class DataclassOutputNode(Node):
        _original_dataclass = cls
        dataclass_type = cls
        _defining_globals = globalns

        def __init__(self, *pos_args, label: str | None = None, **kwargs):
            super().__init__(label or cls.__name__)
            self.add_input("input", port_type=cls)
            port_types = resolve_port_types(cls, globalns)
            for field in fields(cls):
                port_type = port_types.get(field.name)
                self.add_output(field.name, port_type=port_type)
            self._source = _captured_source
            self._module_path = f"{cls.__module__}.{cls.__name__}"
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
                (
                    f"{cls.__module__}.{cls.__name__}",
                    self.label,
                    kwargs,
                    _rebuild_source,
                ),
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
    the GroupNode's own ``executor`` port, and by the sweeps'
    dispatch (``aiflow.core.sweep.run_sweep``) when the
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
