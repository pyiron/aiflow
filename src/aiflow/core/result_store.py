"""Where a run's results are kept: the store interfaces and core's file store.

A :class:`ResultStore` maps a node's key (:func:`aiflow.core.get_hash`, taken
before the node runs) to its stored outputs.  :class:`FileStore` keeps them in
``<path>/<key>.hdf5``.  A :class:`CheckpointStore` also keeps rows that describe
runs, which queue check-pointing needs; ``aiflow.database``'s
``PostgreSQLInstanceDatabase`` is one.
"""

from __future__ import annotations

import logging
import os
import sys
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

from aiflow.core.identity import Keys, is_deterministic
from aiflow.core.paths import expand_user_path
from aiflow.core.settings import storage_paths
from aiflow.core.storage.outputs import load_outputs, store_node_outputs

if TYPE_CHECKING:
    from aiflow.core.node import Node

logger = logging.getLogger(__name__)

#: A row's ``status`` for a node that has been handed to an executor but has
#: not come back yet.  The row exists only so the node can be found again after
#: the client dies; it carries no outputs, and the restore path must never treat
#: it as a completed run.
STATUS_SUBMITTED = "Submitted"

#: A row's ``status`` for a node recorded as part of *another* node's
#: check-point.  Writing a submitted node stores its whole upstream graph so the
#: workflow can be rebuilt, but those upstream rows describe nodes that are not
#: queued and whose outputs were not stored.  They need their own marker for two
#: reasons: they must not be listed as outstanding queue jobs, and — like a
#: submitted row — they must be *updatable*, so the completion write that lands
#: when the node really does finish is not dropped by ``ON CONFLICT DO NOTHING``.
STATUS_PENDING = "Pending"

#: A row's ``status`` for a node that finished and was meant to keep its
#: outputs, but whose outputs could not be stored (an unpicklable figure).  Such
#: a row stands in for running the node again, if nothing consumes its outputs;
#: a row without outputs written only to record a run never does.
STATUS_OUTPUTS_SKIPPED = "OutputsSkipped"

#: Statuses that mean "this row was written before the node finished".  A row in
#: one of these states has no outputs by design and may be overwritten.
STATUS_INCOMPLETE = frozenset({STATUS_SUBMITTED, STATUS_PENDING})


@dataclass(frozen=True)
class Hit:
    """A stored result: the node's outputs, by port label."""

    outputs: dict[str, Any]


@runtime_checkable
class ResultStore(Protocol):
    """Stores a node's outputs under a key and returns them for that key."""

    def lookup(self, key: str) -> Hit | None:
        """The outputs stored under *key*, or ``None`` when there are none."""
        ...

    def exists(self, key: str) -> bool:
        """Whether :meth:`lookup` finds a result for *key*, without loading it."""
        ...

    def save(
        self, node: Node, key: str, *, outputs: bool, is_terminal: bool = False
    ) -> None:
        """Store *node* under *key*.

        With ``outputs=False`` the store only records that the node ran, if it
        keeps such records, and :meth:`lookup` still finds nothing for *key*.
        *is_terminal* says that no node downstream consumed the node's outputs.
        """
        ...


@runtime_checkable
class CheckpointStore(ResultStore, Protocol):
    """A :class:`ResultStore` that also keeps rows describing runs."""

    def mark_submitted(
        self, node: Node, key: str, *, executor_hash: str | None = None
    ) -> None:
        """Record *node*, about to wait on an executor, as submitted under *key*.

        Its upstream nodes are recorded as pending, so the workflow can be
        rebuilt from the rows if the client dies during the wait.  A check-point
        is not a result: :meth:`lookup` finds nothing for these keys.
        *executor_hash* is the key of the node that provides the executor, when
        the node has no ``executor`` port of its own (a sweep cell).
        """
        ...

    def record(self, key: str) -> Mapping[str, Any] | None:
        """The row stored under *key* (``status``, ``output_path``,
        ``is_terminal``, …), or ``None`` when there is none."""
        ...


class FileStore:
    """A :class:`ResultStore` that keeps each result in ``<path>/<key>.hdf5``.

    Args:
        path: The directory.  ``~`` is expanded.  ``None`` means the configured
            data directory (:func:`aiflow.core.settings.storage_paths`), looked
            up each time the store is used.
    """

    def __init__(self, path: str | os.PathLike | None = None):
        self._path = None if path is None else expand_user_path(path)

    def __repr__(self) -> str:
        return f"{type(self).__name__}({self._path!r})"

    @property
    def path(self) -> Path:
        """The directory the results are stored in."""
        return storage_paths().data if self._path is None else self._path

    def _file(self, key: str) -> Path:
        return self.path / f"{key}.hdf5"

    def lookup(self, key: str) -> Hit | None:
        """The outputs stored under *key*; ``None`` when there is no file.

        Raises when the file exists but cannot be read.
        """
        outputs = load_outputs(self._file(key))
        return None if outputs is None else Hit(outputs)

    def exists(self, key: str) -> bool:
        return self._file(key).exists()

    def save(
        self, node: Node, key: str, *, outputs: bool, is_terminal: bool = False
    ) -> None:
        """Write *node*'s outputs under *key*; with ``outputs=False``, nothing."""
        if outputs:
            store_node_outputs(node, self.path, node_hash=key)


# --------------------------------------------------------------------------- #
#  The run's one way to a store                                                #
# --------------------------------------------------------------------------- #


def resolve_store(graph=None, override: ResultStore | None = None) -> ResultStore:
    """The store a run of *graph* uses, decided once when the run starts.

    In order: *override* (``run(store=)``); the store given to the graph's
    constructor; the store of the run this one is nested in (a GroupNode's
    subgraph); the default :class:`FileStore`.
    """
    if override is not None:
        return override
    own = getattr(graph, "store", None)
    if own is not None:
        return own
    # Not at module level: remote_cache imports this module.
    from aiflow.core.remote_cache import current_run_node

    run = current_run_node()
    if run is not None and run.store is not None:
        return run.store
    return FileStore()


def keeps_outputs(node, store_all: bool) -> bool:
    """Whether *node*'s outputs are kept: its ``store`` input, or ``store_all``.
    Never for a non-deterministic node: its inputs do not name its outputs."""
    if not is_deterministic(node):
        return False
    port = node.inputs.ports.get("store")
    return store_all or bool(getattr(port, "value", False))


def _warn(logger_cb, message: str, *args) -> None:
    """Log a storage failure, with the exception being handled, and pass it on
    to the engine's *logger_cb* (the GUI's log panel) when there is one."""
    logger.warning(message, *args, exc_info=True)
    if logger_cb is not None:
        error = sys.exc_info()[1]
        logger_cb("warning", f"{message % args}: {type(error).__name__}: {error}")


def _stands_in(store: ResultStore, key: str, *, is_terminal: bool) -> bool:
    """Whether *store*'s row for *key* may replace running a node that keeps
    its outputs but has none stored.

    Only a row marked :data:`STATUS_OUTPUTS_SKIPPED` may, and only for a
    terminal node: a node with consumers has to produce values for them.
    """
    if not is_terminal or not isinstance(store, CheckpointStore):
        return False
    row = store.record(key)
    return row is not None and row.get("status") == STATUS_OUTPUTS_SKIPPED


def would_restore(
    node,
    store: ResultStore,
    key: str | None,
    *,
    is_terminal: bool,
    store_all: bool = False,
) -> bool:
    """Whether :func:`run_cached` would restore *node* rather than run it.

    The same decision without loading anything, for trimming the nodes whose
    only consumers will be restored.  A failure counts as "would not": the
    node then runs, and :func:`run_cached` warns about its failed lookup.
    """
    if key is None or not keeps_outputs(node, store_all):
        return False
    try:
        return store.exists(key) or _stands_in(store, key, is_terminal=is_terminal)
    except Exception:
        logger.debug("Could not check for a result of '%s'", node.label, exc_info=True)
        return False


def run_cached(
    node,
    store: ResultStore,
    execute: Callable[[], Any],
    *,
    is_terminal: bool,
    store_all: bool = False,
    record: bool = True,
    logger=None,
    keys: Keys | None = None,
    inputs: dict | None = None,
) -> bool:
    """Restore *node* from *store*, or run *execute* and save the result.

    The node's key, from the run's *keys* (a fresh
    :class:`~aiflow.core.identity.Keys` without), with *inputs* in place of
    those ports' values (:meth:`~aiflow.core.identity.Keys.of`), is taken
    once, before it runs, and pinned on ``node._pre_exec_hash`` (an executor's cache uses it
    too).  A node that keeps its outputs (its ``store`` input, or
    *store_all*) is restored from the store when the store has them, or
    skipped when :func:`would_restore` says a row stands in for it.
    Otherwise *execute* runs.  Afterwards, unless *record* is ``False``
    (``Workflow.storage_enabled``), the node is saved: with its outputs if it
    keeps them, else only as a record, which stores without records ignore.

    A failed lookup is a miss and a failed save keeps the result; both log a
    warning.  Exceptions from *execute* propagate, and nothing is saved.

    Returns:
        ``True`` when the node was restored or skipped instead of executed.
    """
    save = start_cached(
        node,
        store,
        is_terminal=is_terminal,
        store_all=store_all,
        record=record,
        logger=logger,
        keys=keys,
        inputs=inputs,
    )
    if save is None:
        return True
    execute()
    save()
    return False


def start_cached(
    node,
    store: ResultStore,
    *,
    is_terminal: bool,
    store_all: bool = False,
    record: bool = True,
    logger=None,
    keys: Keys | None = None,
    inputs: dict | None = None,
) -> Callable[[], None] | None:
    """:func:`run_cached` up to the point where the node would execute.

    Pins the key and restores *node* when the store has its result.  For an
    engine that executes several nodes at once: it starts each of them, runs
    those this did not restore, then calls what this returned for each.

    Returns:
        ``None`` when the node was restored or skipped; otherwise a function
        that saves the node once it has run.
    """
    if not is_deterministic(node):
        # Always runs, and is not stored: what it returns keys what is
        # downstream of it.
        node._pre_exec_hash = None
        return lambda: (keys or Keys()).record_outputs(node)
    stores = keeps_outputs(node, store_all)
    records = record and isinstance(store, CheckpointStore)
    key = None
    if stores or records or _has_executor(node):
        try:
            key = (keys or Keys()).of(node, inputs)
        except Exception:
            if stores or records:
                _warn(logger, "Could not compute the storage key of '%s'", node.label)
    node._pre_exec_hash = key

    if stores and key is not None:
        try:
            hit = store.lookup(key)
            if hit is None:
                restored = _stands_in(store, key, is_terminal=is_terminal)
            else:
                for label, value in hit.outputs.items():
                    node.outputs[label]._value = value
                restored = True
        except Exception:
            _warn(logger, "Could not restore the stored result of '%s'", node.label)
            restored = False
        if restored:
            return None

    def save() -> None:
        if record and key is not None and (stores or records):
            try:
                store.save(node, key, outputs=stores, is_terminal=is_terminal)
            except Exception:
                _warn(logger, "Could not store the result of '%s'", node.label)

    return save


def _has_executor(node) -> bool:
    return bool(getattr(node.inputs.ports.get("executor"), "connected", False))
