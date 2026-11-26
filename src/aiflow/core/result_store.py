"""Where a run's results are kept: the store interfaces and core's file store.

A :class:`ResultStore` maps a node's key (:func:`aiflow.core.get_hash`, taken
before the node runs) to its stored outputs.  :class:`FileStore` keeps them in
``<path>/<key>.hdf5``.  A :class:`CheckpointStore` also keeps rows that describe
runs, which queue check-pointing needs; ``aiflow.database``'s
``PostgreSQLInstanceDatabase`` is one.
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

from aiflow.core.settings import storage_paths
from aiflow.core.storage.outputs import load_outputs, store_node_outputs

if TYPE_CHECKING:
    from aiflow.core.node import Node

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
        self._path = None if path is None else Path(path).expanduser()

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
