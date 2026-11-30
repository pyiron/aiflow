"""A :class:`~aiflow.core.CheckpointStore` whose rows live in a dict.

It implements the protocol and nothing else, so core's tests of check-pointing
and queue recovery need no ``aiflow.database``.  Outputs go to
``<storage_path>/<key>.hdf5`` through :class:`~aiflow.core.FileStore`; the rows
are :class:`Row`\\ s in :attr:`MemoryStore.rows`, by key.  What it must agree
with ``PostgreSQLInstanceDatabase`` on is what the contract suite
``contracts/result_store.py`` checks, and it is run on both.
"""

import dataclasses
import warnings
from typing import Any

from aiflow.core import FileStore, get_hash
from aiflow.core.result_store import (
    STATUS_INCOMPLETE,
    STATUS_OUTPUTS_SKIPPED,
    STATUS_PENDING,
    STATUS_SUBMITTED,
    Hit,
)
from aiflow.core.storage.outputs import StorageSkippedWarning

_PLAIN = (bool, int, float, str, type(None))


@dataclasses.dataclass
class Row:
    """What a check-point store keeps about a node."""

    hash: str
    qualname: str
    status: str | None = None
    output_path: str | None = None
    is_terminal: bool = False
    #: The key of the node that provides the executor.
    executor: str | None = None
    #: The key of the sweep a cell belongs to.
    master_hash: str | None = None
    #: The plain input values; a connected input is ``"<key>@<port>"``.
    inputs: dict[str, Any] = dataclasses.field(default_factory=dict)


class MemoryStore:
    """A check-point store in memory; ``storage_path=None`` is the configured
    data directory, as for :class:`~aiflow.core.FileStore`."""

    def __init__(self, storage_path=None):
        self._files = FileStore(storage_path)
        self.rows: dict[str, Row] = {}

    @property
    def storage_path(self):
        return self._files.path

    def _result_file(self, key: str):
        row = self.rows.get(key)
        if row is None or row.status in STATUS_INCOMPLETE or row.output_path is None:
            return None
        return self._files.path / f"{key}.hdf5"

    def lookup(self, key: str) -> Hit | None:
        return None if self._result_file(key) is None else self._files.lookup(key)

    def exists(self, key: str) -> bool:
        path = self._result_file(key)
        return path is not None and path.exists()

    def save(self, node, key: str, *, outputs: bool, is_terminal: bool = False):
        path, status = None, None
        if outputs:
            try:
                self._files.save(node, key, outputs=True)
                path = str(self._files.path / f"{key}.hdf5")
            except StorageSkippedWarning as skipped:
                # Recorded without outputs, as the database does.
                warnings.warn(str(skipped), StorageSkippedWarning, stacklevel=2)
                status = STATUS_OUTPUTS_SKIPPED
        self._write(self._row(node, key, path, status=status, is_terminal=is_terminal))

    def mark_submitted(self, node, key: str, *, executor_hash=None):
        self._write(
            self._row(node, key, None, status=STATUS_SUBMITTED, executor=executor_hash)
        )
        for upstream in self._upstream(node):
            self._write(
                self._row(upstream, get_hash(upstream), None, status=STATUS_PENDING)
            )

    def record(self, key: str):
        row = self.rows.get(key)
        return None if row is None else dataclasses.asdict(row)

    # -- rows ---------------------------------------------------------------

    @staticmethod
    def _upstream(node, seen=None):
        """Every node *node*'s inputs are connected to, transitively."""
        seen = {} if seen is None else seen
        for port in node.inputs.ports.values():
            source = port.source()
            if source is not None and id(source[0]) not in seen:
                seen[id(source[0])] = source[0]
                MemoryStore._upstream(source[0], seen)
        return list(seen.values())

    @staticmethod
    def _row(node, key, output_path, *, status=None, executor=None, **fields):
        inputs = {}
        for label, port in node.inputs.ports.items():
            source = port.source()
            if source is not None:
                inputs[label] = f"{get_hash(source[0])}@{source[1]}"
            elif isinstance(port.value, _PLAIN):
                inputs[label] = port.value
        wired = node.inputs.ports.get("executor")
        if executor is None and wired is not None and wired.source() is not None:
            executor = get_hash(wired.source()[0])
        return Row(
            hash=key,
            qualname=type(node).__qualname__,
            status=status,
            output_path=output_path,
            executor=executor,
            master_hash=node.run_info.parent_hash,
            inputs=inputs,
            **fields,
        )

    def _write(self, row: Row) -> None:
        """First write wins, except over a row written before its node finished
        or one without outputs, which a write with outputs completes."""
        existing = self.rows.get(row.hash)
        if existing is not None and not (
            existing.status in STATUS_INCOMPLETE
            or (
                existing.output_path is None
                and (
                    row.output_path is not None or row.status == STATUS_OUTPUTS_SKIPPED
                )
            )
        ):
            return
        if (
            row.executor is None
            and getattr(existing, "status", None) == STATUS_SUBMITTED
        ):
            # A submitted row's link to its executor outlives its completion.
            row.executor = existing.executor
        self.rows[row.hash] = row
