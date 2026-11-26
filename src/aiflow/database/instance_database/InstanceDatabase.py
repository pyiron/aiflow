from __future__ import annotations

import abc
import dataclasses
import pathlib
from dataclasses import dataclass
from datetime import datetime

# Re-exported: the row statuses are defined with the store interfaces in core.
from aiflow.core.result_store import (  # noqa: F401
    STATUS_INCOMPLETE,
    STATUS_OUTPUTS_SKIPPED,
    STATUS_PENDING,
    STATUS_SUBMITTED,
    Hit,
)
from aiflow.core.storage.outputs import load_outputs


class InstanceDatabase(abc.ABC):
    @dataclass
    class NodeData:
        hash: str
        qualname: str
        module: str
        version: str
        connected_inputs: list[str]
        inputs: dict[str, str]
        outputs: list[str]
        output_path: str | None

        # add metadata for job execution
        master_hash: str | None = None
        start_time: datetime | None = None
        cpu_time: float | None = None  # in seconds
        executor: str | None = None  # server info including number of cores
        user: str | None = None
        # Full serialised structure for GroupNodes (JSON of __getstate__())
        definition: str | None = None
        # True when this node has no downstream consumers in the executed graph
        # (i.e. it is a leaf/sink node such as a plot or summary table).
        is_terminal: bool = False
        # Lifecycle marker.  ``SUBMITTED`` is written *before* a node blocks on
        # a cluster executor, so a kernel that dies during the wait still
        # leaves the node — and, recursively, its whole upstream graph, marked
        # ``PENDING`` — on record and therefore rebuildable.  ``None`` means
        # "finished", which is what every row written before this column
        # existed means too.
        status: str | None = None

    @abc.abstractmethod
    def init(self) -> None:
        """Initialize what this database backend needs.

        It is possible to call this function multiple times.
        If called multiple times it will skip the initialization.
        """
        pass

    @abc.abstractmethod
    def drop(self) -> None:
        """Drop anything related to this database backend.

        Can be called mutiple times.
        """
        pass

    @abc.abstractmethod
    def create(self, node: NodeData) -> str:
        """
        Create a new entry in the database.

        This method stores a new node in the database using the provided node data.

        Args:
            node (NodeData): The data of the node to be created in the database.

        Returns:
            str: The hash of the newly created node.
        """
        pass

    @abc.abstractmethod
    def read(self, hash: str) -> NodeData | None:
        """
        Read the node data from the database.

        Args:
            hash (str): The hash of the node to be read.

        Returns:
            NodeData | None: The node data if the node exists, otherwise None.
        """
        pass

    @abc.abstractmethod
    def update(self, hash: str, **kwargs) -> None:
        """
        Update a node in the database.

        This method updates the node with the given hash in the database using the
        provided key-value pairs.
        If a key is already present in the node and its value is different from the
        provided value, the value is updated.

        Args:
            hash (str): The hash of the node to be updated.
            **kwargs (Any): The key-value pairs to update the node with.
        """
        pass

    @abc.abstractmethod
    def delete(self, hash: str) -> None:
        """
        Delete the node with the given hash from the database.

        Args:
            hash (str): The hash of the node to be deleted.
        """
        pass

    # ------------------------------------------------------------------
    # CheckpointStore, on top of the rows (read / create)
    # ------------------------------------------------------------------

    def _result_file(self, key: str) -> pathlib.Path | None:
        """The file holding the outputs stored under *key*, if the row has one.

        ``None`` for a missing row, a row without outputs and a check-point
        row, which is written before its node finished.
        """
        row = self.read(key)
        if row is None or row.status in STATUS_INCOMPLETE or row.output_path is None:
            return None
        return pathlib.Path(row.output_path)

    def lookup(self, key: str) -> Hit | None:
        """The outputs the row for *key* points to; ``None`` when there are none.

        Raises when the file exists but cannot be read.
        """
        path = self._result_file(key)
        outputs = None if path is None else load_outputs(path)
        return None if outputs is None else Hit(outputs)

    def exists(self, key: str) -> bool:
        path = self._result_file(key)
        return path is not None and path.exists()

    def save(self, node, key: str, *, outputs: bool, is_terminal: bool = False) -> None:
        """Write the row for *node* under *key*.

        With ``outputs=True`` its outputs go into :attr:`storage_path`, its
        upstream nodes get rows too, and the row is checked to rebuild a node
        with the same hash.  With ``outputs=False`` only the node's own row is
        written, without outputs.
        """
        # Not at module level: .node imports this module.
        from .node import store_node_in_database

        if outputs:
            store_node_in_database(
                self,
                node,
                store_outputs=True,
                store_input_nodes_recursively=True,
                storage_path=self.storage_path,
                node_hash=key,
                verify_roundtrip=True,
                is_terminal=is_terminal,
                always_store_own_outputs=True,
            )
        else:
            store_node_in_database(self, node, node_hash=key, is_terminal=is_terminal)

    def record(self, key: str) -> dict | None:
        row = self.read(key)
        return None if row is None else dataclasses.asdict(row)

    def mark_submitted(
        self, node, key: str, *, executor_hash: str | None = None
    ) -> None:
        """Write a check-point: *node* submitted under *key*, its upstream pending.

        See :meth:`aiflow.core.CheckpointStore.mark_submitted`.  Defined here so
        that every backend keeps check-pointing until this class is replaced
        by the store protocols.
        """
        # Not at module level: .node imports this module.
        from .node import checkpoint_node_in_database

        checkpoint_node_in_database(self, node, key, executor_hash=executor_hash)

    def close(self) -> None:
        """Release database resources (connections, drivers, etc.).

        Subclasses should override this to perform backend-specific cleanup.
        The default implementation is a no-op so backends that manage
        connections internally (e.g. SQLAlchemy pooling) do not need to
        implement it.
        """
        pass
