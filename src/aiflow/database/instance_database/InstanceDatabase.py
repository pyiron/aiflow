from __future__ import annotations

import abc
from dataclasses import dataclass
from datetime import datetime

# Re-exported: the row statuses are defined with the store interfaces in core.
from aiflow.core.result_store import (  # noqa: F401
    STATUS_INCOMPLETE,
    STATUS_PENDING,
    STATUS_SUBMITTED,
)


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
