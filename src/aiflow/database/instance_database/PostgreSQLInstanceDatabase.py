from __future__ import annotations

import dataclasses
import logging
import pathlib
import threading
from datetime import datetime

try:
    from sqlalchemy import (
        Boolean,
        Column,
        DateTime,
        Float,
        MetaData,
        String,
        Table,
        Text,
        create_engine,
        inspect,
        text,
    )
    from sqlalchemy.dialects.postgresql import JSONB, insert

    FAILED_IMPORT = None
except ImportError as err:
    FAILED_IMPORT = err.name

from aiflow.core.result_store import STATUS_INCOMPLETE, Hit
from aiflow.core.settings import storage_paths
from aiflow.core.storage.outputs import load_outputs

logger = logging.getLogger(__name__)


@dataclasses.dataclass
class NodeData:
    """One row of the table: a node's definition, run and where its outputs are."""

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


#: Columns the rest of the code is written to work without.  If the live table
#: lacks one of these and the server refuses to let us add it — a shared table
#: owned by somebody else — the database is used at the older schema level
#: rather than not at all.  Every other column is load-bearing, so a refused
#: migration for one of those is still raised.
OPTIONAL_COLUMNS = frozenset({"status"})

#: PostgreSQL's SQLSTATE for "permission denied" / "must be owner of table".
_INSUFFICIENT_PRIVILEGE = "42501"


def _is_privilege_error(exc: Exception) -> bool:
    """Whether *exc* is the server refusing DDL for lack of ownership."""
    orig = getattr(exc, "orig", None)
    if getattr(orig, "sqlstate", None) == _INSUFFICIENT_PRIVILEGE:
        return True
    # psycopg2 spells it pgcode; older wrappers expose neither.
    if getattr(orig, "pgcode", None) == _INSUFFICIENT_PRIVILEGE:
        return True
    lowered = str(exc).lower()
    return "must be owner" in lowered or "permission denied" in lowered


class PostgreSQLInstanceDatabase:
    """PostgreSQL-backed instance database with per-connection-string singleton
    and automatic connection-pool release on inactivity.

    It is a :class:`aiflow.core.CheckpointStore`: a node's outputs go into an
    HDF5 file under :attr:`storage_path`, and its row records the node's
    definition, run status and the file's ``output_path``.

    Only one engine (and thus one connection pool) is created per
    ``(connection_string, table_name)`` pair.  Subsequent calls with the same
    arguments return the existing instance, so multiple GUI widgets or
    workflow objects share a single pool instead of each opening their own.

    When no DB method is called for *inactivity_timeout* seconds the engine's
    connection pool is disposed (``engine.dispose()``), releasing all idle
    connections back to the OS.  The engine object remains valid; the next
    operation reopens connections transparently.  Pass ``inactivity_timeout=0``
    to disable the timer entirely.
    """

    #: The row type, as ``db.NodeData``.
    NodeData = NodeData

    _instances: dict = {}
    _lock: threading.Lock = threading.Lock()

    # ------------------------------------------------------------------
    # Singleton construction
    # ------------------------------------------------------------------

    def __new__(
        cls,
        connection_string: str,
        table_name: str = "nodes",
        storage_path: str | None = None,
        echo: bool = False,
        inactivity_timeout: float = 600,
    ):
        key = (connection_string, table_name)
        with cls._lock:
            if key not in cls._instances:
                instance = super().__new__(cls)
                instance._initialized = False
                cls._instances[key] = instance
            return cls._instances[key]

    def __init__(
        self,
        connection_string: str,
        table_name: str = "nodes",
        storage_path: str | None = None,
        echo: bool = False,
        inactivity_timeout: float = 600,
    ) -> None:
        if self._initialized:
            return

        if FAILED_IMPORT is not None:
            raise ImportError(
                f"{type(self)} requires '{FAILED_IMPORT}' to be installed."
            )

        self._key = (connection_string, table_name)
        self._inactivity_timeout = inactivity_timeout
        self._timer: threading.Timer | None = None

        self._build_table(table_name)

        self.engine = create_engine(connection_string, echo=echo)

        # Where the HDF5 files go; created by the first write into it.
        storage_subdir = storage_path if storage_path is not None else table_name
        self.storage_path = storage_paths().data / storage_subdir

        self._initialized = True
        self._reset_timer()

    # ------------------------------------------------------------------
    # Table definition
    # ------------------------------------------------------------------

    def _build_table(self, table_name: str, exclude: frozenset = frozenset()) -> None:
        """(Re)define :attr:`table`, leaving out the columns named in *exclude*.

        A ``Column`` belongs to exactly one ``Table``, and a ``MetaData`` holds
        only one table per name, so narrowing the definition means building both
        again.  Doing it this way keeps every query in the class derived from
        :attr:`table`: drop a column here and no ``SELECT`` or ``INSERT``
        mentions it, which is what lets the class talk to an older schema.
        """
        columns = [
            Column("hash", String, primary_key=True),
            Column("qualname", String, nullable=True),
            Column("module", String, nullable=True),
            Column("version", String, nullable=True),
            Column("connected_inputs", JSONB, nullable=True),
            Column("inputs", JSONB, nullable=True),
            Column("outputs", JSONB, nullable=True),
            Column("output_path", String, nullable=True),
            # add metadata for job execution
            Column("master_hash", String, nullable=True),
            Column("start_time", DateTime, nullable=True),
            Column("cpu_time", Float, nullable=True),  # in seconds
            Column(
                "executor", String, nullable=True
            ),  # server info including number of cores
            Column("user", String, nullable=True),
            Column(
                "definition", Text, nullable=True
            ),  # JSON of GroupNode.__getstate__()
            Column("is_terminal", Boolean, nullable=True, default=False),
            # NULL means "finished" — see aiflow.core.result_store.STATUS_SUBMITTED.
            # init() migrates this onto an existing table automatically.
            Column("status", String, nullable=True),
        ]
        self.metadata = MetaData()
        self.table = Table(
            table_name,
            self.metadata,
            *[c for c in columns if c.name not in exclude],
        )

    def has_column(self, name: str) -> bool:
        """Whether the live table offers *name*.

        ``False`` for an optional column that :meth:`init` could not add.
        Callers of a feature that needs one — check-pointing needs ``status`` —
        must ask before relying on it.
        """
        return name in self.table.c

    # ------------------------------------------------------------------
    # Inactivity timer
    # ------------------------------------------------------------------

    def _reset_timer(self) -> None:
        """Restart the inactivity countdown after each DB operation."""
        if self._inactivity_timeout <= 0:
            return
        if self._timer is not None:
            self._timer.cancel()
        self._timer = threading.Timer(self._inactivity_timeout, self._on_idle)
        self._timer.daemon = True
        self._timer.start()

    def _on_idle(self) -> None:
        """Dispose idle pool connections after the inactivity period."""
        self.engine.dispose()

    # ------------------------------------------------------------------
    # Explicit close
    # ------------------------------------------------------------------

    def close(self) -> None:
        """Release all pool connections and remove this instance from the registry.

        After calling this, constructing a new ``PostgreSQLInstanceDatabase``
        with the same arguments will create a fresh engine rather than
        returning this (now-closed) instance.
        """
        if self._timer is not None:
            self._timer.cancel()
            self._timer = None
        self.engine.dispose()
        with self.__class__._lock:
            self.__class__._instances.pop(self._key, None)
        self._initialized = False

    # ------------------------------------------------------------------
    # Schema management
    # ------------------------------------------------------------------

    def init(self) -> None:
        """Create the table, or add whatever columns an older one is missing.

        No DDL is sent when the table is already complete.  That matters for a
        shared table: PostgreSQL checks ``ALTER TABLE`` ownership *before* the
        ``IF NOT EXISTS`` clause can make the statement a no-op, so a user with
        full CRUD rights but no ownership would otherwise be refused with
        "must be owner of table ..." on every connect.

        When DDL *is* needed and the server refuses it, an
        :data:`OPTIONAL_COLUMNS` entry is dropped from the table definition and
        the connection goes ahead at the older schema level.  Losing
        check-pointing is a far smaller loss than losing the database, and a
        user of a shared table cannot fix the ownership themselves.
        """
        self._reset_timer()

        if not inspect(self.engine).has_table(self.table.name):
            # A freshly created table carries every column in the definition,
            # so there is nothing left to migrate.
            self.metadata.create_all(self.engine)
            return

        refused = set()
        for column in self.missing_columns():
            statement = self._migration_statement(column)
            try:
                with self.engine.connect() as conn:
                    conn.execute(text(statement))
                    conn.commit()
            except Exception as exc:
                if column.name not in OPTIONAL_COLUMNS or not _is_privilege_error(exc):
                    raise
                refused.add(column.name)

        if refused:
            logger.warning(
                "Table %r is missing %s and this role may not add %s; continuing "
                "without %s. Node check-pointing is off, so a run interrupted "
                "mid-submission will not be rebuildable from the database. "
                "The table's owner can enable it with: %s",
                self.table.name,
                ", ".join(sorted(refused)),
                "them" if len(refused) > 1 else "it",
                "them" if len(refused) > 1 else "it",
                " ".join(f"{s};" for s in self.migration_statements()),
            )
            self._build_table(self.table.name, exclude=frozenset(refused))

    def missing_columns(self) -> list:
        """The columns of the table definition absent from the live table.

        Derived from :attr:`table` rather than a hard-coded list, so a column
        added to the definition is migrated without a second edit here.
        """
        inspector = inspect(self.engine)
        if not inspector.has_table(self.table.name):
            return list(self.table.columns)
        present = {c["name"] for c in inspector.get_columns(self.table.name)}
        return [c for c in self.table.columns if c.name not in present]

    def migration_statements(self) -> list:
        """The ``ALTER TABLE`` statements that would bring the table up to date.

        Empty when the table already has every column — which is the whole
        point, see :meth:`init`.  Exposed separately so a caller refused the
        migration can show the user exactly what the table's owner must run.
        """
        return [self._migration_statement(c) for c in self.missing_columns()]

    def _migration_statement(self, column) -> str:
        """The ``ALTER TABLE`` that adds a single *column*."""
        clause = (
            f'ADD COLUMN IF NOT EXISTS "{column.name}" '
            f"{column.type.compile(self.engine.dialect)}"
        )
        if column.default is not None and column.default.is_scalar:
            clause += f" DEFAULT {column.default.arg!r}"
        return f'ALTER TABLE "{self.table.name}" {clause}'

    def cleanup_storage(self) -> None:
        """Remove all HDF5 files in the storage directory."""
        if not self.storage_path.exists():
            return
        for hdf5_file in self.storage_path.glob("*.hdf5"):
            hdf5_file.unlink()

    def drop(self) -> None:
        self._reset_timer()
        self.metadata.drop_all(self.engine)

    # ------------------------------------------------------------------
    # CRUD
    # ------------------------------------------------------------------

    def create(
        self,
        node: NodeData,
    ) -> str:
        self._reset_timer()
        values = {
            "hash": node.hash,
            "qualname": node.qualname,
            "module": node.module,
            "version": node.version,
            "connected_inputs": node.connected_inputs,
            "inputs": node.inputs,
            "outputs": node.outputs,
            "output_path": node.output_path,
            "master_hash": node.master_hash,
            "start_time": node.start_time,
            "cpu_time": node.cpu_time,
            "executor": node.executor,
            "user": node.user,
            "definition": node.definition,
            "is_terminal": node.is_terminal,
            "status": node.status,
        }
        # A column init() could not add is absent from the definition; naming it
        # here would raise "Unconsumed column names" on every write.
        values = {k: v for k, v in values.items() if k in self.table.c}
        with self.engine.connect() as connection:
            stmt = insert(self.table).values(**values).on_conflict_do_nothing()
            result = connection.execute(stmt)
            connection.commit()
            pk = result.inserted_primary_key
            return pk[0] if pk is not None else node.hash

    def read(self, hash: str) -> NodeData | None:
        self._reset_timer()
        with self.engine.connect() as connection:
            stmt = self.table.select().where(self.table.c.hash == hash)
            result = connection.execute(stmt).first()
            return None if result is None else NodeData(**result._mapping)

    def update(self, hash: str, **kwargs) -> None:
        self._reset_timer()
        with self.engine.connect() as connection:
            stmt = self.table.update().where(self.table.c.hash == hash).values(**kwargs)
            connection.execute(stmt)
            connection.commit()

    def delete(self, hash: str) -> None:
        self._reset_timer()
        with self.engine.connect() as connection:
            stmt = self.table.delete().where(self.table.c.hash == hash)
            connection.execute(stmt)
            connection.commit()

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

        See :meth:`aiflow.core.CheckpointStore.mark_submitted`.
        """
        # Not at module level: .node imports this module.
        from .node import checkpoint_node_in_database

        checkpoint_node_in_database(self, node, key, executor_hash=executor_hash)

    def check_output_paths(self) -> list[dict]:
        """Return one entry per row whose output_path is not NULL.

        Each entry is a dict with keys ``hash``, ``qualname``, ``output_path``,
        and ``exists`` (bool: whether the file is present on disk).
        """
        self._reset_timer()
        stmt = (
            self.table.select()
            .where(self.table.c.output_path.isnot(None))
            .with_only_columns(
                self.table.c.hash,
                self.table.c.qualname,
                self.table.c.output_path,
            )
        )
        results = []
        with self.engine.connect() as conn:
            for row in conn.execute(stmt):
                p = pathlib.Path(row.output_path)
                results.append(
                    {
                        "hash": row.hash,
                        "qualname": row.qualname,
                        "output_path": row.output_path,
                        "exists": p.exists(),
                    }
                )
        return results
