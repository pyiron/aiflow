from __future__ import annotations

import pathlib
import threading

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


from .InstanceDatabase import InstanceDatabase


class PostgreSQLInstanceDatabase(InstanceDatabase):
    """PostgreSQL-backed instance database with per-connection-string singleton
    and automatic connection-pool release on inactivity.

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

        self.metadata = MetaData()
        self.table = Table(
            table_name,
            self.metadata,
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
            Column("definition", Text, nullable=True),  # JSON of GroupNode.__getstate__()
            Column("is_terminal", Boolean, nullable=True, default=False),
        )

        self.engine = create_engine(connection_string, echo=echo)

        # Set up storage path for HDF5 files
        try:
            from core.config import paths as _cfg_paths
            base_storage = _cfg_paths.DATA_STORAGE
        except ImportError:
            base_storage = pathlib.Path.home() / "pyiron_core_data" / ".storage"

        base_storage = pathlib.Path(base_storage)

        storage_subdir = storage_path if storage_path is not None else table_name
        self.storage_path = base_storage / storage_subdir
        self.storage_path.mkdir(parents=True, exist_ok=True)

        self._initialized = True
        self._reset_timer()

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
        """
        self._reset_timer()

        if not inspect(self.engine).has_table(self.table.name):
            # A freshly created table carries every column in the definition,
            # so there is nothing left to migrate.
            self.metadata.create_all(self.engine)
            return

        for statement in self.migration_statements():
            with self.engine.connect() as conn:
                conn.execute(text(statement))
                conn.commit()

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
        statements = []
        for column in self.missing_columns():
            clause = (
                f'ADD COLUMN IF NOT EXISTS "{column.name}" '
                f"{column.type.compile(self.engine.dialect)}"
            )
            if column.default is not None and column.default.is_scalar:
                clause += f" DEFAULT {column.default.arg!r}"
            statements.append(f'ALTER TABLE "{self.table.name}" {clause}')
        return statements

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
        node: InstanceDatabase.NodeData,
    ) -> str:
        self._reset_timer()
        with self.engine.connect() as connection:
            stmt = (
                insert(self.table)
                .values(
                    hash=node.hash,
                    qualname=node.qualname,
                    module=node.module,
                    version=node.version,
                    connected_inputs=node.connected_inputs,
                    inputs=node.inputs,
                    outputs=node.outputs,
                    output_path=node.output_path,
                    master_hash=node.master_hash,
                    start_time=node.start_time,
                    cpu_time=node.cpu_time,
                    executor=node.executor,
                    user=node.user,
                    definition=node.definition,
                    is_terminal=node.is_terminal,
                )
                .on_conflict_do_nothing()
            )
            result = connection.execute(stmt)
            connection.commit()
            pk = result.inserted_primary_key
            return pk[0] if pk is not None else node.hash

    def read(self, hash: str) -> InstanceDatabase.NodeData | None:
        self._reset_timer()
        with self.engine.connect() as connection:
            stmt = self.table.select().where(self.table.c.hash == hash)
            result = connection.execute(stmt).first()
            return None if result is None else self.NodeData(**result._mapping)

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
