from __future__ import annotations

import pathlib

try:
    from sqlalchemy import (
        Column,
        DateTime,
        Float,
        MetaData,
        String,
        Table,
        Text,
        create_engine,
    )
    from sqlalchemy.dialects.postgresql import JSONB, insert

    FAILED_IMPORT = None
except ImportError as err:
    FAILED_IMPORT = err.name


from .InstanceDatabase import InstanceDatabase


class PostgreSQLInstanceDatabase(InstanceDatabase):
    def __init__(
        self,
        connection_string: str,
        table_name: str = "nodes",
        storage_path: str | None = None,
        echo: bool = False
    ) -> None:
        if FAILED_IMPORT is not None:
            raise ImportError(
                f"{type(self)} requires '{FAILED_IMPORT}' to be installed."
            )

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
        )

        self.engine = create_engine(connection_string, echo=echo)

        # Set up storage path for HDF5 files
        # Import here to avoid circular dependency
        try:
            from core.config import paths as _cfg_paths
            base_storage = _cfg_paths.DATA_STORAGE
        except ImportError:
            base_storage = pathlib.Path.home() / "pyiron_core_data" / ".storage"
        
        base_storage = pathlib.Path(base_storage)
        
        # Determine storage subdirectory
        if storage_path is None:
            # Default: use table name as subdirectory
            storage_subdir = table_name
        else:
            # Use provided storage path
            storage_subdir = storage_path
        
        self.storage_path = base_storage / storage_subdir
        # Create the storage directory
        self.storage_path.mkdir(parents=True, exist_ok=True)

    def init(self) -> None:
        self.metadata.create_all(self.engine)
        # Add columns introduced after the initial schema without dropping
        # existing data.  `ADD COLUMN IF NOT EXISTS` is idempotent.
        with self.engine.connect() as conn:
            conn.execute(
                __import__("sqlalchemy").text(
                    f'ALTER TABLE "{self.table.name}" '
                    f"ADD COLUMN IF NOT EXISTS definition TEXT"
                )
            )
            conn.commit()

    def cleanup_storage(self) -> None:
        """Remove all HDF5 files in the storage directory.
        
        This method deletes all .hdf5 files in the storage directory
        associated with this database instance. It does not delete
        the directory itself, only the files within it.
        
        Note:
            This is separate from drop() to give users explicit control
            over when to delete the stored files.
        """
        if not self.storage_path.exists():
            return
        
        # Remove all .hdf5 files
        for hdf5_file in self.storage_path.glob("*.hdf5"):
            hdf5_file.unlink()

    def drop(self) -> None:
        self.metadata.drop_all(self.engine)

    def create(
        self,
        node: InstanceDatabase.NodeData,
    ) -> str:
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
                )
                .on_conflict_do_nothing()
            )
            result = connection.execute(stmt)
            connection.commit()
            return result.inserted_primary_key[0]

    def read(self, hash: str) -> InstanceDatabase.NodeData | None:
        with self.engine.connect() as connection:
            stmt = self.table.select().where(self.table.c.hash == hash)
            result = connection.execute(stmt).first()
            return None if result is None else self.NodeData(**result._mapping)

    def update(self, hash: str, **kwargs) -> None:
        with self.engine.connect() as connection:
            stmt = self.table.update().where(self.table.c.hash == hash).values(**kwargs)
            connection.execute(stmt)
            connection.commit()

    def delete(self, hash: str) -> None:
        with self.engine.connect() as connection:
            stmt = self.table.delete().where(self.table.c.hash == hash)
            connection.execute(stmt)
            connection.commit()
