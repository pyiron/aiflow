"""A result is stored where it is later restored from, on the database's store.

The rule, its entry points and the directory configurations are those of
``core/test_storage_path_default.py``, which runs them on directories and an
in-memory check-point store; here, on ``PostgreSQLInstanceDatabase`` over
SQLite (skipped without SQLAlchemy).
"""

import pytest

from aiflow.core import FileStore
from aiflow.core.settings import save_section, storage_paths
from tests.unit.core.test_storage_path_default import (  # noqa: F401 - collected here
    Storage,
    pytest_generate_tests,
    storage,
    test_a_result_is_restored_from_where_it_was_stored,
)


def _database(home):
    pytest.importorskip("sqlalchemy")
    from aiflow.database import PostgreSQLInstanceDatabase

    db = PostgreSQLInstanceDatabase(f"sqlite:///{home / 'x.sqlite'}")
    db.init()
    return db


def _db(home):
    db = _database(home)
    return Storage({"store": db}, {}, db=db)


def _at_run_over_db(home):
    directory = home / "at_run"
    db = _database(home)
    result = Storage({"store": db}, {"store": FileStore(directory)}, directory)
    result.overridden = db
    return result


def _db_at_run(home):
    db = _database(home)
    return Storage({"store": FileStore(home / "at_construction")}, {"store": db}, db=db)


STORAGES = {
    "PostgreSQL on SQLite": _db,
    "run(store=FileStore) over PostgreSQL": _at_run_over_db,
    "run(store=PostgreSQL) over FileStore": _db_at_run,
}


@pytest.mark.parametrize(
    "storage_path, subdirectory",
    [(None, "{table}"), ("custom", "custom")],
    ids=["table-name", "relative-storage-path"],
)
def test_a_database_stores_under_the_data_directory_configured_when_it_is_created(
    storage_path, subdirectory, configured_storage_root, tmp_path
):
    pytest.importorskip("sqlalchemy")
    from aiflow.database import PostgreSQLInstanceDatabase

    def create(table):
        # Creating it loads the driver without connecting: no server needed.
        db = PostgreSQLInstanceDatabase(
            "postgresql://me:secret@db/aiflow",
            table_name=table,
            storage_path=storage_path,
        )
        created.append(db)
        return db.storage_path

    created = []
    try:
        first = create("first")
        save_section("core", {"root": str(tmp_path / "second_root")})
        second = create("second")
    finally:
        for db in created:
            db.close()

    assert first == configured_storage_root.data / subdirectory.format(table="first")
    assert second == storage_paths().data / subdirectory.format(table="second")
    assert not first.exists() and not second.exists(), (
        "created before anything was written into it"
    )
