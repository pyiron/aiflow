"""Trimming agrees with restoring over PostgreSQL's rows.

``core/test_trim_to_needed.py`` states the rules and runs them on an in-memory
check-point store; here, the same tests run on ``PostgreSQLInstanceDatabase``
over SQLite (skipped without SQLAlchemy).
"""

import pytest

from tests.unit.core.test_trim_to_needed import *  # noqa: F403


@pytest.fixture
def database():
    pytest.importorskip("sqlalchemy")
    import pathlib

    from aiflow.database import PostgreSQLInstanceDatabase

    db = PostgreSQLInstanceDatabase(f"sqlite:///{pathlib.Path.home() / 'trim.sqlite'}")
    db.init()
    yield db
    db.close()


@pytest.fixture
def edit_row(database):
    def edit(db, key, **columns):
        db.update(key, **columns)

    return edit
