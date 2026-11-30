"""The result-store contract, run on the database's stores.

The rules are in ``contracts/result_store.py``; ``tests/unit/core`` runs them
on core's stores.  Here: ``PostgreSQLInstanceDatabase`` on SQLite (skipped
without SQLAlchemy) and ``MemoryDB``, which keeps its rows in a dict.
"""

import pathlib

import pytest

from contracts.result_store import *  # noqa: F403
from contracts.result_store import Case
from fixtures.memory_db import MemoryDB


def _postgres(home):
    pytest.importorskip("sqlalchemy")
    from aiflow.database import PostgreSQLInstanceDatabase

    db = PostgreSQLInstanceDatabase(f"sqlite:///{home / 'x.sqlite'}")
    db.init()
    return Case(db, lambda: pathlib.Path(db.storage_path))


def _memory_db(home):
    db = MemoryDB(home / "memory")
    return Case(db, lambda: home / "memory")


STORES = {"PostgreSQL on SQLite": _postgres, "MemoryDB": _memory_db}
CHECKPOINT_STORES = list(STORES)


def test_a_second_finished_write_does_not_overwrite():
    """``create()`` is first-write-wins: unlike a check-point row, a finished
    row is not replaced by another write of the same node."""
    from aiflow.core import get_hash
    from fixtures.nodes import Add

    db = MemoryDB()
    node = Add(x=6.0, y=7.0)
    key = get_hash(node)

    db.save(node, key, outputs=False)
    db.save(node, key, outputs=False)

    assert [w[0] for w in db.writes] == ["create", "create"]
    assert key in db.rows
