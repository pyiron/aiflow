"""
Unit tests for the PostgreSQLInstanceDatabase singleton and inactivity-timer
behaviour.  These tests use SQLite in-memory databases via a fake connection
string so no real PostgreSQL server is required.
"""

import sys
import threading
import time

import pytest

from pyiron_database.instance_database.PostgreSQLInstanceDatabase import (
    PostgreSQLInstanceDatabase,
)

# The package re-exports the class under the module's own name, so reach the
# module through sys.modules rather than an import alias that would bind the
# class instead.
pg_module = sys.modules[PostgreSQLInstanceDatabase.__module__]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

SQLITE_URL = "sqlite:///:memory:"
ALT_TABLE = "alt_nodes"


def _make(table_name="nodes", timeout=0):
    """Create a fresh instance, bypassing any cached singleton."""
    db = PostgreSQLInstanceDatabase.__new__(
        PostgreSQLInstanceDatabase, SQLITE_URL, table_name
    )
    db._initialized = False
    key = (SQLITE_URL, table_name)
    with PostgreSQLInstanceDatabase._lock:
        PostgreSQLInstanceDatabase._instances[key] = db
    PostgreSQLInstanceDatabase.__init__(
        db, SQLITE_URL, table_name, inactivity_timeout=timeout
    )
    return db


@pytest.fixture(autouse=True)
def clean_registry():
    """Ensure the singleton registry is empty before and after each test."""
    PostgreSQLInstanceDatabase._instances.clear()
    yield
    # Cancel any running timers to avoid inter-test interference
    for inst in list(PostgreSQLInstanceDatabase._instances.values()):
        if inst._timer is not None:
            inst._timer.cancel()
    PostgreSQLInstanceDatabase._instances.clear()


# ---------------------------------------------------------------------------
# Singleton behaviour
# ---------------------------------------------------------------------------


def test_same_args_returns_same_instance():
    db1 = PostgreSQLInstanceDatabase(SQLITE_URL, inactivity_timeout=0)
    db2 = PostgreSQLInstanceDatabase(SQLITE_URL, inactivity_timeout=0)
    assert db1 is db2


def test_different_table_returns_different_instance():
    db1 = PostgreSQLInstanceDatabase(SQLITE_URL, table_name="nodes", inactivity_timeout=0)
    db2 = PostgreSQLInstanceDatabase(SQLITE_URL, table_name=ALT_TABLE, inactivity_timeout=0)
    assert db1 is not db2


def test_close_removes_from_registry():
    db = PostgreSQLInstanceDatabase(SQLITE_URL, inactivity_timeout=0)
    key = (SQLITE_URL, "nodes")
    assert key in PostgreSQLInstanceDatabase._instances
    db.close()
    assert key not in PostgreSQLInstanceDatabase._instances


def test_fresh_instance_after_close():
    db1 = PostgreSQLInstanceDatabase(SQLITE_URL, inactivity_timeout=0)
    db1.close()
    db2 = PostgreSQLInstanceDatabase(SQLITE_URL, inactivity_timeout=0)
    assert db1 is not db2


# ---------------------------------------------------------------------------
# Inactivity timer
# ---------------------------------------------------------------------------


def test_timer_is_none_when_timeout_is_zero():
    db = PostgreSQLInstanceDatabase(SQLITE_URL, inactivity_timeout=0)
    assert db._timer is None


def test_timer_starts_when_timeout_positive():
    db = PostgreSQLInstanceDatabase(SQLITE_URL, inactivity_timeout=60)
    assert db._timer is not None
    assert db._timer.is_alive()
    db._timer.cancel()


def test_inactivity_disposes_engine(monkeypatch):
    disposed = []
    db = PostgreSQLInstanceDatabase(SQLITE_URL, inactivity_timeout=0)

    monkeypatch.setattr(db.engine, "dispose", lambda: disposed.append(True))
    db._on_idle()

    assert disposed == [True]


def test_timer_fires_and_disposes(monkeypatch):
    disposed = threading.Event()
    db = PostgreSQLInstanceDatabase(SQLITE_URL, inactivity_timeout=0)
    monkeypatch.setattr(db.engine, "dispose", lambda: disposed.set())

    db._inactivity_timeout = 0.05
    db._reset_timer()

    assert disposed.wait(timeout=2), "engine.dispose() was not called by the timer"


def test_reset_timer_cancels_previous():
    db = PostgreSQLInstanceDatabase(SQLITE_URL, inactivity_timeout=60)
    first_timer = db._timer
    db._reset_timer()
    first_timer.join(timeout=1.0)  # wait for cancel to take effect before asserting
    assert not first_timer.is_alive()
    db._timer.cancel()


# ---------------------------------------------------------------------------
# Schema management
#
# init() must send DDL only when the table really is missing something.
# PostgreSQL checks ALTER TABLE ownership *before* the IF NOT EXISTS clause can
# make the statement a no-op, so an unconditional migration locks a user with
# full CRUD rights but no ownership out of a shared table.
#
# The real schema uses JSONB, which no SQLite dialect can compile, so the live
# engine below hosts a cut-down table and the statement shapes are asserted
# against a recording connection instead.
# ---------------------------------------------------------------------------


class _FakeInspector:
    def __init__(self, columns):
        self._columns = columns

    def has_table(self, name):
        return self._columns is not None

    def get_columns(self, name):
        return [{"name": c} for c in self._columns]


class _RecordingConnection:
    """Captures DDL instead of asking SQLite to parse PostgreSQL syntax."""

    def __init__(self, log):
        self.log = log

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def execute(self, statement):
        self.log.append(str(statement))

    def commit(self):
        pass


def _record_ddl(db, monkeypatch, present_columns):
    """Run ``db.init()`` against *present_columns* and return the DDL it sent."""
    log = []
    monkeypatch.setattr(
        pg_module, "inspect", lambda engine: _FakeInspector(present_columns)
    )
    monkeypatch.setattr(db.engine, "connect", lambda: _RecordingConnection(log))
    db.init()
    return log


def test_a_complete_table_is_left_alone(monkeypatch):
    """The shared-table case — no ALTER, so no ownership check to fail."""
    db = _make()
    every_column = [c.name for c in db.table.columns]
    assert _record_ddl(db, monkeypatch, every_column) == []


def test_only_the_missing_column_is_added(monkeypatch):
    db = _make()
    present = [c.name for c in db.table.columns if c.name != "is_terminal"]
    statements = _record_ddl(db, monkeypatch, present)

    assert len(statements) == 1
    assert statements[0].startswith('ALTER TABLE "nodes" ADD COLUMN IF NOT EXISTS')
    assert '"is_terminal"' in statements[0]
    # The column's scalar default travels with it; an existing row must not be
    # left with NULL where the code expects a boolean.
    assert "DEFAULT False" in statements[0]


def test_an_absent_table_is_created_rather_than_altered(monkeypatch):
    created = []
    db = _make()
    monkeypatch.setattr(db.metadata, "create_all", lambda engine: created.append(engine))
    assert _record_ddl(db, monkeypatch, None) == []
    assert created == [db.engine]


def test_init_creates_and_is_idempotent_on_a_live_engine():
    """End-to-end against real SQLite, with a JSONB-free schema."""
    import sqlalchemy as sa

    db = _make(table_name="plain_nodes")
    db.metadata = sa.MetaData()
    db.table = sa.Table(
        "plain_nodes",
        db.metadata,
        sa.Column("hash", sa.String, primary_key=True),
        sa.Column("qualname", sa.String, nullable=True),
    )

    db.init()
    assert sa.inspect(db.engine).has_table("plain_nodes")
    assert db.missing_columns() == []

    db.init()  # a second connect must not try to migrate anything
    assert db.migration_statements() == []
