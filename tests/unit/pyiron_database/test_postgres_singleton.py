"""
Unit tests for the PostgreSQLInstanceDatabase singleton and inactivity-timer
behaviour.  These tests use SQLite in-memory databases via a fake connection
string so no real PostgreSQL server is required.
"""

import threading
import time

import pytest

from pyiron_database.instance_database.PostgreSQLInstanceDatabase import (
    PostgreSQLInstanceDatabase,
)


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
