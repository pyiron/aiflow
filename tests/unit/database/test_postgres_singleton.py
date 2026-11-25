"""
Unit tests for the PostgreSQLInstanceDatabase singleton and inactivity-timer
behaviour.  These tests use SQLite in-memory databases via a fake connection
string so no real PostgreSQL server is required.
"""

import sys
import threading

import pytest

# The SQLite stand-in goes through SQLAlchemy, which the database extra installs.
pytest.importorskip("sqlalchemy")

from aiflow.database.instance_database.PostgreSQLInstanceDatabase import (  # noqa: E402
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
    db1 = PostgreSQLInstanceDatabase(
        SQLITE_URL, table_name="nodes", inactivity_timeout=0
    )
    db2 = PostgreSQLInstanceDatabase(
        SQLITE_URL, table_name=ALT_TABLE, inactivity_timeout=0
    )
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
    monkeypatch.setattr(
        db.metadata, "create_all", lambda engine: created.append(engine)
    )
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


def test_the_status_column_is_migrated_onto_an_existing_table(monkeypatch):
    """A table written before check-pointing existed gets the column added.

    Recovery depends on being able to tell a row written *before* a node ran
    from one written after it, and existing production tables (test_nodes_cmmc)
    predate the distinction.  No hand-run DDL should be needed.
    """
    db = _make()
    present = [c.name for c in db.table.columns if c.name != "status"]
    statements = _record_ddl(db, monkeypatch, present)

    assert len(statements) == 1
    assert '"status"' in statements[0]
    # No DEFAULT: NULL is the marker for "finished", which is exactly what every
    # row already in such a table means.
    assert "DEFAULT" not in statements[0]


# ---------------------------------------------------------------------------
# A migration the server refuses
#
# The status column arrived after tables like test_nodes_cmmc were created, and
# those tables are owned by an admin role.  Everyone else can read and write
# them but cannot ALTER them, and cannot fix that themselves.  Refusing to
# connect would take the database away from every such user over one optional
# column, so the class drops it and talks to the older schema instead.
# ---------------------------------------------------------------------------


class _RefusingConnection(_RecordingConnection):
    """A server that will not let this role add *refuse* columns."""

    def __init__(self, log, refuse):
        super().__init__(log)
        self.refuse = refuse

    def execute(self, statement):
        super().execute(statement)
        if any(f'"{name}"' in str(statement) for name in self.refuse):
            exc = Exception(
                "(psycopg.errors.InsufficientPrivilege) must be owner of table"
            )
            exc.orig = type("Orig", (), {"sqlstate": "42501"})()
            raise exc


def _refuse_ddl(db, monkeypatch, present_columns, refuse):
    log = []
    monkeypatch.setattr(
        pg_module, "inspect", lambda engine: _FakeInspector(present_columns)
    )
    monkeypatch.setattr(db.engine, "connect", lambda: _RefusingConnection(log, refuse))
    db.init()
    return log


def test_a_refused_optional_column_is_dropped_rather_than_fatal(monkeypatch):
    db = _make()
    present = [c.name for c in db.table.columns if c.name != "status"]

    _refuse_ddl(db, monkeypatch, present, refuse={"status"})  # must not raise

    assert not db.has_column("status")
    assert "status" not in db.table.c
    # Everything else still there: the database is usable, just older.
    assert "output_path" in db.table.c


def test_a_refused_required_column_is_still_an_error(monkeypatch):
    """Only columns the code can work without are worth degrading for."""
    db = _make()
    present = [c.name for c in db.table.columns if c.name != "is_terminal"]

    with pytest.raises(Exception, match="must be owner"):
        _refuse_ddl(db, monkeypatch, present, refuse={"is_terminal"})


def test_the_privilege_error_is_recognised_by_sqlstate():
    """Not every driver puts "must be owner" in the message."""
    exc = Exception("some opaque wrapper text")
    exc.orig = type("Orig", (), {"sqlstate": "42501"})()
    assert pg_module._is_privilege_error(exc)
    assert not pg_module._is_privilege_error(ValueError("table does not exist"))


def test_a_degraded_insert_does_not_name_the_missing_column():
    """``create()`` names its columns explicitly.

    Leaving ``status`` in that list once the definition has dropped it turns
    every single write into "Unconsumed column names: status" — the degraded
    mode would connect and then fail on first use.
    """
    from sqlalchemy.dialects import postgresql

    from aiflow.database.instance_database.InstanceDatabase import InstanceDatabase

    db = _make(table_name="old_nodes")
    db._build_table("old_nodes", exclude=frozenset({"status"}))

    captured = {}

    class _Capture(_RecordingConnection):
        def execute(self, statement):
            captured["sql"] = str(statement.compile(dialect=postgresql.dialect()))

            class _Result:
                inserted_primary_key = ("h1",)

            return _Result()

    db.engine.connect = lambda: _Capture([])
    node = InstanceDatabase.NodeData(
        hash="h1",
        qualname="Q",
        module="m",
        version="1",
        connected_inputs=None,
        inputs=None,
        outputs=None,
        output_path=None,
    )
    assert db.create(node) == "h1"
    assert "status" not in captured["sql"]
    assert "qualname" in captured["sql"]


def test_a_row_without_a_status_reads_back_as_finished():
    """Backwards compatibility for every row written before this column."""
    import sqlalchemy as sa

    db = _make(table_name="status_nodes")
    db.metadata = sa.MetaData()
    # The real schema minus the JSONB columns, which SQLite has no type for.
    db.table = sa.Table(
        "status_nodes",
        db.metadata,
        sa.Column("hash", sa.String, primary_key=True),
        sa.Column("qualname", sa.String, nullable=True),
        sa.Column("module", sa.String, nullable=True),
        sa.Column("version", sa.String, nullable=True),
        sa.Column("connected_inputs", sa.String, nullable=True),
        sa.Column("inputs", sa.String, nullable=True),
        sa.Column("outputs", sa.String, nullable=True),
        sa.Column("output_path", sa.String, nullable=True),
        sa.Column("status", sa.String, nullable=True),
    )
    db.init()

    with db.engine.connect() as conn:
        conn.execute(db.table.insert().values(hash="old", qualname="Legacy"))
        conn.commit()

    row = db.read("old")
    assert row.status is None
