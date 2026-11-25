"""The ``database`` section and the connection it describes.

* A saved section reads back as the settings it describes, whatever shape a
  hand-edited or older file left it in, and saving it keeps the other sections.
* ``connect_configured()`` opens what is configured, with the password the
  secret slot holds, and explains a failure in words a user can act on.

Which tier the password comes from is covered with every other secret in
``tests/unit/core/test_secrets.py``.  No PostgreSQL server is needed: the
``PostgreSQLInstanceDatabase`` constructor is replaced by a stand-in.
"""

from __future__ import annotations

import json
from unittest.mock import MagicMock
from urllib.parse import unquote, urlsplit

import pytest

from aiflow.core import secrets
from aiflow.core import settings as core_settings
from aiflow.database import settings

FULL = {
    "type": "postgresql",
    "host": "db.example.org",
    "port": 5433,
    "database": "pyiron",
    "user": "alice",
    "table_name": "nodes",
    "storage_path": "/tmp/store",
}

DISABLED = settings.DatabaseSettings()

#: (saved section, the settings it reads back as)
CORPUS = [
    pytest.param(FULL, settings.DatabaseSettings(**FULL), id="full"),
    pytest.param(
        {"type": "postgresql", "host": "h", "port": 1},
        settings.DatabaseSettings(type="postgresql", host="h", port=1),
        id="old-three-field-shape",
    ),
    pytest.param(
        {**FULL, "password": "x", "added_by_a_newer_version": 1},
        settings.DatabaseSettings(**FULL),
        id="unknown-keys",
    ),
    pytest.param(
        {**FULL, "type": "mysql"},
        settings.DatabaseSettings(**{**FULL, "type": "none"}),
        id="unknown-type",
    ),
    pytest.param(
        {**FULL, "type": ""},
        settings.DatabaseSettings(**{**FULL, "type": "none"}),
        id="empty-type",
    ),
    pytest.param(
        {**FULL, "port": "not a number"},
        settings.DatabaseSettings(**{**FULL, "port": 5432}),
        id="unparsable-port",
    ),
    pytest.param(
        {**FULL, "port": "5434"},
        settings.DatabaseSettings(**{**FULL, "port": 5434}),
        id="port-as-string",
    ),
    pytest.param(
        {**FULL, "port": None, "table_name": None, "storage_path": None},
        settings.DatabaseSettings(
            **{**FULL, "port": 5432, "table_name": "nodes", "storage_path": None}
        ),
        id="nulls",
    ),
    pytest.param({}, DISABLED, id="empty"),
    pytest.param(None, DISABLED, id="absent"),
]


@pytest.mark.parametrize("saved, expected", CORPUS)
def test_a_saved_database_section_reads_back_as_the_settings_it_describes(
    saved, expected
):
    if saved is not None:
        core_settings.save_section("database", saved)
    assert settings.load() == expected

    settings.save(settings.load())
    assert settings.load() == expected
    assert "password" not in json.dumps(core_settings.load_section("database"))


def test_saving_the_database_section_keeps_the_others():
    others = {
        "core": {"root": "~/somewhere"},
        "ai": {"openai_base_url": "https://example.org/v1"},
        "gui": {"debug": True},
        "secrets": {"openai/api_key": "sk-test"},
    }
    for name, values in others.items():
        core_settings.save_section(name, values)

    settings.save(settings.DatabaseSettings(**FULL))

    assert settings.load() == settings.DatabaseSettings(**FULL)
    for name, values in others.items():
        assert core_settings.load_section(name) == values


# ---------------------------------------------------------------------------
# connect_configured()
# ---------------------------------------------------------------------------


class _FakeDB:
    """Stand-in for ``PostgreSQLInstanceDatabase`` with a scriptable ``init``."""

    def __init__(self, init_error=None, pending=(), owner="pyiron_admin"):
        self._init_error = init_error
        self._pending = list(pending)
        self.urls = []
        self.engine = MagicMock()
        self.engine.connect.return_value.__enter__.return_value.execute.return_value.scalar.return_value = owner

    def __call__(self, url, **kwargs):
        """Act as the class: record what it is constructed with."""
        self.urls.append(url)
        self.kwargs = kwargs
        return self

    def init(self):
        if self._init_error is not None:
            raise self._init_error

    def migration_statements(self):
        return list(self._pending)


@pytest.fixture
def fake_db(monkeypatch):
    db = _FakeDB()
    monkeypatch.setattr("aiflow.database.PostgreSQLInstanceDatabase", db)
    return db


def _password(url: str) -> str | None:
    return unquote(urlsplit(url).password or "") or None


@pytest.mark.parametrize(
    "saved",
    [None, {}, {**FULL, "type": "none"}, {**FULL, "type": "mysql"}],
    ids=["no-file", "empty", "type-none", "unknown-type"],
)
def test_connect_configured_is_none_without_a_configured_database(saved, fake_db):
    if saved is not None:
        core_settings.save_section("database", saved)
    assert settings.connect_configured() is None
    assert fake_db.urls == []


def test_connect_configured_opens_the_configured_database(fake_db):
    configured = settings.DatabaseSettings(**{**FULL, "table_name": "shared"})
    settings.save(configured)
    secrets.store(configured.password_slot(), "p@ss/word")

    assert settings.connect_configured() is fake_db
    (url,) = fake_db.urls
    parts = urlsplit(url)
    assert (parts.username, parts.hostname, parts.port, parts.path) == (
        "alice",
        "db.example.org",
        5433,
        "/pyiron",
    )
    # Percent-encoded, so "@" and "/" in a password do not end up in the host.
    assert _password(url) == "p@ss/word"
    assert fake_db.kwargs == {"table_name": "shared", "storage_path": "/tmp/store"}


@pytest.mark.parametrize(
    "field, value",
    [("user", "bob"), ("host", "other.example.org"), ("port", 5434), ("database", "x")],
)
def test_a_password_belongs_to_one_connection(field, value, fake_db):
    stored_for = settings.DatabaseSettings(**FULL)
    secrets.store(stored_for.password_slot(), "for-the-other-database")
    settings.save(settings.DatabaseSettings(**{**FULL, field: value}))

    settings.connect_configured()

    assert _password(fake_db.urls[0]) is None


@pytest.mark.parametrize(
    "saved, message",
    [
        ({**FULL, "host": None}, "missing: host"),
        ({**FULL, "user": "", "database": ""}, "missing: database, user"),
    ],
    ids=["no-host", "no-user-and-database"],
)
def test_an_incomplete_configuration_is_refused_before_connecting(
    saved, message, fake_db
):
    core_settings.save_section("database", saved)
    with pytest.raises(settings.DatabaseConnectError, match=message):
        settings.connect_configured()
    assert fake_db.urls == []


def test_a_driver_failure_is_reported_by_its_first_line(monkeypatch):
    def unreachable(url, **kwargs):
        raise Exception(
            "password authentication failed for user alice\n"
            "connection to server at db.example.org, port 5433 failed"
        )

    monkeypatch.setattr("aiflow.database.PostgreSQLInstanceDatabase", unreachable)
    settings.save(settings.DatabaseSettings(**FULL))
    with pytest.raises(settings.DatabaseConnectError) as caught:
        settings.connect_configured()
    assert str(caught.value) == "password authentication failed for user alice"


# ---------------------------------------------------------------------------
# Attaching a database the user does not own
# ---------------------------------------------------------------------------

FOREIGN_TABLE = settings.DatabaseSettings(
    type="postgresql",
    host="db.example",
    port=5433,
    database="pyiron",
    user="neugebau",
    table_name="test_nodes_cmmc",
)


def _connect(db, monkeypatch):
    monkeypatch.setattr("aiflow.database.PostgreSQLInstanceDatabase", db)
    return settings.connect(FOREIGN_TABLE, "pw")


def test_a_table_needing_no_migration_connects(monkeypatch):
    db = _FakeDB()
    assert _connect(db, monkeypatch) is db


def test_a_refused_migration_names_the_owner_not_the_driver(monkeypatch):
    """``init()`` migrates only a table that misses a column; when the server
    refuses because someone else owns the table, the message names the owner
    and the SQL they have to run instead of the driver's dump."""
    pytest.importorskip("sqlalchemy")  # the owner is looked up with a SQLAlchemy query
    db = _FakeDB(
        init_error=Exception(
            "(psycopg2.errors.InsufficientPrivilege) must be owner of "
            "table test_nodes_cmmc\n[SQL: ALTER TABLE ...]"
        ),
        pending=['ALTER TABLE "test_nodes_cmmc" ADD COLUMN IF NOT EXISTS "foo" TEXT'],
    )
    with pytest.raises(settings.DatabaseConnectError) as caught:
        _connect(db, monkeypatch)
    message = str(caught.value)
    assert "test_nodes_cmmc" in message
    assert "pyiron_admin" in message
    assert "neugebau" in message
    # The SQL the owner has to run, so the user can forward it verbatim.
    assert 'ADD COLUMN IF NOT EXISTS "foo" TEXT;' in message
    assert "[SQL:" not in message


def test_an_unrelated_init_failure_keeps_its_own_message(monkeypatch):
    db = _FakeDB(init_error=Exception("could not translate host name"))
    with pytest.raises(settings.DatabaseConnectError) as caught:
        _connect(db, monkeypatch)
    assert str(caught.value) == "could not translate host name"


def test_testing_the_connection_reports_the_row_count(monkeypatch):
    sa = pytest.importorskip("sqlalchemy")

    db = _FakeDB()
    # A real Table: the row count is a select() against it, which a MagicMock
    # cannot stand in for.
    db.table = sa.Table(
        "test_nodes_cmmc",
        sa.MetaData(),
        sa.Column("hash", sa.String, primary_key=True),
    )
    db.engine.connect.return_value.__enter__.return_value.execute.return_value.scalar.return_value = 706
    monkeypatch.setattr("aiflow.database.PostgreSQLInstanceDatabase", db)
    assert "706 row(s)" in settings.test_connection(FOREIGN_TABLE, "pw")
