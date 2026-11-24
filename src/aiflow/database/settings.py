"""The instance database's settings: the ``database`` section and its password.

:class:`DatabaseSettings` is what the config file stores; the password is not
part of it but lives in the secret slot :meth:`DatabaseSettings.password_slot`
names, resolved by :mod:`aiflow.core.secrets`.  :func:`connect_configured`
gives a script the database the settings panel was set up for::

    from aiflow.database import settings

    db = settings.connect_configured()  # None when no database is configured

This module imports SQLAlchemy and the driver only to connect, so an
environment without them can still read and save what is configured; it just
cannot connect.
"""

from __future__ import annotations

import logging
from dataclasses import asdict, dataclass
from typing import TYPE_CHECKING
from urllib.parse import quote

from aiflow.core import secrets
from aiflow.core import settings as settings_file

if TYPE_CHECKING:  # pragma: no cover - typing only
    from aiflow.database import PostgreSQLInstanceDatabase

logger = logging.getLogger(__name__)

#: Section of the config file holding the connection parameters.
_SECTION = "database"

#: Database backends that can be configured.  ``"none"`` (and the legacy empty
#: string) mean "no database": nodes then keep their results in memory only.
DATABASE_TYPES = ("none", "postgresql")


@dataclass
class DatabaseSettings:
    """Connection parameters for the instance database.

    The password is deliberately absent: it lives in the secret slot
    :meth:`password_slot` names, so this object never carries a secret and
    the connection parameters stay shareable.
    """

    type: str = "none"
    host: str | None = None
    port: int | None = 5432
    database: str | None = None
    user: str | None = None
    table_name: str = "nodes"
    storage_path: str | None = None

    @property
    def enabled(self) -> bool:
        """Whether these settings ask for a database at all."""
        return self.type not in ("", "none")

    def password_slot(self) -> secrets.SecretSlot:
        """Where this connection's password is stored.

        Keyed by the whole connection identity, so switching between two
        databases does not silently reuse the other one's password.
        """
        username = (
            f"{self.user or ''}@{self.host or ''}:{self.port or ''}"
            f"/{self.database or ''}"
        )
        return secrets.SecretSlot("aiflow-db", username, ("PGPASSWORD",))

    def to_dict(self) -> dict:
        """Convert to a dictionary, omitting ``None`` values."""
        return {k: v for k, v in asdict(self).items() if v is not None}

    @classmethod
    def from_dict(cls, data: dict | None) -> DatabaseSettings:
        """Create from a dictionary; the disabled default when it is empty.

        Tolerant of the older ``{type, host, port}`` shape, and of a config
        file written by a newer version: unknown keys are dropped rather than
        raising, and an unknown ``type`` means no database.
        """
        if not data:
            return cls()

        def _int_or_none(value) -> int | None:
            try:
                return int(value)
            except (TypeError, ValueError):
                return None

        db_type = str(data.get("type") or "none")
        if db_type not in DATABASE_TYPES:
            db_type = "none"
        port = _int_or_none(data.get("port"))
        return cls(
            type=db_type,
            host=data.get("host"),
            port=5432 if port is None else port,
            database=data.get("database"),
            user=data.get("user"),
            table_name=str(data.get("table_name") or "nodes"),
            storage_path=data.get("storage_path"),
        )


def load() -> DatabaseSettings:
    """The saved database settings; the disabled default when there are none."""
    return DatabaseSettings.from_dict(settings_file.load_section(_SECTION))


def save(settings: DatabaseSettings) -> None:
    """Save *settings* as the ``database`` section.  Raises ``OSError``."""
    settings_file.save_section(_SECTION, settings.to_dict())


class DatabaseConnectError(RuntimeError):
    """Raised with a message meant to be shown to the user verbatim."""


def connection_string(settings: DatabaseSettings, password: str | None) -> str:
    """The SQLAlchemy URL for *settings*.

    Both the user and the password are percent-encoded: a password containing
    ``@`` or ``/`` would otherwise be parsed as part of the host.
    """
    user = quote(settings.user or "", safe="")
    secret = quote(password or "", safe="")
    host = settings.host or "localhost"
    port = settings.port or 5432
    name = settings.database or ""
    return f"postgresql://{user}:{secret}@{host}:{port}/{name}"


def describe(settings: DatabaseSettings) -> str:
    """A short, secret-free description for log entries and status messages."""
    if not settings.enabled:
        return "no database"
    return (
        f"{settings.user}@{settings.host}:{settings.port}/{settings.database} "
        f"(table {settings.table_name})"
    )


def connect(
    settings: DatabaseSettings, password: str | None
) -> PostgreSQLInstanceDatabase:
    """Open and initialise the database *settings* describe.

    Builds the URL, constructs a ``PostgreSQLInstanceDatabase`` and calls
    ``init()`` so the table and the HDF5 storage directory exist.  The class
    is a singleton per ``(connection_string, table_name)``, so calling this
    again with unchanged settings hands back the same engine and connection
    pool rather than opening a second one.

    Raises :class:`DatabaseConnectError` with a user-facing message.
    """
    if not settings.enabled:
        raise DatabaseConnectError("No database type selected.")
    if settings.type != "postgresql":
        raise DatabaseConnectError(f"Unsupported database type: {settings.type!r}")

    missing = [
        n for n in ("host", "database", "user") if not getattr(settings, n, None)
    ]
    if missing:
        raise DatabaseConnectError(
            f"Incomplete database configuration — missing: {', '.join(missing)}"
        )

    try:
        from aiflow.database import PostgreSQLInstanceDatabase
    except ImportError as exc:
        raise DatabaseConnectError(
            f"aiflow.database is not importable here ({exc}); "
            "cannot connect to a database."
        ) from exc

    try:
        db = PostgreSQLInstanceDatabase(
            connection_string(settings, password),
            table_name=settings.table_name or "nodes",
            # storage_path defaults to the table name inside the class, which
            # is the same convention the notebooks use.
            storage_path=settings.storage_path or None,
        )
    except Exception as exc:
        raise DatabaseConnectError(_readable(exc)) from exc

    try:
        db.init()
    except Exception as exc:
        raise DatabaseConnectError(_migration_refused(db, settings, exc)) from exc

    logger.info("Connected instance database: %s", describe(settings))
    return db


def test_connection(settings: DatabaseSettings, password: str | None) -> str:
    """Connect, count the rows, and return a one-line verdict.

    Because the underlying class is a singleton, this leaves behind exactly
    the connection a subsequent :func:`connect` would use: there is no
    throwaway engine to dispose of.
    """
    db = connect(settings, password)
    try:
        from sqlalchemy import func, select

        with db.engine.connect() as conn:
            rows = conn.execute(select(func.count()).select_from(db.table)).scalar()
        return f"Connected to {describe(settings)} — {rows} row(s)."
    except Exception as exc:
        # The connection itself worked (connect() would have raised otherwise),
        # so report the table-level problem without claiming the server is down.
        raise DatabaseConnectError(
            f"Connected to {settings.host}, but reading table "
            f"{settings.table_name!r} failed: {_readable(exc)}"
        ) from exc


def connect_configured() -> PostgreSQLInstanceDatabase | None:
    """The configured database, ``None`` when no database is configured.

    The password comes from :mod:`aiflow.core.secrets`, so a password the
    settings panel stored is found the same way here.  Raises
    :class:`DatabaseConnectError` when the database cannot be opened.
    """
    settings = load()
    if not settings.enabled:
        return None
    password, _ = secrets.get(settings.password_slot())
    return connect(settings, password)


def _migration_refused(db: object, settings: DatabaseSettings, exc: Exception) -> str:
    """Explain a schema migration the server would not let us perform.

    ``init()`` only issues DDL when the table is genuinely missing a column, so
    reaching here means a real migration was refused.  The usual reason is a
    shared table owned by somebody else, which the bare driver message
    ("must be owner of table ...") does not make actionable — name the owner and
    hand over the SQL they need to run.
    """
    detail = _readable(exc)
    lowered = detail.lower()
    if "must be owner" not in lowered and "insufficientprivilege" not in lowered:
        return detail

    table = settings.table_name or "nodes"
    owner = _table_owner(db, table)
    whose = f"owned by {owner!r}" if owner else "owned by another role"
    message = (
        f"Table {table!r} needs a schema update, but it is {whose} "
        f"and you are {settings.user!r}."
    )

    statements = _pending_migration_sql(db)
    if statements:
        return f"{message} Ask the owner to run: " + " ".join(statements)
    return message


def _table_owner(db: object, table: str) -> str:
    """The role owning *table*, or ``""`` if that cannot be determined."""
    try:
        from sqlalchemy import text

        with db.engine.connect() as conn:
            return (
                conn.execute(
                    text("SELECT tableowner FROM pg_tables WHERE tablename = :t"),
                    {"t": table},
                ).scalar()
                or ""
            )
    except Exception:
        return ""


def _pending_migration_sql(db: object) -> list:
    """The ``ALTER TABLE`` statements the owner would have to run."""
    try:
        return [f"{s};" for s in db.migration_statements()]
    except Exception:
        return []


def _readable(exc: Exception) -> str:
    """The first line of a driver exception, which is the part users can act on.

    psycopg errors carry a multi-line dump of the connection parameters; the
    first line is "password authentication failed for user ..." and the rest is
    noise in a settings panel.
    """
    text = str(exc).strip()
    first = text.splitlines()[0] if text else type(exc).__name__
    return first[:300]
