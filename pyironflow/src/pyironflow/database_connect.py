"""Turn a :class:`~pyironflow.settings_manager.DatabaseConfig` into a live db.

Until now the only way to attach an instance database to the GUI was to build
one in a notebook cell and pass it as ``PyironFlow(db=...)`` — see the setup
cell of ``notebooks/calphad.ipynb``, which this module reproduces from saved
settings instead of hand-written code.

``pyiron_database`` is imported lazily on purpose: an environment without it
must still be able to open the settings panel and read what is configured, it
just cannot connect.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Optional
from urllib.parse import quote

if TYPE_CHECKING:  # pragma: no cover - typing only
    from .settings_manager import DatabaseConfig

logger = logging.getLogger(__name__)


class DatabaseConnectError(RuntimeError):
    """Raised with a message meant to be shown to the user verbatim."""


def connection_string(cfg: "DatabaseConfig", password: Optional[str]) -> str:
    """The SQLAlchemy URL for *cfg*.

    Both the user and the password are percent-encoded: a password containing
    ``@`` or ``/`` would otherwise be parsed as part of the host.
    """
    user = quote(cfg.user or "", safe="")
    secret = quote(password or "", safe="")
    host = cfg.host or "localhost"
    port = cfg.port or 5432
    name = cfg.database or ""
    return f"postgresql://{user}:{secret}@{host}:{port}/{name}"


def describe(cfg: "DatabaseConfig") -> str:
    """A short, secret-free description for log entries and status messages."""
    if not cfg.enabled:
        return "no database"
    return (
        f"{cfg.user}@{cfg.host}:{cfg.port}/{cfg.database} "
        f"(table {cfg.table_name})"
    )


def connect(cfg: "DatabaseConfig", password: Optional[str]) -> object:
    """Open and initialise the database *cfg* describes.

    Mirrors the notebook recipe: build the URL, construct a
    ``PostgreSQLInstanceDatabase`` and call ``init()`` so the table and the
    HDF5 storage directory exist.  The class is a singleton per
    ``(connection_string, table_name)``, so calling this again with unchanged
    settings hands back the same engine and connection pool rather than opening
    a second one.

    Raises :class:`DatabaseConnectError` with a user-facing message; callers
    keep whatever database they already had.
    """
    if not cfg.enabled:
        raise DatabaseConnectError("No database type selected.")
    if cfg.type != "postgresql":
        raise DatabaseConnectError(f"Unsupported database type: {cfg.type!r}")

    missing = [n for n in ("host", "database", "user") if not getattr(cfg, n, None)]
    if missing:
        raise DatabaseConnectError(
            f"Incomplete database configuration — missing: {', '.join(missing)}"
        )

    try:
        from pyiron_database import PostgreSQLInstanceDatabase
    except ImportError as exc:
        raise DatabaseConnectError(
            f"pyiron_database is not importable here ({exc}); "
            "cannot connect to a database."
        ) from exc

    try:
        db = PostgreSQLInstanceDatabase(
            connection_string(cfg, password),
            table_name=cfg.table_name or "nodes",
            # storage_path defaults to the table name inside the class, which
            # is the same convention the notebooks use.
            storage_path=cfg.storage_path or None,
        )
        db.init()
    except Exception as exc:
        raise DatabaseConnectError(_readable(exc)) from exc

    logger.info("Connected instance database: %s", describe(cfg))
    return db


def test_connection(cfg: "DatabaseConfig", password: Optional[str]) -> str:
    """Connect, count the rows, and return a one-line verdict.

    Used by the panel's "Test connection" button.  Because the underlying class
    is a singleton, this leaves behind exactly the connection a subsequent save
    would use — there is no throwaway engine to dispose of.
    """
    db = connect(cfg, password)
    try:
        from sqlalchemy import func, select

        with db.engine.connect() as conn:
            rows = conn.execute(select(func.count()).select_from(db.table)).scalar()
        return f"Connected to {describe(cfg)} — {rows} row(s)."
    except Exception as exc:
        # The connection itself worked (connect() would have raised otherwise),
        # so report the table-level problem without claiming the server is down.
        raise DatabaseConnectError(
            f"Connected to {cfg.host}, but reading table "
            f"{cfg.table_name!r} failed: {_readable(exc)}"
        ) from exc


def _readable(exc: Exception) -> str:
    """The first line of a driver exception, which is the part users can act on.

    psycopg errors carry a multi-line dump of the connection parameters; the
    first line is "password authentication failed for user ..." and the rest is
    noise in a settings panel.
    """
    text = str(exc).strip()
    first = text.splitlines()[0] if text else type(exc).__name__
    return first[:300]
