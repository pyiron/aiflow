import configparser
import pathlib
from typing import TYPE_CHECKING

from aiflow.core.paths import expand_user_path

from .instance_database.PostgreSQLInstanceDatabase import PostgreSQLInstanceDatabase

if TYPE_CHECKING:
    import pandas as pd


def load_pyiron_db(
    config_path: str | pathlib.Path = "~/.pyiron",
    table_name: str | None = None,
    show_tables: bool = False,
) -> PostgreSQLInstanceDatabase:
    """Read ~/.pyiron and return a connected PostgreSQLInstanceDatabase.

    Parameters
    ----------
    config_path:
        Path to the pyiron INI config file. Defaults to ``~/.pyiron``.
    table_name:
        Override the table to use. When None, the value of JOB_TABLE from
        the config file is used (falling back to "nodes" if absent).
    show_tables:
        When True, print all table names in the database before returning.
    """
    config_path = expand_user_path(config_path)
    if not config_path.is_file():
        raise FileNotFoundError(f"pyiron config not found: {config_path}")

    cfg = configparser.ConfigParser()
    cfg.read(config_path)
    d = cfg.defaults()

    host = d["host"]
    name = d["name"]
    user = d["user"]
    passwd = d["passwd"]
    effective_table = (
        table_name if table_name is not None else d.get("job_table", "nodes")
    )

    sslmode = d.get("sslmode", None)
    ssl_suffix = f"?sslmode={sslmode}" if sslmode else ""
    connection_string = f"postgresql://{user}:{passwd}@{host}/{name}{ssl_suffix}"
    db = PostgreSQLInstanceDatabase(connection_string, table_name=effective_table)

    if show_tables:
        from sqlalchemy import inspect as sa_inspect

        tables = sa_inspect(db.engine).get_table_names(schema="public")
        print(f"Tables in {name}@{host}:")
        for t in sorted(tables):
            print(f"  {t}")

    return db


def read_db_table(
    db: PostgreSQLInstanceDatabase,
    table_name: str | None = None,
) -> "pd.DataFrame":
    """Read any database table into a DataFrame.

    Unlike ``db.table``, which is bound to pyiron_aiflow's fixed column schema,
    this function reflects the actual columns present in the database table.
    Use it to query legacy pyiron job tables or any other table whose schema
    differs from pyiron_aiflow's node schema.

    Parameters
    ----------
    db:
        A connected ``PostgreSQLInstanceDatabase`` instance (from ``load_pyiron_db``).
    table_name:
        Name of the table to read. Defaults to the table ``db`` was initialized with.
    """
    import pandas as pd

    name = table_name if table_name is not None else db.table.name
    with db.engine.connect() as conn:
        return pd.read_sql_table(name, conn)


def check_db_info(
    db: PostgreSQLInstanceDatabase,
    search_table: str | None = None,
) -> None:
    """Print connection info, CREATE privilege, and all tables across accessible databases.

    Parameters
    ----------
    db:
        A connected ``PostgreSQLInstanceDatabase`` instance (from ``load_pyiron_db``).
    search_table:
        When provided, marks (with ◀) which databases contain this table name.
    """
    from sqlalchemy import create_engine, text
    from sqlalchemy import inspect as sa_inspect

    with db.engine.connect() as conn:
        user, dbname = conn.execute(
            text("SELECT current_user, current_database()")
        ).fetchone()
        print(f"Connected as: {user} @ {dbname}")

        can_create = conn.execute(
            text("SELECT has_schema_privilege('public', 'CREATE')")
        ).scalar()
        print(f"CREATE privilege on public schema: {can_create}")

        databases = [
            r[0]
            for r in conn.execute(
                text(
                    "SELECT datname FROM pg_database "
                    "WHERE has_database_privilege(datname, 'CONNECT') "
                    "ORDER BY datname"
                )
            ).fetchall()
        ]

    def _try_connect(url, dbname):
        eng = create_engine(url.set(database=dbname))
        try:
            tables = sorted(sa_inspect(eng).get_table_names(schema="public"))
            return tables, None
        except Exception as exc:
            return None, exc
        finally:
            eng.dispose()

    print("\nAccessible databases and their tables:")
    url = db.engine.url
    ssl_url = url.set(database=url.database, query={**url.query, "sslmode": "require"})
    for name in databases:
        tables, exc = _try_connect(url, name)
        if tables is None and exc is not None and "SSL" in str(exc):
            tables, exc = _try_connect(ssl_url, name)
            ssl_note = " (SSL)"
        else:
            ssl_note = ""
        if tables is not None:
            marker = " ◀" if search_table in tables else ""
            print(f"  {name}{ssl_note}: {tables}{marker}")
        else:
            print(f"  {name}: could not connect ({exc})")

    if search_table is not None:
        print(f"\n(◀ marks databases containing '{search_table}')")
