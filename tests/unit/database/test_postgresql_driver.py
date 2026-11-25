"""The PostgreSQL URLs aiflow builds load a driver that the `database` extra installs.

A plain ``postgresql://`` URL leaves the driver to SQLAlchemy's default, which
SQLAlchemy 2.1 changed from psycopg2 to psycopg (3).  Creating the database
object loads the driver without connecting, so no server is needed.
"""

import pytest

# Without the database extra there is no driver to load.
pytest.importorskip("sqlalchemy")

from aiflow.database import PostgreSQLInstanceDatabase, settings  # noqa: E402
from aiflow.database.pyiron_config import load_pyiron_db  # noqa: E402


@pytest.fixture(autouse=True)
def _close_databases():
    yield
    for db in list(PostgreSQLInstanceDatabase._instances.values()):
        if hasattr(db, "engine"):  # a failed constructor leaves none
            db.close()
    PostgreSQLInstanceDatabase._instances.clear()


def test_the_configured_connection_string_loads_an_installed_driver():
    # The URL alone, not connect(): connect() calls init(), which needs a server.
    cfg = settings.DatabaseSettings(
        type="postgresql", host="db", database="aiflow", user="me"
    )
    PostgreSQLInstanceDatabase(
        settings.connection_string(cfg, "p@ss"), table_name="nodes"
    )


def test_a_pyiron_config_loads_an_installed_driver(tmp_path):
    config = tmp_path / ".pyiron"
    config.write_text(
        "[DEFAULT]\nhost = db\nname = aiflow\nuser = me\npasswd = secret\n"
        "sslmode = require\n"
    )
    load_pyiron_db(config)


def test_a_plain_postgresql_url_loads_an_installed_driver():
    PostgreSQLInstanceDatabase("postgresql://me:secret@db/aiflow", table_name="nodes")
