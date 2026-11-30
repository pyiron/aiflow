"""Trimming agrees with restoring over PostgreSQL's rows.

``core/test_trim_to_needed.py`` states the rules and runs them on an in-memory
check-point store; here, the same tests run on ``PostgreSQLInstanceDatabase``
over SQLite (skipped without SQLAlchemy).
"""

import pytest

from tests.unit.core.test_trim_to_needed import (  # noqa: F401 - collected here
    test_a_node_feeding_a_group_output_is_not_terminal,
    test_a_second_run_executes_only_what_was_not_stored,
    test_a_terminal_node_whose_outputs_cannot_be_stored_runs_once,
    test_trimming_never_drops_the_inputs_of_a_node_that_then_runs,
)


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
