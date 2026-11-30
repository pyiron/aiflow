"""A workflow with storage switched off saves nothing to a database either.

The rule and its entry points are those of
``core/test_storage_flag_persistence.py``, which runs them on the default
storage and on a directory.
"""

import pathlib

import pytest

from tests.unit.core.test_storage_flag_persistence import ENTRIES, _stored_workflow


@pytest.mark.parametrize("entry", ENTRIES)
def test_a_workflow_with_storage_off_saves_nothing_to_a_database(entry):
    pytest.importorskip("sqlalchemy")
    from aiflow.database import PostgreSQLInstanceDatabase

    home = pathlib.Path.home()
    db = PostgreSQLInstanceDatabase(f"sqlite:///{home / 'off.sqlite'}")
    db.init()

    sink = ENTRIES[entry](_stored_workflow(store=db))

    assert sink.outputs.result.value == 5
    assert list(home.rglob("*.hdf5")) == []
    with db.engine.connect() as connection:
        assert connection.execute(db.table.select()).first() is None
    db.close()
