"""The row of a sweep cell run on a queue says who ran it, when, and for how long.

A cell is the sweep's template with the swept inputs set; it never goes through
``Node.run`` on the client.  Its check-point row and its completed row used to
be written with no user, start time or cpu time, and the completion replaces the
check-point, so nothing survived.
"""

import getpass
from datetime import datetime

import pytest
from test_remote_recovery import FakeDB

from aiflow.core import as_function_node
from aiflow.core.remote_cache import (
    carry_over_provenance,
    record_submission,
    stamp_submission,
)


@as_function_node("total")
def Add(a: int = 1, b: int = 2):
    total = a + b
    return total


def test_stamp_submission_sets_user_and_start_time():
    node = Add()
    stamp_submission(node)
    assert node._user == getpass.getuser()
    assert isinstance(node._start_time, datetime)


def test_stamp_submission_keeps_values_already_set():
    node = Add()
    node._user, node._start_time = "someone", datetime(2020, 1, 1)
    stamp_submission(node)
    assert (node._user, node._start_time) == ("someone", datetime(2020, 1, 1))


def test_checkpoint_row_of_a_stamped_cell_has_user_and_start_time():
    database = pytest.importorskip("aiflow.database")
    db = FakeDB()
    cell = Add(a=3)
    stamp_submission(cell)
    written = record_submission(cell, db=db, master_hash="sweephash")
    row = db.rows[written]
    assert row.user == getpass.getuser()
    assert row.start_time is not None
    assert row.status == database.STATUS_SUBMITTED


def test_completed_row_keeps_the_checkpoint_provenance_and_gets_the_job_runtime(
    monkeypatch,
):
    database = pytest.importorskip("aiflow.database")
    from aiflow.core import sweep

    monkeypatch.setattr(
        "aiflow.core.remote_cache.queue_runtime", lambda cache, node_hash: 12.5
    )
    db = FakeDB()
    cell = Add(a=3)
    stamp_submission(cell)
    written = record_submission(cell, db=db, master_hash="sweephash")
    submitted_at = db.rows[written].start_time

    # What the result loop does with the template once the job is back.
    sweep._store_on_client(
        5,
        Add(),
        "a",
        3,
        db,
        None,
        "sweephash",
        outputs=False,
        node_hash=written,
        cache_directory="/cache",
    )

    row = db.rows[written]
    assert row.status is None  # finished
    assert row.user == getpass.getuser()
    assert row.start_time == submitted_at
    assert row.cpu_time == 12.5
    assert row.master_hash == "sweephash"
    assert database.get_hash(Add(a=3)) == written


def test_without_a_runtime_file_cpu_time_is_left_unset(monkeypatch):
    monkeypatch.setattr(
        "aiflow.core.remote_cache.queue_runtime", lambda cache, node_hash: None
    )
    node = Add()
    carry_over_provenance(node, FakeDB(), "nohash", "/cache")
    assert node._execution_time is None
    assert node._user == getpass.getuser()  # no row: the current user
