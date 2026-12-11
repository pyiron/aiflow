"""The row of a sweep cell run on a queue says who ran it, when, and for how long.

A cell is the sweep's template with the swept inputs set; it never goes through
``Node.run`` on the client.  Its check-point row and its completed row used to
be written with no user, start time or cpu time, and the completion replaces the
check-point, so nothing survived.
"""

import getpass
from datetime import datetime

from aiflow.core.remote_cache import (
    carry_over_provenance,
    record_submission,
    stamp_submission,
)
from aiflow.core.result_store import STATUS_SUBMITTED
from fixtures.memory_db import MemoryDB
from fixtures.nodes import Add


def test_stamp_submission_sets_user_and_start_time():
    node = Add()
    stamp_submission(node)
    assert node.run_info.user == getpass.getuser()
    assert isinstance(node.run_info.start_time, datetime)


def test_stamp_submission_keeps_values_already_set():
    node = Add()
    node.run_info.user, node.run_info.start_time = "someone", datetime(2020, 1, 1)
    stamp_submission(node)
    assert (node.run_info.user, node.run_info.start_time) == (
        "someone",
        datetime(2020, 1, 1),
    )


def _submitted_cell(db):
    cell = Add(x=3.0)
    stamp_submission(cell)
    written = record_submission(cell, db, master_hash="sweephash", show_status=False)
    return written


def test_checkpoint_row_of_a_stamped_cell_has_user_and_start_time(tmp_path):
    db = MemoryDB(tmp_path)
    row = db.rows[_submitted_cell(db)]
    assert row.user == getpass.getuser()
    assert row.start_time is not None
    assert row.status == STATUS_SUBMITTED


def test_completed_row_keeps_the_checkpoint_provenance_and_gets_the_job_runtime(
    monkeypatch, tmp_path
):
    monkeypatch.setattr(
        "aiflow.core.remote_cache.queue_runtime", lambda cache, node_hash: 12.5
    )
    db = MemoryDB(tmp_path)
    written = _submitted_cell(db)
    submitted_at = db.rows[written].start_time

    # The node that completes the row never ran here: a template or a node
    # rebuilt from the database.
    collected = Add(x=3.0)
    carry_over_provenance(collected, db, written, "/cache")
    db.save(collected, written, outputs=False)

    row = db.rows[written]
    assert row.status is None  # finished
    assert row.user == getpass.getuser()
    assert row.start_time == submitted_at
    assert row.cpu_time == 12.5
    assert row.master_hash == "sweephash"


def test_without_a_runtime_file_the_execution_time_is_left_unset(monkeypatch, tmp_path):
    monkeypatch.setattr(
        "aiflow.core.remote_cache.queue_runtime", lambda cache, node_hash: None
    )
    node = Add()
    carry_over_provenance(node, MemoryDB(tmp_path), "nohash", "/cache")
    assert node.run_info.execution_time is None
    assert node.run_info.user == getpass.getuser()  # no row: the current user
