"""Finding and collecting a job the queue is still holding, from the GUI.

A node handed to a cluster executor is written to the database before it
blocks, so a kernel that dies leaves a row saying "this is out there".  The
Database panel is where the user meets that row again: it shows the live queue
state next to it, and its Recover button reopens the workflow *as submitted*
and collects the result if the compute job has written one.

These tests drive the two widget methods behind that — ``_queue_reports`` and
``_cmd_db_recover`` — against an in-memory stand-in for the instance database
and cache files written the way executorlib writes them.  (The real table uses
PostgreSQL ``JSONB`` columns, which SQLite cannot host, so the stand-in is what
makes this a unit test rather than a server test.)  What they pin is the
contract the panel depends on: a report for every submitted row and none for
the rest, collection that completes the database row, and a not-yet-finished
job that reopens the workflow without pretending to have a result.
"""

import dataclasses

import pytest

from aiflow.core import Workflow
from aiflow.database.instance_database.InstanceDatabase import InstanceDatabase
from fixtures.nodes import Add, Square


class FakeDB(InstanceDatabase):
    """Enough of an InstanceDatabase for the panel: rows in, DataFrame out."""

    def __init__(self, storage_path):
        self.rows = {}
        self.order = []
        self.storage_path = storage_path

    def init(self):
        pass

    def drop(self):
        self.rows.clear()
        self.order.clear()

    def create(self, node_data):
        if node_data.hash not in self.rows:
            self.order.append(node_data.hash)
        self.rows.setdefault(node_data.hash, node_data)
        return node_data.hash

    def read(self, hash):
        return self.rows.get(hash)

    def update(self, hash, **kwargs):
        self.rows[hash] = dataclasses.replace(self.rows[hash], **kwargs)

    def delete(self, hash):
        self.rows.pop(hash, None)
        if hash in self.order:
            self.order.remove(hash)

    def dataframe(self):
        import pandas as pd

        return pd.DataFrame([dataclasses.asdict(self.rows[h]) for h in self.order])


@pytest.fixture
def db(tmp_path):
    storage = tmp_path / "storage"
    storage.mkdir()
    return FakeDB(storage)


@pytest.fixture
def widget(tmp_path, db):
    from aiflow.gui.flow_widget import PyironFlowWidget
    from aiflow.gui.reactflow import ReactFlowWidget

    nodes = tmp_path / "nodes"
    nodes.mkdir()
    w = PyironFlowWidget(
        workflow_path=str(tmp_path),
        nodes_path=str(nodes),
        wf=Workflow("empty"),
        flow_widget=ReactFlowWidget(),
    )
    w.db = db
    w._db_table_dataframe = db.dataframe
    return w


def _write_cache_entry(
    cache_directory, cache_key, *, output=None, queue_id=None, runtime=None
):
    """Write the cache files executorlib's compute job would have written."""
    hdf = pytest.importorskip("executorlib.standalone.hdf")
    if queue_id is not None:
        hdf.dump(
            file_name=str(cache_directory / f"{cache_key}_i.h5"),
            data_dict={"queue_id": queue_id},
        )
    if output is not None:
        data_dict = {"output": output}
        if runtime is not None:
            data_dict["runtime"] = runtime
        hdf.dump(
            file_name=str(cache_directory / f"{cache_key}_o.h5"),
            data_dict=data_dict,
        )


def _submitted_row(db, cache_directory, *, x=1, y=2, node=None):
    """Put a check-pointed node and its executor into *db*, as submission does.

    Returns the node hash.  The executor row exists only to carry
    ``cache_directory``: that is the trail from a node's row back to the files
    its job wrote, and it is the one the recovery code follows.
    """
    from aiflow import database

    wf = Workflow("submitted", db=db)
    wf.a = Add(x=x, y=y) if node is None else node

    executor_hash = "executor" + "0" * 56
    db.create(
        db.NodeData(
            hash=executor_hash,
            qualname="SlurmExecutor",
            module="fixtures",
            version="0",
            connected_inputs=[],
            inputs={"cache_directory": str(cache_directory)},
            outputs=[],
            output_path=None,
        )
    )
    node_hash = database.store_node_in_database(
        db, wf.a, store_outputs=False, status=database.STATUS_SUBMITTED
    )
    db.update(node_hash, executor=executor_hash)
    return node_hash


def _rows(widget):
    import json

    return json.loads(widget.flow_widget.db_data)["rows"]


# --------------------------------------------------------------------------
# The status column
# --------------------------------------------------------------------------


def test_the_panel_reports_the_queue_state_of_a_submitted_row(widget, db, tmp_path):
    cache = tmp_path / "cache"
    cache.mkdir()
    node_hash = _submitted_row(db, cache)
    _write_cache_entry(cache, node_hash, queue_id=4242)

    widget._push_db_data()

    row = next(r for r in _rows(widget) if r["qualname"] == "Add")
    assert row["status"] == "Submitted"
    assert row["queue_id"] == 4242
    assert row["result_ready"] is False


def test_a_finished_result_shows_as_ready_to_collect(widget, db, tmp_path):
    cache = tmp_path / "cache"
    cache.mkdir()
    node_hash = _submitted_row(db, cache)
    _write_cache_entry(cache, node_hash, output=3, queue_id=4242)

    widget._push_db_data()

    row = next(r for r in _rows(widget) if r["qualname"] == "Add")
    assert row["result_ready"] is True


def test_finished_rows_are_not_asked_about(widget, db, tmp_path):
    """A scheduler call per row is not free, and a finished row has no job."""
    from aiflow import database

    wf = Workflow("done", db=db)
    wf.a = Add(x=1, y=2)
    database.store_node_in_database(db, wf.a, store_outputs=False)

    assert widget._queue_reports(db.dataframe()) == {}


def test_outstanding_only_hides_everything_that_came_back(widget, db, tmp_path):
    cache = tmp_path / "cache"
    cache.mkdir()
    _submitted_row(db, cache, x=1, y=2)

    from aiflow import database

    wf = Workflow("done", db=db)
    wf.b = Add(x=5, y=6)
    database.store_node_in_database(db, wf.b, store_outputs=False)

    widget._push_db_data(outstanding=True)
    rows = _rows(widget)

    assert [r["status"] for r in rows] == ["Submitted"]


# --------------------------------------------------------------------------
# Recover
# --------------------------------------------------------------------------


def test_recovering_a_finished_job_collects_its_result(widget, db, tmp_path):
    """The whole point: the answer comes out of the cache, not out of a re-run."""
    cache = tmp_path / "cache"
    cache.mkdir()
    node_hash = _submitted_row(db, cache)
    _write_cache_entry(cache, node_hash, output=99, queue_id=4242)

    widget._push_db_data()
    row_id = next(r["id"] for r in _rows(widget) if r["qualname"] == "Add")

    widget._cmd_db_recover(str(row_id))

    node = widget.graph.nodes["Add"]
    assert node.outputs.result.value == 99
    assert node.last_run_status == "Success"
    # The row is finished now: an output on disk and nothing left outstanding.
    assert db.read(node_hash).output_path is not None
    assert db.read(node_hash).status is None


def test_recovering_a_job_still_in_the_queue_reopens_it_without_a_result(
    widget, db, tmp_path
):
    """Recover must never block on a job — it reports and leaves it Submitted."""
    cache = tmp_path / "cache"
    cache.mkdir()
    node_hash = _submitted_row(db, cache)
    _write_cache_entry(cache, node_hash, queue_id=4242)

    widget._push_db_data()
    row_id = next(r["id"] for r in _rows(widget) if r["qualname"] == "Add")

    widget._cmd_db_recover(str(row_id))

    node = widget.graph.nodes["Add"]
    assert node.last_run_status == "Submitted"
    assert node.outputs.result.value is None
    assert db.read(node_hash).status == "Submitted"
    assert db.read(node_hash).output_path is None


def test_a_node_whose_source_has_no_store_port_is_completed_all_the_same(
    widget, db, tmp_path
):
    """``store`` is reserved: it exists only if the call site passed it, and it
    is neither hashed nor stored, so a restored node has no such port at all.
    Recover must still finish the row — otherwise the job stays outstanding
    forever and the result it produced is never written down."""
    cache = tmp_path / "cache"
    cache.mkdir()
    node_hash = _submitted_row(db, cache, node=Square(n=6))
    _write_cache_entry(cache, node_hash, output=36, queue_id=4242)
    assert "store" not in Square(n=6).inputs.ports

    widget._push_db_data()
    row_id = next(r["id"] for r in _rows(widget) if r["qualname"] == "Square")

    widget._cmd_db_recover(str(row_id))

    node = widget.graph.nodes["Square"]
    assert node.outputs.out.value == 36
    assert db.read(node_hash).output_path is not None
    assert db.read(node_hash).status is None


def test_the_recovered_workflow_carries_the_parameters_that_were_submitted(
    widget, db, tmp_path
):
    """The canvas has moved on; the database still knows what went to the queue."""
    cache = tmp_path / "cache"
    cache.mkdir()
    node_hash = _submitted_row(db, cache, x=17, y=25)
    _write_cache_entry(cache, node_hash, output=42, queue_id=4242)

    widget._push_db_data()
    row_id = next(r["id"] for r in _rows(widget) if r["qualname"] == "Add")

    widget._cmd_db_recover(str(row_id))

    node = widget.graph.nodes["Add"]
    assert node.inputs.x.value == 17
    assert node.inputs.y.value == 25


# --------------------------------------------------------------------------
# What the completed row says about the run
# --------------------------------------------------------------------------


def test_collecting_keeps_the_submission_s_start_time_and_user(widget, db, tmp_path):
    """A node rebuilt from the database never went through ``Node.run``, so it
    carries none of the provenance that ``store_node_in_database`` reads off the
    object.  Without putting it back, completing the row would blank the three
    columns the check-point had already filled in."""
    from datetime import datetime

    cache = tmp_path / "cache"
    cache.mkdir()
    node_hash = _submitted_row(db, cache)
    submitted_at = datetime(2026, 1, 2, 3, 4, 5)
    db.update(node_hash, start_time=submitted_at, user="someone_else")
    _write_cache_entry(cache, node_hash, output=99, queue_id=4242, runtime=1151.5)

    widget._push_db_data()
    row_id = next(r["id"] for r in _rows(widget) if r["qualname"] == "Add")
    widget._cmd_db_recover(str(row_id))

    row = db.read(node_hash)
    assert row.start_time == submitted_at
    assert row.user == "someone_else"


def test_the_cpu_time_of_a_collected_job_is_the_job_s_own_runtime(widget, db, tmp_path):
    """Reading ``_o.h5`` takes milliseconds; the job took nineteen minutes.
    Timing the collection would record the wrong one of the two."""
    cache = tmp_path / "cache"
    cache.mkdir()
    node_hash = _submitted_row(db, cache)
    _write_cache_entry(cache, node_hash, output=99, queue_id=4242, runtime=1151.5)

    widget._push_db_data()
    row_id = next(r["id"] for r in _rows(widget) if r["qualname"] == "Add")
    widget._cmd_db_recover(str(row_id))

    assert db.read(node_hash).cpu_time == pytest.approx(1151.5)


def test_an_output_file_without_a_runtime_leaves_the_cpu_time_alone(
    widget, db, tmp_path
):
    """The only other number available is submission-to-collection, and a job
    collected the next morning would read as fourteen hours of work."""
    cache = tmp_path / "cache"
    cache.mkdir()
    node_hash = _submitted_row(db, cache)
    _write_cache_entry(cache, node_hash, output=99, queue_id=4242)

    widget._push_db_data()
    row_id = next(r["id"] for r in _rows(widget) if r["qualname"] == "Add")
    widget._cmd_db_recover(str(row_id))

    assert db.read(node_hash).cpu_time is None


def test_a_checkpoint_row_with_no_user_falls_back_to_whoever_collects(
    widget, db, tmp_path
):
    """Rows written before the user was recorded at submission time still end up
    attributed to a person rather than to nobody."""
    import getpass

    cache = tmp_path / "cache"
    cache.mkdir()
    node_hash = _submitted_row(db, cache)
    assert db.read(node_hash).user is None
    _write_cache_entry(cache, node_hash, output=99, queue_id=4242)

    widget._push_db_data()
    row_id = next(r["id"] for r in _rows(widget) if r["qualname"] == "Add")
    widget._cmd_db_recover(str(row_id))

    assert db.read(node_hash).user == getpass.getuser()
