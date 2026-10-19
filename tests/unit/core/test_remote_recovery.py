"""A node that runs on a cluster must be findable again after the client dies.

Two things make that work, and these tests pin both:

* the executorlib cache key is aiflow's own node hash, so a re-run lands on the
  entry the dead run created rather than on a fresh one;
* the node is written to the database *before* it blocks, so the graph that
  produced it can be rebuilt without the notebook.

The third test group covers the trap in between: a check-point row has no
outputs, and the storage layer must not read that as "finished with nothing to
show for it".
"""

import concurrent.futures
import dataclasses

import pytest

from core import Workflow, as_function_node
from core.remote_cache import (
    executorlib_submit_kwargs,
    is_outstanding_submission,
    is_recoverable_executor,
    record_submission,
    recovery_hash,
)


@as_function_node("total")
def Add(a: int = 1, b: int = 2):
    total = a + b
    return total


@as_function_node
def Split(value: int = 4):
    low, high = 0, value
    return low, high


class FakeExecutorlibExecutor:
    """Quacks like ``executorlib.executor.base.BaseExecutor``.

    ``info`` and ``future_queue`` are the two properties every executorlib
    executor has and no ``concurrent.futures`` executor does — probing for them
    is how ``core`` recognises one without importing executorlib.
    """

    def __init__(self):
        self.calls = []
        self.future_queue = None

    @property
    def info(self):
        return {"executor_kwargs": {}}

    def submit(self, fn, *args, **kwargs):
        self.calls.append((fn, args, dict(kwargs)))
        resource_dict = kwargs.pop("resource_dict", None)
        self.last_resource_dict = resource_dict
        future = concurrent.futures.Future()
        future.set_result(fn(*args, **kwargs))
        return future


# --------------------------------------------------------------------------
# Recognising an executor we can recover from
# --------------------------------------------------------------------------


def test_a_thread_pool_gets_no_cache_key():
    """There is nothing to recover: the work dies with the interpreter."""
    node = Add()
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as executor:
        assert not is_recoverable_executor(executor)
        assert executorlib_submit_kwargs(node, executor) == {}


def test_a_plain_object_is_not_mistaken_for_an_executor():
    assert not is_recoverable_executor(object())
    assert not is_recoverable_executor(None)


def test_an_executorlib_executor_gets_a_cache_key():
    node = Add()
    kwargs = executorlib_submit_kwargs(node, FakeExecutorlibExecutor())
    assert "cache_key" in kwargs["resource_dict"]


# --------------------------------------------------------------------------
# The key itself — the property the whole design rests on
# --------------------------------------------------------------------------


def test_the_cache_key_is_the_node_hash():
    pyiron_database = pytest.importorskip("pyiron_database")
    node = Add(a=3, b=4)
    kwargs = executorlib_submit_kwargs(node, FakeExecutorlibExecutor())
    assert kwargs["resource_dict"]["cache_key"] == pyiron_database.get_hash(node)


def test_wiring_an_executor_does_not_change_the_cache_key():
    """The load-bearing property.

    The hash excludes the reserved ``executor`` port, so the key a node gets
    while running on SLURM is the same key it would have had running locally.
    If this ever stops being true, a recovered run silently recomputes instead
    of collecting what the queue already produced.
    """
    pytest.importorskip("pyiron_database")
    plain = Add(a=3, b=4)
    with_executor = Add(a=3, b=4, executor=FakeExecutorlibExecutor())

    assert (
        executorlib_submit_kwargs(with_executor, FakeExecutorlibExecutor())
        == executorlib_submit_kwargs(plain, FakeExecutorlibExecutor())
    )


def test_a_pinned_pre_execution_hash_wins():
    """A node that mutates its inputs must be filed under its pre-run identity."""
    node = Add()
    node._pre_exec_hash = "pinned"
    assert recovery_hash(node) == "pinned"
    assert executorlib_submit_kwargs(node, FakeExecutorlibExecutor()) == {
        "resource_dict": {"cache_key": "pinned"}
    }


def test_an_unhashable_node_still_runs_without_a_cache_key(monkeypatch):
    """Recovery is a bonus, never a precondition for running."""
    import pyiron_database

    def boom(*args, **kwargs):
        raise TypeError("cannot hash this")

    monkeypatch.setattr(pyiron_database, "get_hash", boom)
    node = Add()
    assert recovery_hash(node) is None
    assert executorlib_submit_kwargs(node, FakeExecutorlibExecutor()) == {}


# --------------------------------------------------------------------------
# Getting the key to the executor
# --------------------------------------------------------------------------


def test_the_resource_dict_reaches_submit():
    executor = FakeExecutorlibExecutor()
    wf = Workflow("recovery")
    wf.add = Add(a=2, b=5, executor=executor)
    wf.run()

    assert wf.add.outputs.total.value == 7
    assert "cache_key" in executor.calls[0][2]["resource_dict"]


def test_executor_level_settings_are_not_clobbered():
    """A per-task resource_dict must not wipe out partition/run_time_max.

    executorlib merges the two, filling only what the task did not set — so all
    aiflow may contribute is the one key it actually means to set.
    """
    node = Add()
    kwargs = executorlib_submit_kwargs(node, FakeExecutorlibExecutor())
    assert list(kwargs["resource_dict"]) == ["cache_key"]


def test_a_colliding_submit_kwarg_does_not_shadow_a_node_argument():
    from core.cancellation import submit_and_wait

    executor = FakeExecutorlibExecutor()
    result = submit_and_wait(
        executor,
        lambda a, b: (a, b),
        {"a": 1, "b": 2},
        label="n",
        submit_kwargs={"a": "hijacked", "resource_dict": {"cache_key": "k"}},
    )
    assert result == (1, 2)


# --------------------------------------------------------------------------
# The check-point row
# --------------------------------------------------------------------------


class FakeDB:
    """An InstanceDatabase that remembers what it was told, in order."""

    def __init__(self):
        self.rows = {}
        self.writes = []

    def create(self, node_data):
        self.writes.append(("create", node_data.hash, node_data.status))
        self.rows.setdefault(node_data.hash, node_data)
        return node_data.hash

    def read(self, hash):
        return self.rows.get(hash)

    def update(self, hash, **kwargs):
        self.writes.append(("update", hash, kwargs.get("status")))
        self.rows[hash] = dataclasses.replace(self.rows[hash], **kwargs)

    def delete(self, hash):
        self.rows.pop(hash, None)


def test_no_database_means_no_checkpoint_and_no_error():
    assert record_submission(Add(), db=None) is None


def test_a_checkpoint_records_the_node_as_submitted():
    pyiron_database = pytest.importorskip("pyiron_database")
    db = FakeDB()
    node = Add(a=1, b=1)

    written = record_submission(node, db=db)

    assert written == pyiron_database.get_hash(node)
    assert db.rows[written].status == pyiron_database.STATUS_SUBMITTED
    assert db.rows[written].output_path is None


def test_a_checkpoint_is_recognised_as_outstanding():
    pytest.importorskip("pyiron_database")
    db = FakeDB()
    node = Add()
    written = record_submission(node, db=db)
    assert is_outstanding_submission(db.read(written))


def test_a_finished_row_is_not_outstanding():
    pyiron_database = pytest.importorskip("pyiron_database")
    db = FakeDB()
    node = Add()
    written = pyiron_database.store_node_in_database(db, node)
    assert not is_outstanding_submission(db.read(written))
    assert not is_outstanding_submission(None)


def test_a_database_without_a_status_column_is_not_checkpointed():
    """A shared table nobody but its owner can ALTER.

    Writing an *unmarked* check-point row there would be worse than writing
    none: with no status to tell it apart, it is exactly the shape the storage
    layer reads as "already ran, nothing to restore", so the next run would skip
    the node and hand NotData downstream.
    """
    pytest.importorskip("pyiron_database")

    class OldSchemaDB(FakeDB):
        def has_column(self, name):
            return name != "status"

    db = OldSchemaDB()
    assert record_submission(Add(a=1, b=1), db=db) is None
    assert db.writes == []


def test_a_backend_that_does_not_advertise_its_columns_is_trusted():
    pytest.importorskip("pyiron_database")
    db = FakeDB()  # no has_column at all, like Neo4j
    assert record_submission(Add(a=1, b=1), db=db) is not None


def test_completion_overwrites_the_checkpoint_rather_than_being_dropped():
    """The ``on_conflict_do_nothing`` regression.

    ``create()`` is first-write-wins, which is right between two finished runs
    and wrong against a check-point: the completion write carries the outputs,
    and losing it would leave the node "submitted" forever with its results on
    disk and nothing pointing at them.
    """
    pyiron_database = pytest.importorskip("pyiron_database")
    db = FakeDB()
    node = Add(a=6, b=7)

    written = record_submission(node, db=db)
    node.run()
    pyiron_database.store_node_in_database(db, node, node_hash=written)

    assert len(db.rows) == 1
    assert db.rows[written].status is None
    assert [w[0] for w in db.writes] == ["create", "update"]


def test_a_second_finished_write_still_does_not_overwrite():
    """Unchanged behaviour where there is no check-point involved."""
    pyiron_database = pytest.importorskip("pyiron_database")
    db = FakeDB()
    node = Add(a=6, b=7)
    written = pyiron_database.store_node_in_database(db, node)
    pyiron_database.store_node_in_database(db, node)
    assert [w[0] for w in db.writes] == ["create", "create"]
    assert written in db.rows


def test_a_backend_without_update_falls_back_to_create():
    """Neo4j raises NotImplementedError; it must not take the run down with it."""
    pyiron_database = pytest.importorskip("pyiron_database")

    class NoUpdateDB(FakeDB):
        def update(self, hash, **kwargs):
            raise NotImplementedError

    db = NoUpdateDB()
    node = Add()
    written = record_submission(node, db=db)
    pyiron_database.store_node_in_database(db, node, node_hash=written)
    assert written in db.rows


# --------------------------------------------------------------------------
# The restore path must not mistake a check-point for a finished run
# --------------------------------------------------------------------------


def test_an_outstanding_submission_does_not_skip_execution(tmp_path):
    """Blocker B.

    A row with no ``output_path`` normally means "ran, had nothing storable",
    and the graph skips the node.  A check-point row looks identical apart from
    its status — and skipping it would report success while handing NotData
    downstream.  ``store=True`` because that is what puts the node on the DB
    restore path at all, and it is what a node you want to recover would have.
    """
    pytest.importorskip("pyiron_database")
    db = FakeDB()

    wf = Workflow("resume", db=db, storage_path=str(tmp_path))
    wf.add = Add(a=10, b=11, store=True)
    written = record_submission(wf.add, db=db)
    assert is_outstanding_submission(db.read(written))

    wf.run()

    assert wf.add.outputs.total.value == 21
    assert str(wf.add.last_run_status) != "LoadedFromCache"


def test_a_metadata_only_row_still_skips_execution():
    """The behaviour the check-point marker had to be careful not to break."""
    pyiron_database = pytest.importorskip("pyiron_database")
    db = FakeDB()

    node = Add(a=10, b=11)
    node.run()
    node_hash = pyiron_database.store_node_in_database(db, node)
    assert db.rows[node_hash].output_path is None
    assert not is_outstanding_submission(db.read(node_hash))


# --------------------------------------------------------------------------
# A row with no outputs must not stand in for a node that feeds others
# --------------------------------------------------------------------------


def test_a_metadata_only_row_does_not_starve_a_downstream_node(tmp_path):
    """The "Expected SimSetupBundle, got NoneType" report, in miniature.

    A row with no ``output_path`` used to skip its node unconditionally.  A
    skipped node produces nothing, so its consumer runs on an empty port and
    fails a long way from the cause.  Only a node nothing consumes may be
    skipped this way.
    """
    pyiron_database = pytest.importorskip("pyiron_database")
    db = FakeDB()

    wf = Workflow("starved", db=db, storage_path=str(tmp_path))
    wf.first = Add(a=2, b=3, store=True)
    wf.second = Add(a=wf.first.outputs.total, b=10)

    # A row for `first` that records the run but holds no outputs — what is
    # left behind when the output cannot be written to HDF5.
    first_hash = pyiron_database.store_node_in_database(db, wf.first)
    assert db.rows[first_hash].output_path is None

    wf.run()

    assert wf.first.outputs.total.value == 5
    assert wf.second.outputs.total.value == 15


def test_upstream_rows_of_a_checkpoint_are_marked_pending():
    """They belong to an unfinished run and must say so.

    Unmarked, they are indistinguishable from a finished node with nothing to
    show — which skips them on the next run — and, because ``create()`` is
    first-write-wins, they could never be completed afterwards either.
    """
    pyiron_database = pytest.importorskip("pyiron_database")
    db = FakeDB()

    wf = Workflow("pending")
    wf.first = Add(a=2, b=3)
    wf.second = Add(a=wf.first.outputs.total, b=10)

    written = record_submission(wf.second, db=db)

    upstream = [h for h in db.rows if h != written]
    assert upstream, "the upstream graph was not recorded"
    assert db.rows[written].status == pyiron_database.STATUS_SUBMITTED
    assert all(db.rows[h].status == pyiron_database.STATUS_PENDING for h in upstream)
    # Only the node that really is in the queue counts as outstanding.
    assert not any(is_outstanding_submission(db.rows[h]) for h in upstream)


def test_a_pending_upstream_row_is_completed_later_rather_than_dropped():
    """Same regression as the check-point row, one level up.

    Without this the upstream node keeps a metadata-only row for good: every
    later write hits ``on_conflict_do_nothing`` and its stored output is never
    recorded.
    """
    pyiron_database = pytest.importorskip("pyiron_database")
    db = FakeDB()

    wf = Workflow("complete_pending")
    wf.first = Add(a=2, b=3)
    wf.second = Add(a=wf.first.outputs.total, b=10)

    record_submission(wf.second, db=db)
    first_hash = pyiron_database.get_hash(wf.first)
    assert db.rows[first_hash].status == pyiron_database.STATUS_PENDING

    wf.first.run()
    pyiron_database.store_node_in_database(db, wf.first, node_hash=first_hash)

    assert db.rows[first_hash].status is None
    assert ("update", first_hash, None) in db.writes


# --------------------------------------------------------------------------
# Reading the queue back without an executor
# --------------------------------------------------------------------------


def _write_cache_entry(cache_directory, cache_key, *, output=None, queue_id=None):
    """Write the cache files executorlib's compute job would have written."""
    hdf = pytest.importorskip("executorlib.standalone.hdf")
    if queue_id is not None:
        hdf.dump(
            file_name=str(cache_directory / f"{cache_key}_i.h5"),
            data_dict={"queue_id": queue_id},
        )
    if output is not None:
        hdf.dump(
            file_name=str(cache_directory / f"{cache_key}_o.h5"),
            data_dict={"output": output},
        )


def test_a_result_the_compute_job_wrote_is_read_back(tmp_path):
    """The half of recovery that needs no executor and no queue."""
    from core.remote_cache import collect_from_cache

    _write_cache_entry(tmp_path, "abc123", output=42, queue_id=7)
    assert collect_from_cache(str(tmp_path), "abc123") == (True, 42)


def test_a_job_that_has_not_written_yet_is_not_ready(tmp_path):
    """An input file with no output: submitted, still running."""
    from core.remote_cache import collect_from_cache

    _write_cache_entry(tmp_path, "abc123", queue_id=7)
    assert collect_from_cache(str(tmp_path), "abc123") == (False, None)


def test_an_unknown_cache_key_reports_rather_than_raises(tmp_path):
    """executorlib raises FileNotFoundError; a report has nothing to report."""
    from core.remote_cache import collect_from_cache

    assert collect_from_cache(str(tmp_path), "nothing_here") == (False, None)
    assert collect_from_cache("", "abc123") == (False, None)


def test_the_queue_report_says_what_is_on_disk(tmp_path):
    """pysqa may be absent or know nothing; the file half still answers."""
    from core.remote_cache import queue_status_for

    _write_cache_entry(tmp_path, "abc123", queue_id=7)
    report = queue_status_for(str(tmp_path), "abc123")
    assert report["queue_id"] == 7
    assert report["result_ready"] is False

    _write_cache_entry(tmp_path, "abc123", output=42)
    assert queue_status_for(str(tmp_path), "abc123")["result_ready"] is True


def test_the_queue_report_is_shaped_the_same_when_it_knows_nothing():
    """Callers render a table off these keys; they are always there."""
    from core.remote_cache import queue_status_for

    assert set(queue_status_for("", "")) == {
        "queue_id",
        "queue_status",
        "result_ready",
        "runtime",
    }


def test_a_forgotten_job_does_not_block_a_re_run(tmp_path):
    """A check-point row outlives a cancelled job.

    Refusing to run because of one would strand the node for good, so a
    submission only counts as live while the queue or the cache says so.
    """
    pytest.importorskip("pyiron_database")
    from core.remote_cache import live_submission

    db = FakeDB()
    node = Add(a=1, b=1)
    record_submission(node, db=db)
    # No cache directory recorded, nothing on disk, no job.
    assert live_submission(node, db=db) is None


def test_a_node_whose_result_is_already_in_the_cache_is_not_recomputed(tmp_path):
    """The whole point of A4: hours of queue time must not be thrown away."""
    pyiron_database = pytest.importorskip("pyiron_database")
    from core.remote_cache import live_submission

    db = FakeDB()
    # In a workflow, because that is where the node finds its database — the
    # same way a graph rebuilt from the database would.
    wf = Workflow("live", db=db)
    wf.n = Add(a=1, b=1)
    node = wf.n
    written = record_submission(node, db=db)
    _write_cache_entry(tmp_path, written, output=2, queue_id=7)

    # Stand in for the executor node's row, which is where the cache
    # directory is recorded at submission time.
    db.rows[written] = dataclasses.replace(db.rows[written], executor="exec_hash")
    db.rows["exec_hash"] = dataclasses.replace(
        db.rows[written],
        hash="exec_hash",
        inputs={"cache_directory": str(tmp_path)},
        executor=None,
    )

    live = live_submission(node, db=db)
    assert live is not None
    assert live["result_ready"] is True
    assert live["cache_directory"] == str(tmp_path)

    with pytest.raises(ValueError, match="never collected"):
        node.run()


# --------------------------------------------------------------------------
# Defect 2: a workflow-level executor must not drop its outputs
# --------------------------------------------------------------------------


def test_a_remote_result_is_written_onto_the_local_ports():
    """``node.run`` executes on a *copy* of the node in another process.

    Its return value is the only channel back; discarding it leaves the local
    ports empty and every downstream node reading NotData, while the run still
    reports success.
    """
    from core.executor import _apply_remote_outputs

    node = Add(a=4, b=5)
    _apply_remote_outputs(node, 9)
    assert node.outputs.total.value == 9


@pytest.mark.slow
def test_outputs_reach_downstream_nodes_through_a_process_pool():
    """The end-to-end shape of defect 2, which nothing exercised before."""
    wf = Workflow("parallel")
    wf.first = Add(a=2, b=3)
    wf.second = Add(a=wf.first.outputs.total, b=10)

    with concurrent.futures.ProcessPoolExecutor(max_workers=2) as executor:
        wf.run(executor=executor)

    assert wf.first.outputs.total.value == 5
    assert wf.second.outputs.total.value == 15


def test_a_single_output_node_can_return_a_tuple():
    """One port, one value — even when that value happens to be a tuple."""
    from core.executor import _apply_remote_outputs

    node = Add(a=4, b=5)
    _apply_remote_outputs(node, (1, 2, 3))
    assert node.outputs.total.value == (1, 2, 3)


def test_a_mismatched_result_leaves_the_ports_alone():
    """Better the node's own ports than a guess at which value went where."""
    from core.executor import _apply_remote_outputs

    node = Split(value=5)
    node.run()
    _apply_remote_outputs(node, (1, 2, 3))
    assert (node.outputs.low.value, node.outputs.high.value) == (0, 5)
