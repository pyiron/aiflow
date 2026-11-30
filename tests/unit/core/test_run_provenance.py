"""What a run records about itself: who ran it, when, and for how long.

``store_node_in_database`` reads ``Node.run_info`` (start time, execution time
and user) straight off the node object, and the Database panel shows them as
the ``start_time``, ``cpu (s)`` and ``user`` columns.  A node that did not
finish — one sent to a queue, one that raised — still gets a row, so the two
attributes that *can* be known before the work is done have to be set before
it starts rather than after.

``queue_runtime`` is the other half: for a node that ran on a cluster, the
seconds that matter are the ones the compute job spent, not the ones spent
reading its result back out of the cache.
"""

import getpass

import pytest

from aiflow.core import RunInfo, Workflow
from fixtures.nodes import Add


def test_a_successful_run_records_all_three():
    wf = Workflow("ok")
    wf.a = Add(x=1, y=2)
    wf.run()

    assert wf.a.run_info.user == getpass.getuser()
    assert wf.a.run_info.start_time is not None
    assert wf.a.run_info.execution_time >= 0
    # Each node has its own: one that never ran records nothing.
    assert Add(x=1, y=2).run_info == RunInfo()


def test_the_user_is_recorded_even_when_the_node_raises():
    """A failed row with no user is a row nobody can be asked about."""
    node = Add(x=1, y=2)

    def boom():
        raise RuntimeError("no")

    node.execute = boom

    with pytest.raises(RuntimeError):
        node.run()

    assert node.run_info.user == getpass.getuser()
    assert node.run_info.start_time is not None


def test_the_user_is_recorded_before_a_submission_walks_away():
    """``NodeSubmitted`` is re-raised past the success path, so anything set
    after ``execute()`` never reaches the check-point row."""
    from aiflow.core.remote_cache import NodeSubmitted

    node = Add(x=1, y=2)

    def submitted():
        raise NodeSubmitted(
            label="a",
            node_hash="0" * 64,
            cache_directory="/nowhere",
            queue_id=1,
            resubmitted=True,
        )

    node.execute = submitted

    with pytest.raises(NodeSubmitted):
        node.run()

    assert node.run_info.user == getpass.getuser()
    assert node.run_info.start_time is not None


# --------------------------------------------------------------------------- #
#  queue_runtime                                                               #
# --------------------------------------------------------------------------- #


def test_queue_runtime_reads_the_job_s_own_seconds(tmp_path):
    hdf = pytest.importorskip("executorlib.standalone.hdf")
    from aiflow.core.remote_cache import queue_runtime

    key = "a" * 64
    hdf.dump(
        file_name=str(tmp_path / f"{key}_o.h5"),
        data_dict={"output": 3, "runtime": 2317.5},
    )

    assert queue_runtime(str(tmp_path), key) == pytest.approx(2317.5)


def test_queue_runtime_is_none_when_there_is_nothing_to_read(tmp_path):
    from aiflow.core.remote_cache import queue_runtime

    assert queue_runtime(str(tmp_path), "b" * 64) is None
    assert queue_runtime("", "b" * 64) is None
    assert queue_runtime(str(tmp_path), "") is None


def test_queue_runtime_is_none_when_the_output_file_does_not_carry_it(tmp_path):
    """An older executorlib, or a result that never came from a compute job."""
    hdf = pytest.importorskip("executorlib.standalone.hdf")
    from aiflow.core.remote_cache import queue_runtime

    key = "c" * 64
    hdf.dump(file_name=str(tmp_path / f"{key}_o.h5"), data_dict={"output": 3})

    assert queue_runtime(str(tmp_path), key) is None
