"""Looking at a dead queue job from the GUI.

The engine refuses to re-submit a job that died (``QueueJobFailed``, see
``tests/unit/core/test_queue_failure.py``).  That refusal is only useful if the
user can then find out *what happened*, and the four surfaces for that all live
here: the run report, the Database panel's 🔍 job report and its peek into the
working directory, its ↻ Retry, and the bulk **Collect ready** that finishes the
rows whose jobs finished hours ago.

What these tests pin down is the difference between news and a crash.  A job
killed for running out of memory is not a bug in this run, so the Output panel
gets the scheduler's verdict and not a Python traceback; Retry clears the way
for a new submission but never starts one; and collecting twenty finished
results must not open twenty canvases.

The database is the in-memory stand-in from ``test_db_recover``, and ``squeue``
and ``sacct`` are faked, so none of this needs a cluster.
"""

import json
import os
import pathlib
import types

import pytest

from aiflow.core import NodeStatus, Workflow
from aiflow.core.remote_cache import QueueJobFailed

from fixtures.nodes import Add, Mul
from test_db_recover import (  # noqa: E402 - sibling test module, not a package
    FakeDB,
    _rows,
    _submitted_row,
    _write_cache_entry,
)

pytest.importorskip("executorlib.standalone.hdf")
pytest.importorskip("aiflow.database")


#: What ``sacct`` remembers about the job that started all this.
OOM = {
    "job_id": "4242",
    "state": "OUT_OF_MEMORY",
    "exit_code": "0:125",
    "elapsed": "03:10:41",
    "req_mem": "3G",
    "max_rss": "929852K",
    "failed": True,
}


@pytest.fixture
def queue(monkeypatch):
    """The scheduler, as far as these tests are concerned.

    ``queue["status"]`` stands in for ``squeue`` and ``queue["history"]`` for
    ``sacct``; both start out saying the job is alive and unremembered.  Without
    this the tests would ask the machine they happen to run on, which may have a
    real job 4242.
    """
    from aiflow.core import remote_cache

    state = {"status": "running", "history": {}}
    original = remote_cache.queue_status_for

    def patched(cache_directory, node_hash):
        report = original(cache_directory, node_hash)
        if report["queue_id"] is not None:
            report["queue_status"] = state["status"]
        return report

    monkeypatch.setattr(remote_cache, "queue_status_for", patched)
    monkeypatch.setattr(
        remote_cache, "job_history", lambda *a, **k: dict(state["history"])
    )
    return state


def dead(queue):
    """Make the fake scheduler report the job as killed for its memory use."""
    queue["status"] = "gone"
    queue["history"] = dict(OOM)


def working_directory(cache, node_hash, stderr="slurmstepd: out of memory\n"):
    """The directory executorlib gives a compute job, with its stderr in it."""
    directory = cache / node_hash
    directory.mkdir(exist_ok=True)
    (directory / "error.out").write_text(stderr)
    (directory / "time.out").write_text("starting up\n")
    (directory / "run_queue.sh").write_text("#!/bin/bash\n#SBATCH --mem=3G\n")
    return directory


# --------------------------------------------------------------------------
# The run report
# --------------------------------------------------------------------------


@pytest.fixture
def chain(tmp_path):
    """A widget over ``a -> b -> c``, as in ``test_run_submitted``."""
    from aiflow.gui.flow_widget import PyironFlowWidget
    from aiflow.gui.reactflow import ReactFlowWidget

    wf = Workflow("chain")
    wf.a = Add(x=1, y=2)
    wf.b = Mul(x=wf.a, y=10)
    wf.c = Add(x=wf.b, y=1)

    return PyironFlowWidget(
        workflow_path=str(tmp_path),
        nodes_path="pyiron_nodes",
        wf=wf,
        flow_widget=ReactFlowWidget(),
    )


def join_run(widget, timeout: float = 30.0):
    thread = widget._run_thread
    assert thread is not None, "the run command did not start a worker thread"
    thread.join(timeout)
    assert not thread.is_alive(), "the run did not finish"


def fail_node(widget, label: str, *, non_modal: bool, queue_id=22884092):
    """Make node *label* behave like a node whose last job died.

    Raising from the node function is what ``run_on_executor``'s guard does once
    it has established that the recorded job left no result, so the GUI sees the
    real signal without a cluster behind it.
    """
    report = {
        "label": label,
        "node_hash": "cea7ea59" + "0" * 56,
        "cache_directory": "/tmp/cache",
        "queue_id": queue_id,
        "queue_status": "gone",
        "result_ready": False,
        "runtime": None,
        "working_directory": f"/tmp/cache/cea7ea59{'0' * 56}",
        "files": [],
        "history": dict(OOM),
        "verdict": "failed",
        "state": "OUT_OF_MEMORY",
        "stderr": None,
        "stdout": None,
    }

    def died(**kwargs):
        raise QueueJobFailed(label=label, report=report, non_modal=non_modal)

    widget.graph.nodes[label].func = died


def test_a_dead_job_is_reported_as_news_not_as_a_crash(chain):
    """A modal run over a dead job: the verdict, not a traceback."""
    fail_node(chain, "b", non_modal=False)

    chain._dispatch_node_command("run", "c")
    join_run(chain)

    bundle = json.loads(chain.flow_widget.output_mime or "[]")
    assert bundle, "nothing was written to the Output panel"
    data = bundle[0]["data"]
    assert not bundle[0]["metadata"].get("error")
    assert data.startswith("⛔")
    assert "22884092" in data
    assert "OUT_OF_MEMORY" in data
    assert "'b'" in data
    # Where to look next, and how to see the rest.
    assert "working directory:" in data
    assert "Queue" in data
    assert "Traceback" not in data


def test_a_dead_job_in_a_non_modal_run_names_what_it_blocked(chain):
    """``wf.run(wait=False)`` returns; the report says what did not run."""
    fail_node(chain, "b", non_modal=True)

    chain._dispatch_node_command("run", "c")
    join_run(chain)

    data = json.loads(chain.flow_widget.output_mime or "[]")[0]["data"]
    assert data.startswith("⛔")
    assert "'c'" in data, "the node left un-run behind the dead one is not named"

    assert chain.graph.nodes["a"].last_run_status == NodeStatus.SUCCESS
    assert chain.graph.nodes["b"].last_run_status == NodeStatus.FAILED
    assert chain.graph.nodes["c"].last_run_status == NodeStatus.NOT_RUN

    entries = json.loads(chain.flow_widget.log_data or "[]")
    assert "error" not in {e["level"] for e in entries}
    assert any("OUT_OF_MEMORY" in e.get("message", "") for e in entries)


# --------------------------------------------------------------------------
# The Database panel
# --------------------------------------------------------------------------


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


@pytest.fixture
def cache(tmp_path):
    directory = tmp_path / "cache"
    directory.mkdir()
    return directory


def row_id(widget, qualname="Add"):
    widget._push_db_data()
    return str(next(r["id"] for r in _rows(widget) if r["qualname"] == qualname))


def panel_text(widget) -> str:
    bundle = json.loads(widget.flow_widget.output_mime or "[]")
    assert bundle, "nothing was written to the Output panel"
    return bundle[0]["data"]


def logs(widget) -> list:
    return json.loads(widget.flow_widget.log_data or "[]")


def test_the_panel_says_how_a_gone_job_ended(widget, db, cache, queue):
    """ "gone" covers "finished at noon" and "killed": the column must not."""
    node_hash = _submitted_row(db, cache)
    _write_cache_entry(cache, node_hash, queue_id=4242)
    dead(queue)

    widget._push_db_data()

    row = next(r for r in _rows(widget) if r["qualname"] == "Add")
    assert row["queue_status"] == "gone"
    assert row["final_state"] == "OUT_OF_MEMORY"


def test_the_job_report_tells_the_whole_story(widget, db, cache, queue):
    """The 🔍 button: state, numbers, files, and the tail of error.out."""
    node_hash = _submitted_row(db, cache)
    _write_cache_entry(cache, node_hash, queue_id=4242)
    working_directory(cache, node_hash)
    dead(queue)

    widget._cmd_db_job_info(row_id(widget))

    text = panel_text(widget)
    assert "ended without writing a result" in text
    assert "4242" in text
    assert "OUT_OF_MEMORY" in text
    # The numbers that say *which* limit to raise before retrying.
    assert "requested 3G, used 929852K" in text
    assert str(cache / node_hash) in text
    assert "error.out" in text
    assert "slurmstepd: out of memory" in text

    assert any(
        e["level"] == "info" and "OUT_OF_MEMORY" in e["message"] for e in logs(widget)
    )


def test_a_file_in_the_working_directory_can_be_read_from_the_panel(
    widget, db, cache, queue
):
    """The peek: named file, bounded read, no need to leave the GUI."""
    node_hash = _submitted_row(db, cache)
    _write_cache_entry(cache, node_hash, queue_id=4242)
    working_directory(cache, node_hash)
    dead(queue)

    widget._cmd_db_job_file(f"{row_id(widget)}:run_queue.sh")

    text = panel_text(widget)
    assert "#SBATCH --mem=3G" in text
    assert "run_queue.sh" in text


def test_a_file_outside_the_working_directory_is_refused(widget, db, cache, queue):
    """A file name from the listing is a name, never a path."""
    node_hash = _submitted_row(db, cache)
    _write_cache_entry(cache, node_hash, queue_id=4242)
    working_directory(cache, node_hash)

    widget._cmd_db_job_file(f"{row_id(widget)}:../../etc/passwd")

    assert any(e["level"] == "warning" for e in logs(widget))
    assert json.loads(widget.flow_widget.output_mime or "[]") == []


# --------------------------------------------------------------------------
# Opening a file out of the report
# --------------------------------------------------------------------------


def still_running(widget, label="Lammps"):
    """Make the widget believe a run is in flight, as a modal submission does.

    ``wf.run()`` on a Slurm executor blocks in ``submit_and_wait`` for the whole
    queue wait, so the run thread stays alive for hours while the job sits in
    the queue — which is precisely when the report's file links are wanted.
    """
    widget._run_thread = types.SimpleNamespace(is_alive=lambda: True)
    widget._run_label = label


def test_a_file_link_in_the_report_shows_the_file(widget, db, cache, queue):
    """The links in the file table go through ``open_workflow_file``."""
    node_hash = _submitted_row(db, cache)
    _write_cache_entry(cache, node_hash, queue_id=4242)
    wd = working_directory(cache, node_hash)

    widget.dispatch_command("open_workflow_file", str(wd / "run_queue.sh"))

    text = panel_text(widget)
    assert "#SBATCH --mem=3G" in text
    assert "run_queue.sh" in text


def test_a_file_can_still_be_read_while_the_job_is_out(widget, db, cache, queue):
    """The bug: a modal run blocked the command that opens the file links.

    Reading ``error.out`` or ``log.lammps`` of a job that has not come back is
    the one thing the report is for, and it must not need a Stop first.
    """
    node_hash = _submitted_row(db, cache)
    _write_cache_entry(cache, node_hash, queue_id=4242)
    wd = working_directory(cache, node_hash, stderr="step 1000 of 1000000\n")
    still_running(widget)

    widget.dispatch_command("open_workflow_file", str(wd / "error.out"))

    assert "step 1000 of 1000000" in panel_text(widget)


def test_a_workflow_is_still_not_loaded_onto_a_busy_canvas(widget, tmp_path):
    """The half of the command that a run does have to be protected from."""
    source = tmp_path / "workflow.py"
    source.write_text('from aiflow.core import Workflow\n\nwf = Workflow("loaded")\n')
    opened = []
    widget._open_graph_in_new_tab = lambda graph: opened.append(graph)
    still_running(widget, "Add")

    widget.dispatch_command("open_workflow_file", str(source))

    assert opened == []
    assert any(
        e["level"] == "warning" and "press Stop first" in e["message"]
        for e in logs(widget)
    )


def test_a_huge_file_is_not_read_into_the_kernel_to_show_its_head(
    widget, db, cache, queue, monkeypatch
):
    """``dump.out`` runs to gigabytes; only the first 64 kB are ever shown.

    Reading the whole of one to slice the head off stalls the GUI, which from
    the outside is indistinguishable from a link that does nothing.
    """
    node_hash = _submitted_row(db, cache)
    _write_cache_entry(cache, node_hash, queue_id=4242)
    wd = working_directory(cache, node_hash)
    (wd / "dump.out").write_text("x" * 200_000)

    monkeypatch.setattr(
        pathlib.Path,
        "read_bytes",
        lambda self: pytest.fail(f"{self.name} was read whole"),
    )

    widget.dispatch_command("open_workflow_file", str(wd / "dump.out"))

    text = panel_text(widget)
    assert "truncated" in text
    assert len(text) < 100_000


def test_an_empty_file_says_so(widget, db, cache, queue):
    """A job that wrote nothing to ``error.out`` is good news, not a blank page."""
    node_hash = _submitted_row(db, cache)
    _write_cache_entry(cache, node_hash, queue_id=4242)
    wd = working_directory(cache, node_hash, stderr="")

    widget.dispatch_command("open_workflow_file", str(wd / "error.out"))

    assert "empty file" in panel_text(widget)


# --------------------------------------------------------------------------
# Refreshing the report
# --------------------------------------------------------------------------


def test_the_report_carries_a_refresh_link_under_its_headline(widget, db, cache, queue):
    """A job still in the queue is a page the user comes back to.

    Going back to the Database panel and pressing 🔍 again is the same question
    asked the long way round, so the report offers it directly — and near the
    top, because the foot of a report can be two log tails further down.
    """
    node_hash = _submitted_row(db, cache)
    _write_cache_entry(cache, node_hash, queue_id=4242)
    working_directory(cache, node_hash)

    widget._cmd_db_job_info(row_id(widget))

    text = panel_text(widget)
    assert "still in the queue" in text
    assert f'data-pf-cmd="db_job_refresh" data-pf-arg="{node_hash}"' in text
    # Above the body, not at the end of it.
    assert text.index("db_job_refresh") < text.index("working directory")
    # A refresh that changes nothing still has to show that it happened.
    assert "checked" in text


def test_refreshing_shows_what_changed_since(widget, db, cache, queue):
    """The point of the link: the verdict is re-read, not re-displayed."""
    node_hash = _submitted_row(db, cache)
    _write_cache_entry(cache, node_hash, queue_id=4242)
    working_directory(cache, node_hash)

    widget._cmd_db_job_info(row_id(widget))
    assert "still in the queue" in panel_text(widget)

    dead(queue)
    widget._cmd_db_job_refresh(node_hash)

    text = panel_text(widget)
    assert "ended without writing a result" in text
    assert "OUT_OF_MEMORY" in text


def test_refreshing_needs_no_panel_row(widget, db, cache, queue):
    """The hash is the handle, so a report opened from the canvas refreshes too.

    ``_last_job_report`` covers the ordinary click; this is the fallback, with
    the database asked where the node's cache is.
    """
    node_hash = _submitted_row(db, cache)
    _write_cache_entry(cache, node_hash, queue_id=4242)
    working_directory(cache, node_hash)

    widget._last_job_report = None
    widget._cmd_db_job_refresh(node_hash)

    assert "still in the queue" in panel_text(widget)


def test_refreshing_a_job_the_database_has_forgotten_is_not_a_crash(widget, db):
    """A link in a report that has outlived its row: say so, show nothing."""
    widget._last_job_report = None
    widget._cmd_db_job_refresh("f" * 64)

    assert json.loads(widget.flow_widget.output_mime or "[]") == []
    assert any(e["level"] in ("warning", "error") for e in logs(widget))


# --------------------------------------------------------------------------
# Collect ready
# --------------------------------------------------------------------------


def test_collect_ready_completes_the_finished_rows_and_leaves_the_rest(
    widget, db, cache, queue, monkeypatch
):
    """The second half of the complaint: results on disk, rows still Submitted."""
    done_hash = _submitted_row(db, cache, x=1, y=2)
    _write_cache_entry(cache, done_hash, output=3, queue_id=4242)
    out_hash = _submitted_row(db, cache, x=17, y=25)
    _write_cache_entry(cache, out_hash, queue_id=4243)

    tabs = []
    monkeypatch.setattr(
        widget, "_open_graph_in_new_tab", lambda graph: tabs.append(graph)
    )

    widget._cmd_db_collect_ready()

    assert db.read(done_hash).status is None
    assert db.read(done_hash).output_path is not None
    assert db.read(out_hash).status == "Submitted"
    assert db.read(out_hash).output_path is None
    assert tabs == [], "collecting in bulk must not open a canvas per row"
    assert any("collected 1 result" in e["message"] for e in logs(widget))


def test_collect_ready_says_so_when_there_is_nothing_to_collect(
    widget, db, cache, queue
):
    node_hash = _submitted_row(db, cache)
    _write_cache_entry(cache, node_hash, queue_id=4242)

    widget._cmd_db_collect_ready()

    assert db.read(node_hash).status == "Submitted"
    assert any("nothing to collect" in e["message"] for e in logs(widget))


# --------------------------------------------------------------------------
# Retry
# --------------------------------------------------------------------------


def test_retry_clears_the_dead_job_but_submits_nothing(widget, db, cache, queue):
    """Retry is the clearing, never the run: a click must not cost three hours."""
    node_hash = _submitted_row(db, cache)
    _write_cache_entry(cache, node_hash, queue_id=4242)
    working_directory(cache, node_hash)
    dead(queue)

    widget._cmd_db_retry(row_id(widget))

    # Submittable again...
    assert not os.path.exists(cache / f"{node_hash}_i.h5")
    # ...without having lost why the last attempt died...
    archive = cache / f"{node_hash}.failed-4242"
    assert (archive / "error.out").read_text() == "slurmstepd: out of memory\n"
    # ...and with the attempt written down where the next reader will find it.
    history = json.loads((cache / f"{node_hash}_history.json").read_text())
    assert [entry["state"] for entry in history] == ["OUT_OF_MEMORY"]

    message = next(e["message"] for e in logs(widget) if e["level"] == "info")
    assert "cleared" in message
    assert "press Run" in message


def test_retry_refuses_a_job_that_is_still_alive(widget, db, cache, queue):
    """Clearing a running job would orphan it and throw away its result."""
    node_hash = _submitted_row(db, cache)
    _write_cache_entry(cache, node_hash, queue_id=4242)
    working_directory(cache, node_hash)

    widget._cmd_db_retry(row_id(widget))

    assert os.path.exists(cache / f"{node_hash}_i.h5")
    assert (cache / node_hash).is_dir()
    assert any(
        e["level"] == "warning" and "nothing to clear" in e["message"]
        for e in logs(widget)
    )


def test_retry_refuses_a_result_that_is_only_waiting_to_be_collected(
    widget, db, cache, queue
):
    """The one mistake that would destroy a finished result."""
    node_hash = _submitted_row(db, cache)
    _write_cache_entry(cache, node_hash, output=3, queue_id=4242)
    dead(queue)

    widget._cmd_db_retry(row_id(widget))

    assert os.path.exists(cache / f"{node_hash}_o.h5")
    assert any("ready to collect" in e["message"] for e in logs(widget))
