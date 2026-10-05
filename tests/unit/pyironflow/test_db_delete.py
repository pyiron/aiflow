"""
Unit tests for the two halves of deleting a database row from the GUI.

Deletion is irreversible for the stored outputs, so the button only ever shows
a plan and a second, explicit click carries it out.  These tests cover that
split: that the preview touches nothing, that the confirmation is single-use,
and that it can only ever delete a subset of what was shown.
"""

import getpass
import json

import pandas as pd

from pyironflow.flow_widget import PyironFlowWidget
from pyironflow.reactflow import ReactFlowWidget

#: Rows are owned by whoever is running the tests, because the widget asks
#: getpass for the owner and protects anything belonging to someone else.
OWNER = getpass.getuser()


def h(name: str) -> str:
    return name * (64 // len(name)) + name[: 64 % len(name)]


class FakeDB:
    """Just enough database to plan and perform a deletion."""

    def __init__(self, rows, storage_path):
        self.rows = rows
        self.storage_path = storage_path
        self.deleted = []

    def delete(self, node_hash):
        self.deleted.append(node_hash)
        self.rows = [r for r in self.rows if r["hash"] != node_hash]


def _row(name, *, deps=(), user=OWNER, status=None, output_path=None):
    inputs = {f"in{i}": f"{h(d)}@out" for i, d in enumerate(deps)}
    return {
        "hash": h(name),
        "qualname": name.capitalize(),
        "module": "pyiron_nodes.test",
        "inputs": inputs,
        "connected_inputs": list(inputs),
        "executor": None,
        "master_hash": None,
        "definition": None,
        "status": status,
        "user": user,
        "output_path": output_path,
    }


def _widget(tmp_path, rows):
    widget = PyironFlowWidget(
        workflow_path=str(tmp_path),
        nodes_path="pyiron_nodes",
        flow_widget=ReactFlowWidget(),
    )
    db = FakeDB(rows, tmp_path)
    widget.db = db
    widget._db_table_dataframe = lambda: pd.DataFrame(db.rows)
    widget._push_db_data = lambda *a, **kw: None
    return widget, db


def _output(widget):
    return json.loads(widget.flow_widget.output_mime)[0]["data"]


def _log(widget):
    return [
        (e["level"], e["message"])
        for e in json.loads(widget.flow_widget.log_data or "[]")
    ]


def _token(widget):
    return widget._pending_deletion["token"]


# --------------------------------------------------------------------------- #
#  The preview                                                                #
# --------------------------------------------------------------------------- #


def test_the_preview_deletes_nothing(tmp_path):
    rows = [_row("a", deps=["b"]), _row("b")]
    widget, db = _widget(tmp_path, rows)

    widget.dispatch_command("db_delete_node", "0")

    assert db.deleted == []
    shown = _output(widget)
    assert "## Delete 'A'" in shown
    assert "**2 rows**" in shown
    # And it offers the second click.
    assert 'data-pf-cmd="db_delete_confirm"' in shown


def test_the_preview_keeps_a_shared_dependency(tmp_path):
    rows = [_row("a", deps=["b"]), _row("b"), _row("d", deps=["b"])]
    widget, _ = _widget(tmp_path, rows)

    widget.dispatch_command("db_delete_node", "0")

    shown = _output(widget)
    assert "every dependency is still in use" in shown
    assert "still used by D" in shown


def test_an_out_of_range_row_is_reported(tmp_path):
    widget, db = _widget(tmp_path, [_row("a")])

    widget.dispatch_command("db_delete_node", "7")

    assert db.deleted == []
    assert any("out of range" in m for _, m in _log(widget))


def test_without_a_database_nothing_happens(tmp_path):
    widget, _ = _widget(tmp_path, [_row("a")])
    widget.db = None

    widget.dispatch_command("db_delete_node", "0")

    assert any("no database connected" in m for _, m in _log(widget))


# --------------------------------------------------------------------------- #
#  The confirmation                                                           #
# --------------------------------------------------------------------------- #


def test_confirming_deletes_the_planned_rows_and_their_files(tmp_path):
    output = tmp_path / "a.hdf5"
    output.write_bytes(b"x")
    rows = [_row("a", deps=["b"], output_path=str(output)), _row("b")]
    widget, db = _widget(tmp_path, rows)
    widget.dispatch_command("db_delete_node", "0")

    widget.dispatch_command("db_delete_confirm", _token(widget))

    assert set(db.deleted) == {h("a"), h("b")}
    assert not output.exists()
    assert any("deleted 2 row(s)" in m for _, m in _log(widget))
    # The plan it replaces is gone, so the panel has to show the outcome.
    shown = _output(widget)
    assert "## Deleted 2 rows" in shown
    assert h("a")[:12] in shown
    assert 'data-pf-cmd="db_delete_confirm"' not in shown


def test_the_outcome_reports_rows_that_were_spared(tmp_path):
    rows = [_row("a", deps=["b"]), _row("b")]
    widget, db = _widget(tmp_path, rows)
    widget.dispatch_command("db_delete_node", "0")
    db.rows = db.rows + [_row("late", deps=["b"])]

    widget.dispatch_command("db_delete_confirm", _token(widget))

    shown = _output(widget)
    assert "## Deleted 1 row" in shown
    assert "1 row in the plan turned out to be needed" in shown


def test_a_wrong_token_deletes_nothing(tmp_path):
    widget, db = _widget(tmp_path, [_row("a")])
    widget.dispatch_command("db_delete_node", "0")

    widget.dispatch_command("db_delete_confirm", "not-the-token")

    assert db.deleted == []
    assert any("expired" in m for _, m in _log(widget))
    # Said on screen too, not only in the log: a refusal that leaves the plan
    # on display is indistinguishable from a button that does nothing.
    assert "Nothing to delete" in _output(widget)


def test_the_token_is_single_use(tmp_path):
    rows = [_row("a"), _row("b")]
    widget, db = _widget(tmp_path, rows)
    widget.dispatch_command("db_delete_node", "0")
    token = _token(widget)
    widget.dispatch_command("db_delete_confirm", token)

    # A second click on the same link — e.g. scrolled back to — must not
    # delete anything else.
    widget.dispatch_command("db_delete_confirm", token)

    assert db.deleted == [h("a")]
    assert any("expired" in m for _, m in _log(widget))


def test_confirming_without_a_plan_is_harmless(tmp_path):
    widget, db = _widget(tmp_path, [_row("a")])

    widget.dispatch_command("db_delete_confirm", "anything")

    assert db.deleted == []


def test_a_dependency_that_became_needed_is_dropped_from_the_plan(tmp_path):
    # The plan says a and b go; before the confirmation lands, another
    # workflow starts using b.  b must survive, and only b must drop out.
    rows = [_row("a", deps=["b"]), _row("b")]
    widget, db = _widget(tmp_path, rows)
    widget.dispatch_command("db_delete_node", "0")
    db.rows = db.rows + [_row("late", deps=["b"])]

    widget.dispatch_command("db_delete_confirm", _token(widget))

    assert db.deleted == [h("a")]
    assert any("the plan changed" in m for _, m in _log(widget))


def test_nothing_outside_the_shown_plan_is_ever_deleted(tmp_path):
    # b is shared at preview time, so the plan is just a.  Even if the sharer
    # disappears afterwards and b becomes collectable, it was not agreed to.
    rows = [_row("a", deps=["b"]), _row("b"), _row("d", deps=["b"])]
    widget, db = _widget(tmp_path, rows)
    widget.dispatch_command("db_delete_node", "0")
    db.rows = [r for r in db.rows if r["hash"] != h("d")]

    widget.dispatch_command("db_delete_confirm", _token(widget))

    assert db.deleted == [h("a")]


def test_an_unfinished_dependency_survives_the_whole_flow(tmp_path):
    rows = [_row("a", deps=["b"]), _row("b", status="Submitted")]
    widget, db = _widget(tmp_path, rows)
    widget.dispatch_command("db_delete_node", "0")

    widget.dispatch_command("db_delete_confirm", _token(widget))

    assert db.deleted == [h("a")]


def test_a_colleagues_dependency_is_never_collected(tmp_path):
    # The table is shared, so a row belonging to someone else is not ours to
    # tidy up even when nothing in our own table still points at it.
    rows = [_row("a", deps=["b"]), _row("b", user="someone_else")]
    widget, db = _widget(tmp_path, rows)
    widget.dispatch_command("db_delete_node", "0")

    assert "owned by someone_else" in _output(widget)

    widget.dispatch_command("db_delete_confirm", _token(widget))

    assert db.deleted == [h("a")]


def test_a_stale_output_file_in_the_default_location_is_removed(tmp_path):
    # Nothing records this path, but the engine probes it for a cache hit, so
    # leaving it behind would make the deleted node still look cached.
    stale = tmp_path / f"{h('a')}.hdf5"
    stale.write_bytes(b"x")
    widget, db = _widget(tmp_path, [_row("a")])
    widget.dispatch_command("db_delete_node", "0")

    widget.dispatch_command("db_delete_confirm", _token(widget))

    assert db.deleted == [h("a")]
    assert not stale.exists()


# --------------------------------------------------------------------------- #
#  The working directory and the queue cache                                  #
# --------------------------------------------------------------------------- #


def _executor_row(name, cache_directory):
    r = _row(name)
    r["qualname"] = "SlurmExecutor"
    r["inputs"] = {"cache_directory": str(cache_directory)}
    r["connected_inputs"] = []
    return r


def test_confirming_takes_the_working_directory_and_the_h5_files_with_it(tmp_path):
    """The gigabytes live here, and nothing else ever clears them away: a row
    deleted on its own leaves its trajectory unreachable rather than gone."""
    cache = tmp_path / "cache"
    work = cache / h("a")
    work.mkdir(parents=True)
    (work / "dump.out").write_bytes(b"x" * 1000)
    (cache / f"{h('a')}_i.h5").write_bytes(b"i")
    (cache / f"{h('a')}_o.h5").write_bytes(b"o")

    node = _row("a")
    node["executor"] = h("e")
    widget, db = _widget(tmp_path, [node, _executor_row("e", cache)])

    widget._cmd_db_delete_node("0")
    widget._cmd_db_delete_confirm(_token(widget))

    assert not work.exists()
    assert not (cache / f"{h('a')}_o.h5").exists()
    assert not (cache / f"{h('a')}_i.h5").exists()
    assert h("a") in db.deleted


def test_the_preview_says_the_working_directory_goes_before_anything_is_touched(
    tmp_path,
):
    cache = tmp_path / "cache"
    work = cache / h("a")
    work.mkdir(parents=True)
    (work / "dump.out").write_bytes(b"x" * 2_000_000)

    node = _row("a")
    node["executor"] = h("e")
    widget, db = _widget(tmp_path, [node, _executor_row("e", cache)])

    widget._cmd_db_delete_node("0")
    text = _output(widget)

    assert "working directories and queue cache files" in text
    assert "2.0 MB" in text
    assert "working\ndirectories" in text or "working directories" in text
    # Still a preview: nothing has been removed.
    assert work.exists()
    assert db.deleted == []


def test_the_log_says_how_much_disk_the_deletion_freed(tmp_path):
    cache = tmp_path / "cache"
    work = cache / h("a")
    work.mkdir(parents=True)
    (work / "dump.out").write_bytes(b"x" * 1_500_000)

    node = _row("a")
    node["executor"] = h("e")
    widget, _ = _widget(tmp_path, [node, _executor_row("e", cache)])

    widget._cmd_db_delete_node("0")
    widget._cmd_db_delete_confirm(_token(widget))

    assert any("1.5 MB" in message for _, message in _log(widget))
