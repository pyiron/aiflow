"""The cores and GPUs columns of the Database panel.

A row in the panel says what a node is and when it ran, but not how big the
machine behind it was — and "why did this take four hours" is usually a
question about size.  The numbers were in the database all along, one hop
away: a node's row names its executor, the executor's row names a
``SlurmAdvancedSettings`` row, and that is where ``threads_per_core`` and
``gpus_per_core`` live.  :func:`aiflow.core.remote_cache.resources_for` walks that
trail so no column has to be added to a table nobody here may ``ALTER``.

These tests pin both halves: the arithmetic of the walk (which is not simply
"read a field" — the honest core figure is ``cores × threads_per_core``,
because that is what executorlib hands to pysqa), and the panel rows carrying
the result.  The ``None`` cases matter as much as the numbers: a node that
never saw a cluster must say "—", not "1".
"""

import dataclasses

import pytest

from aiflow.core import Workflow
from aiflow.core.remote_cache import resources_for

from fixtures.nodes import Add


class FakeDB:
    """Enough of an InstanceDatabase for the panel: rows in, DataFrame out."""

    def __init__(self):
        from aiflow.database.instance_database.InstanceDatabase import (
            InstanceDatabase,
        )

        self.NodeData = InstanceDatabase.NodeData
        self.rows = {}
        self.order = []

    def create(self, node_data):
        if node_data.hash not in self.rows:
            self.order.append(node_data.hash)
        self.rows.setdefault(node_data.hash, node_data)
        return node_data.hash

    def read(self, hash):
        return self.rows.get(hash)

    def update(self, hash, **kwargs):
        self.rows[hash] = dataclasses.replace(self.rows[hash], **kwargs)

    def dataframe(self):
        import pandas as pd

        return pd.DataFrame([dataclasses.asdict(self.rows[h]) for h in self.order])


@pytest.fixture
def db():
    return FakeDB()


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


def _row(db, hash_, qualname, inputs):
    db.create(
        db.NodeData(
            hash=hash_,
            qualname=qualname,
            module="fixtures",
            version="0",
            connected_inputs=[],
            inputs=inputs,
            outputs=[],
            output_path=None,
        )
    )
    return hash_


def _slurm_executor(db, *, threads_per_core=1, gpus_per_core=0, cores=None):
    """A ``SlurmExecutor`` row wired to its settings the way submission writes it.

    The resource numbers sit on the *connected* ``SlurmAdvancedSettings`` row,
    reached through the ``"<hash>@output"`` string that a connected input is
    stored as — which is the hop that makes this worth a test.
    """
    advanced_hash = "advanced" + "a" * 56
    settings = {"threads_per_core": threads_per_core, "gpus_per_core": gpus_per_core}
    if cores is not None:
        settings["cores"] = cores
    _row(db, advanced_hash, "SlurmAdvancedSettings", settings)

    executor_hash = "executor" + "0" * 56
    _row(
        db,
        executor_hash,
        "SlurmExecutor",
        {"cache_directory": "", "advanced": f"{advanced_hash}@output"},
    )
    return executor_hash


# --------------------------------------------------------------------------
# resources_for
# --------------------------------------------------------------------------


def test_the_cores_are_read_through_the_executors_settings_row(db):
    executor = _slurm_executor(db, threads_per_core=4)

    assert resources_for(db, executor) == {"cores": 4, "gpus": 0}


def test_cores_are_multiplied_by_the_threads_each_one_runs(db):
    """``cores × threads_per_core`` is the figure that reaches ``--ntasks``.

    executorlib's pysqa spawner multiplies the two and then deletes the thread
    count, so reporting ``cores`` alone would understate a run by a factor the
    user cannot see.
    """
    executor = _slurm_executor(db, cores=2, threads_per_core=4)

    assert resources_for(db, executor)["cores"] == 8


def test_the_gpus_are_counted_per_core_not_per_thread(db):
    """``--gpus-per-task`` is per task, and the threads of a task share one.

    So the GPU figure multiplies ``gpus_per_core`` by the *raw* core count,
    even though the core column multiplies that same count by the threads.
    """
    executor = _slurm_executor(db, cores=2, threads_per_core=4, gpus_per_core=1)

    assert resources_for(db, executor) == {"cores": 8, "gpus": 2}


def test_threads_per_core_directly_on_executor_row_is_read(db):
    """After the refactoring, ``threads_per_core`` lives on the executor's own row.

    Old graphs put it on the connected ``SlurmAdvancedSettings`` row; new ones
    put it directly on the ``SlurmExecutor`` row.  ``resources_for`` reads
    executor inputs before overlaying advanced-settings inputs, so the new layout
    is handled without any change to the reading code.
    """
    executor = _row(
        db,
        "executor" + "0" * 56,
        "SlurmExecutor",
        {"threads_per_core": 4},
    )
    assert resources_for(db, executor) == {"cores": 4, "gpus": 0}


def test_an_executor_that_names_no_resources_says_nothing(db):
    """A thread pool's ``max_workers`` is not a core count; "—" beats a guess."""
    executor = _row(db, "pool" + "0" * 60, "Executor", {"max_workers": 8})

    assert resources_for(db, executor) == {"cores": None, "gpus": None}


def test_a_row_with_no_executor_says_nothing(db):
    assert resources_for(db, "") == {"cores": None, "gpus": None}


def test_an_executor_the_database_has_forgotten_says_nothing(db):
    assert resources_for(db, "f" * 64) == {"cores": None, "gpus": None}


def test_a_plain_string_input_is_not_followed_as_a_connection(db):
    """``advanced`` could hold a literal; only a hash-long head is a link."""
    executor = _row(
        db,
        "executor" + "0" * 56,
        "SlurmExecutor",
        {"threads_per_core": 2, "advanced": "default@home"},
    )

    assert resources_for(db, executor) == {"cores": 2, "gpus": 0}


# --------------------------------------------------------------------------
# The panel rows
# --------------------------------------------------------------------------


def _rows(widget):
    import json

    return json.loads(widget.flow_widget.db_data)["rows"]


def test_the_panel_rows_carry_the_cores_and_gpus(widget, db):
    from aiflow import database

    executor = _slurm_executor(db, cores=2, threads_per_core=4, gpus_per_core=2)
    wf = Workflow("sized", db=db)
    wf.a = Add(x=1, y=2)
    node_hash = database.store_node_in_database(db, wf.a, store_outputs=False)
    db.update(node_hash, executor=executor)

    widget._push_db_data()

    row = next(r for r in _rows(widget) if r["qualname"] == "Add")
    assert row["cores"] == 8
    assert row["gpus"] == 4


def test_a_row_that_never_saw_a_cluster_leaves_the_columns_empty(widget, db):
    from aiflow import database

    wf = Workflow("local", db=db)
    wf.a = Add(x=1, y=2)
    database.store_node_in_database(db, wf.a, store_outputs=False)

    widget._push_db_data()

    row = next(r for r in _rows(widget) if r["qualname"] == "Add")
    assert row["cores"] is None
    assert row["gpus"] is None


def test_each_executor_is_looked_up_once_however_many_rows_it_ran(widget, db):
    """Two hundred nodes on one executor must not be two hundred queries."""
    from aiflow import database

    executor = _slurm_executor(db, threads_per_core=2)
    for i in range(5):
        wf = Workflow(f"many{i}", db=db)
        wf.a = Add(x=i, y=1)
        node_hash = database.store_node_in_database(
            db, wf.a, store_outputs=False
        )
        db.update(node_hash, executor=executor)

    reads = []
    plain_read = db.read
    db.read = lambda h: (reads.append(h), plain_read(h))[1]

    widget._push_db_data()

    assert reads.count(executor) == 1
    assert [r["cores"] for r in _rows(widget) if r["qualname"] == "Add"] == [2] * 5


# ---------------------------------------------------------------------------
# The cells of a sweep
# ---------------------------------------------------------------------------


def test_a_sweep_row_counts_its_cells_and_the_filter_shows_only_them(widget, db):
    sweep = _row(db, "s" * 64, "IterToDataFrame", {})
    for i in range(3):
        db.create(
            db.NodeData(
                hash=f"c{i}" + "0" * 62,
                qualname="Square",
                module="fixtures",
                version="0",
                connected_inputs=[],
                inputs={"x": i},
                outputs=[],
                output_path=None,
                master_hash=sweep,
            )
        )
    _row(db, "o" * 64, "Other", {})

    widget._push_db_data()
    rows = {r["qualname"] + r["hash_full"][:2]: r for r in _rows(widget)}
    assert rows["IterToDataFrame" + "ss"]["n_cells"] == 3
    assert rows["Other" + "oo"]["n_cells"] == 0
    assert rows["Square" + "c0"]["master_hash"] == sweep

    widget._push_db_data(master_hash=sweep)
    shown = _rows(widget)
    assert sorted(r["hash_full"][:2] for r in shown) == ["c0", "c1", "c2"]
    # The sweep still reports its count while its cells are the view.
    widget._push_db_data(qualname="IterToDataFrame")
    assert _rows(widget)[0]["n_cells"] == 3


def test_collecting_a_cell_keeps_its_link_to_the_sweep(widget, db):
    """Collect ready rebuilds the node from the row; the master must survive."""
    db.create(
        db.NodeData(
            hash="c" * 64,
            qualname="Square",
            module="fixtures",
            version="0",
            connected_inputs=[],
            inputs={},
            outputs=[],
            output_path=None,
            master_hash="s" * 64,
        )
    )
    node = Add()
    widget._carry_over_provenance(node, "c" * 64, cache_dir="")
    assert node._hash_parent == "s" * 64
