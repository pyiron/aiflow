"""The nodes of ``aiflow.database.nodes`` against a real instance database.

The database is a ``PostgreSQLInstanceDatabase`` on an SQLite file, filled by
running a stored workflow, so the nodes read the rows and HDF5 files aiflow
itself writes.  ``CreateDB`` only builds a PostgreSQL connection and is not run.
"""

import pathlib

import pandas as pd
import pytest

sqlalchemy = pytest.importorskip("sqlalchemy")

from aiflow.core import Graph, GroupNode, Workflow  # noqa: E402
from aiflow.core.result_store import STATUS_SUBMITTED  # noqa: E402
from aiflow.core.settings import storage_paths  # noqa: E402
from aiflow.database import PostgreSQLInstanceDatabase  # noqa: E402
from aiflow.database.nodes import (  # noqa: E402
    DeleteDB,
    DeleteNode,
    FilterTable,
    GetDownstreamNodes,
    GetHash,
    GetHashesByUpstreamQualname,
    GetIdFromHash,
    GetNode,
    GetStoredOutput,
    GetUpstreamGraph,
    ShowOutstandingSubmissions,
    ShowTable,
    ShowVariedInputs,
)
from fixtures.nodes import Add, EnergyTable, Mul  # noqa: E402


@pytest.fixture
def db(tmp_path):
    """A database holding add → (mul3, mul4), mul3 → energies, all stored."""
    db = PostgreSQLInstanceDatabase(
        f"sqlite:///{tmp_path / 'nodes.sqlite'}",
        storage_path=str(tmp_path / "storage"),
        inactivity_timeout=0,
    )
    db.init()
    wf = Workflow("stored", store=db)
    wf.add = Add(x=1.0, y=2.0, store=True)
    wf.mul3 = Mul(x=wf.add, y=3.0, store=True)
    wf.mul4 = Mul(x=wf.add, y=4.0, store=True)
    wf.energies = EnergyTable(scale=wf.mul3, store=True)
    wf.run()
    yield db
    db.close()


@pytest.fixture(params=["in its directory", "elsewhere"])
def stored(request, db, tmp_path):
    """The database, with its output files where the rows say they are: in the
    database's own directory, or moved out of it with the rows following."""
    if request.param == "elsewhere":
        elsewhere = tmp_path / "elsewhere"
        elsewhere.mkdir()
        for row in ShowTable(db=db).run().itertuples():
            moved = pathlib.Path(row.output_path).rename(
                elsewhere / pathlib.Path(row.output_path).name
            )
            db.update(row.hash, output_path=str(moved))
        assert not list(db.storage_path.glob("*.hdf5"))
    return db


def _id(db, qualname, **inputs):
    """The ``node_id`` of the one stored *qualname* row with these inputs."""
    table = FilterTable(db=db, qualname=qualname).run()
    for key, value in inputs.items():
        table = table[table["inputs"].map(lambda i, k=key, v=value: i[k] == v)]
    (node_id,) = table["id"]
    return int(node_id)


def _hash(db, node_id):
    return ShowTable(db=db).run()["hash"].iloc[node_id]


def test_table_nodes_list_and_locate_every_stored_node(db):
    table = ShowTable(db=db).run()
    assert sorted(table["qualname"]) == ["Add", "EnergyTable", "Mul", "Mul"]

    muls = FilterTable(db=db, qualname="Mul").run()
    assert sorted(table["qualname"].iloc[muls["id"]]) == ["Mul", "Mul"]
    assert len(FilterTable(db=db, qualname="Mul", module=Mul.__module__).run()) == 2
    assert len(FilterTable(db=db, qualname="Mul", module="elsewhere").run()) == 0

    db.update(table["hash"].iloc[muls["id"][0]], output_path=None)
    with_output = FilterTable(db=db, has_output=True).run()
    assert sorted(with_output["id"]) == sorted(set(range(4)) - {muls["id"][0]})

    for node_id, node_hash in enumerate(table["hash"]):
        assert GetIdFromHash(db=db, node_hash=node_hash[:12]).run() == node_id
    assert GetIdFromHash(db=db, node_hash="not-a-hash").run() == -1


def test_downstream_nodes_are_the_rows_that_consume_a_node(db):
    add = _id(db, "Add")
    mul3 = _id(db, "Mul", y=3.0)
    mul4 = _id(db, "Mul", y=4.0)
    energies = _id(db, "EnergyTable")

    assert set(GetDownstreamNodes(db=db, node_id=add).run()["id"]) == {mul3, mul4}
    assert list(GetDownstreamNodes(db=db, node_id=mul3).run()["id"]) == [energies]
    only = GetDownstreamNodes(db=db, node_id=add, qualname="EnergyTable").run()
    assert len(only) == 0
    assert len(GetDownstreamNodes(db=db, node_id=energies).run()) == 0
    assert len(GetDownstreamNodes(db=db, node_id=99).run()) == 0


@pytest.mark.parametrize("node", [GetNode, GetUpstreamGraph])
def test_restored_graph_is_a_core_graph_holding_the_node_and_its_upstream(db, node):
    graph = node(db=db, node_id=_id(db, "EnergyTable")).run()
    assert type(graph) is Graph
    assert sorted(n.__class__.__name__ for n in graph.nodes.values()) == [
        "Add",
        "EnergyTable",
        "Mul",
    ]

    # Re-running it restores from the database it came from, and stores
    # nothing anywhere else.
    results = graph.run()
    (energies,) = [r for label, r in results.items() if "EnergyTable" in label]
    pd.testing.assert_frame_equal(
        next(iter(energies.values())), pd.DataFrame({"energy": [9.0, 18.0]})
    )
    assert not list(storage_paths().data.glob("*.hdf5"))


def test_upstream_graph_takes_its_label_and_grouping_from_the_inputs(db):
    mul3 = _id(db, "Mul", y=3.0)
    assert GetUpstreamGraph(db=db, node_id=mul3).run().label == f"Upstream_{mul3}"
    assert GetUpstreamGraph(db=db, node_id=mul3, workflow_name="tab").run().label == (
        "tab"
    )

    grouped = GetUpstreamGraph(db=db, node_id=mul3, group=True).run()
    (group,) = grouped.nodes.values()
    assert isinstance(group, GroupNode)
    assert len(group.subgraph.nodes) == 2


def test_stored_outputs_are_read_back_from_where_the_row_points(stored):
    db = stored
    assert GetStoredOutput(db=db, index=_id(db, "Mul", y=3.0)).run() == 9.0
    assert GetStoredOutput(db=db, index=_id(db, "Mul", y=4.0)).run() == 12.0
    pd.testing.assert_frame_equal(
        GetStoredOutput(db=db, index=_id(db, "EnergyTable")).run(),
        pd.DataFrame({"energy": [9.0, 18.0]}),
    )
    assert GetStoredOutput(db=db, index=99).run().startswith("Error: index 99")


def test_stored_output_is_missing_once_its_file_is_gone(db):
    mul3 = _id(db, "Mul", y=3.0)
    pathlib.Path(ShowTable(db=db).run()["output_path"].iloc[mul3]).unlink()
    assert (
        GetStoredOutput(db=db, index=mul3).run().startswith("Error: no stored output")
    )


def test_dataframe_outputs_are_collected_by_any_upstream_qualname(stored):
    db = stored
    energies = _id(db, "EnergyTable")
    for ancestor in ("Mul", "Add"):  # direct parent and grandparent
        merged = GetHashesByUpstreamQualname(
            db=db, qualname="EnergyTable", contains=ancestor
        ).run()
        assert list(merged["node_id"]) == [energies, energies]
        assert list(merged["energy"]) == [9.0, 18.0]
    unrelated = GetHashesByUpstreamQualname(
        db=db, qualname="EnergyTable", contains="EnergyTable"
    ).run()
    assert unrelated.empty


def test_varied_inputs_keep_only_the_columns_that_differ(db):
    varied = ShowVariedInputs(db=db, qualname="Mul").run()
    assert list(varied.columns) == ["hash", "y"]
    assert sorted(varied["y"]) == [3.0, 4.0]
    assert ShowVariedInputs(db=db, qualname="Nothing").run().empty


@pytest.mark.parametrize("recorded", [False, True], ids=["given", "recorded"])
def test_outstanding_submissions_are_the_rows_still_marked_submitted(
    db, tmp_path, recorded
):
    assert ShowOutstandingSubmissions(db=db).run().empty

    mul4 = _id(db, "Mul", y=4.0)
    node_hash = _hash(db, mul4)
    db.update(node_hash, status=STATUS_SUBMITTED)
    (tmp_path / f"{node_hash}_o.h5").touch()
    if recorded:
        # The cache directory is read from the row of the node's executor.
        executor_hash = _hash(db, _id(db, "Add"))
        db.update(node_hash, executor=executor_hash)
        db.update(executor_hash, inputs={"cache_directory": str(tmp_path)})

    outstanding = ShowOutstandingSubmissions(
        db=db, cache_directory="" if recorded else str(tmp_path)
    ).run()
    assert list(outstanding["node_id"]) == [mul4]
    assert list(outstanding["hash"]) == [node_hash]
    assert list(outstanding["qualname"]) == ["Mul"]
    assert list(outstanding["cache_directory"]) == [str(tmp_path)]
    assert list(outstanding["result_ready"]) == [True]


def test_hash_node_returns_the_hash_the_database_stores_under(db):
    stored = _hash(db, _id(db, "Add"))
    assert GetHash(node=Add(x=1.0, y=2.0)).run() == stored
    assert GetHash(node=Add(x=1.0, y=5.0)).run() != stored


def test_delete_node_removes_its_row_and_output_file(db):
    mul4 = _id(db, "Mul", y=4.0)
    row = ShowTable(db=db).run().iloc[mul4]

    assert DeleteNode(db=db, index=mul4).run() is db
    assert row["hash"] not in set(ShowTable(db=db).run()["hash"])
    assert not pathlib.Path(row["output_path"]).exists()
    assert len(ShowTable(db=db).run()) == 3
    DeleteNode(db=db, index=99).run()
    assert len(ShowTable(db=db).run()) == 3


@pytest.mark.parametrize("delete_hash_files", [False, True])
@pytest.mark.parametrize("reinitialize", [False, True])
def test_delete_db_drops_the_table_and_optionally_the_files(
    db, reinitialize, delete_hash_files
):
    files = sorted(db.storage_path.glob("*.hdf5"))
    assert len(files) == 4
    DeleteDB(
        db=db, reinitialize=reinitialize, delete_hash_files=delete_hash_files
    ).run()
    remaining = sorted(db.storage_path.glob("*.hdf5"))
    assert remaining == ([] if delete_hash_files else files)
    assert sqlalchemy.inspect(db.engine).has_table(db.table.name) == reinitialize
    if reinitialize:
        assert ShowTable(db=db).run().empty
