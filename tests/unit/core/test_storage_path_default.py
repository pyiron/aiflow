"""Hash-based storage without a database or an explicit storage path uses the
data directory of the current settings, ``storage_paths().data``, through every
entry point that defaults to it: the stored file lands there, and a later run
finds it instead of recomputing — for ``Workflow.run`` already in the checks
that run before anything executes.  The code that writes the result creates
the directory.

The directory is resolved when the result is stored or looked up, so changing
the ``core`` section takes effect in the same process, without a restart or a
reload (#137, R5).
"""

import pathlib

import pytest

from aiflow import database
from aiflow.core import Workflow, as_function_node
from aiflow.core.settings import save_section, storage_paths

#: The ``x`` of every ``Counted`` that actually executed.
CALLS = []


# Not from ``fixtures/nodes.py``: telling restore from recompute needs a node
# that records its calls.
@as_function_node("y")
def Counted(x: float = 0.0, store=False) -> float:
    CALLS.append(x)
    y = x + 1
    return y


def _workflow():
    """``source`` (x=1) feeds ``stored`` (x=2), the only node that stores."""
    wf = Workflow("stored_result")
    wf.source = Counted(x=1.0)
    wf.stored = Counted(x=wf.source, store=True)
    return wf


def _workflow_run():
    wf = _workflow()
    wf.run()
    return wf.stored.outputs.y.value


def _graph_executor():
    wf = _workflow()
    wf.run(verbose=True)  # any of executor/store_path/verbose runs GraphExecutor
    return wf.stored.outputs.y.value


def _store_node_outputs():
    node = Counted(x=2.0, store=True)
    if not database.restore_node_outputs(node):
        node.run()
        database.store_node_outputs(node)
    return node.outputs.y.value


#: What the second run must not compute again: ``stored`` restores, and
#: ``Workflow.run`` also prunes its upstream ``source``.
STORED = [2.0]
EVERYTHING = [1.0, 2.0]


def stored_results():
    """Every stored result anywhere in the test's ``HOME``, which is the
    test's own (see ``tests/unit/conftest.py``)."""
    return set(pathlib.Path.home().rglob("*.hdf5"))


@pytest.mark.parametrize(
    "root_changed", [False, True], ids=["default-root", "root-changed"]
)
@pytest.mark.parametrize(
    "run, skipped",
    [
        (_workflow_run, EVERYTHING),
        (_graph_executor, STORED),
        (_store_node_outputs, STORED),
    ],
    ids=["Workflow.run", "GraphExecutor", "store_node_outputs"],
)
def test_a_stored_result_lands_in_the_data_directory_and_is_restored(
    run, skipped, root_changed
):
    home = pathlib.Path.home()
    if root_changed:
        # A result stored under the root configured first, then the root
        # changed in the same process, as saving the settings does.
        save_section("core", {"root": str(home / "first_root")})
        assert run() == 3.0
        save_section("core", {"root": str(home / "second_root")})
    earlier = stored_results()
    data = storage_paths().data
    if root_changed:
        assert not data.exists(), "created before anything was written into it"
    CALLS.clear()

    assert run() == 3.0
    stored = stored_results() - earlier
    assert [p.parent for p in stored] == [data], f"expected one result in {data}"
    if root_changed:
        assert 2.0 in CALLS, "restored from the root configured before"

    CALLS.clear()
    assert run() == 3.0
    assert not set(skipped) & set(CALLS), f"recomputed {CALLS}"
    assert stored_results() == earlier | stored


@pytest.mark.parametrize(
    "storage_path, subdirectory",
    [(None, "{table}"), ("custom", "custom")],
    ids=["table-name", "relative-storage-path"],
)
def test_a_database_stores_under_the_data_directory_configured_when_it_is_created(
    storage_path, subdirectory, configured_storage_root, tmp_path
):
    pytest.importorskip("sqlalchemy")
    from aiflow.database import PostgreSQLInstanceDatabase

    def create(table):
        # Creating it loads the driver without connecting: no server needed.
        db = PostgreSQLInstanceDatabase(
            "postgresql://me:secret@db/aiflow",
            table_name=table,
            storage_path=storage_path,
        )
        created.append(db)
        return db.storage_path

    created = []
    try:
        first = create("first")
        save_section("core", {"root": str(tmp_path / "second_root")})
        second = create("second")
    finally:
        for db in created:
            db.close()

    assert first == configured_storage_root.data / subdirectory.format(table="first")
    assert second == storage_paths().data / subdirectory.format(table="second")
    assert not first.exists() and not second.exists(), (
        "created before anything was written into it"
    )


def test_a_relative_executor_cache_directory_lies_under_the_current_data_directory(
    configured_storage_root, tmp_path
):
    # Called directly: the cluster executor nodes and the queue recovery both
    # anchor through it, and running those nodes needs Flux or Slurm.
    from aiflow.core.remote_cache import resolve_cache_directory

    first = resolve_cache_directory("cache")
    save_section("core", {"root": str(tmp_path / "second_root")})
    second = resolve_cache_directory("cache")

    for resolved, data in [
        (first, configured_storage_root.data),
        (second, storage_paths().data),
    ]:
        assert resolved == str((data / "executorlib_cache" / "cache").resolve())
