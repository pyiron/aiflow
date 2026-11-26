"""A result is stored where it is later restored from, and a second run
executes only the nodes whose results were not stored.

One parametrized test checks this rule over every entry point that runs a
node with ``store=True`` and every way of telling it where to store:

* the stored files land in the location the configuration names, and in no
  other storage location (the test's ``HOME`` holds all of them: the
  configured data directory, every ``FileStore`` directory and the database's
  directory); with a database, each file also has the row that points to it;
* a second run of a fresh, equal workflow executes no stored node, which the
  counting node ``Counted`` shows, and gives the same output values.

The location is resolved when the result is stored or looked up, so changing
the ``core`` section takes effect in the same process, without a restart or a
reload (#137, R5): the ``default, root changed`` configuration.  The code that
writes the result creates the directory.

A store given at ``run()`` overrides the constructor's, whether that is a
directory or a database.

Excluded combinations: a store given at ``run()`` with a direct ``run_sweep``
and a store's own ``save`` and ``lookup``, none of which takes one.
"""

import concurrent.futures
import dataclasses
import pathlib
import tempfile

import pytest
from test_non_modal import (  # noqa: F401 - sibling test module, not a package
    FakeClusterExecutor,
    _write_result,
    fake_queue,  # autouse: answers for the scheduler, so no case asks a real one
)

from aiflow.core import (
    FileStore,
    Graph,
    Workflow,
    as_function_node,
    get_hash,
    group_node,
)
from aiflow.core.edge import Edge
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


@group_node("y")
def CountedGroup(x: float = 0.0):
    inner = Workflow("inner")
    inner.stored = Counted(x=x, store=True)
    return inner.stored


# ---------------------------------------------------------------------------
# Storage configurations
# ---------------------------------------------------------------------------


@dataclasses.dataclass
class Storage:
    """Where a run is told to store, and where its results must land."""

    #: Keyword arguments of ``Workflow`` / ``Graph``.
    construct: dict
    #: Keyword arguments of ``run()``.
    run: dict
    #: The directory; ``None`` for the database's or, without one, the
    #: configured data directory, resolved when the test looks.
    directory: pathlib.Path | None = None
    db: object = None
    name: str = ""
    #: A database the run's store overrides: it must get no rows.
    overridden: object = None

    @property
    def location(self) -> pathlib.Path:
        if self.directory is not None:
            return self.directory
        if self.db is not None:
            return pathlib.Path(self.db.storage_path)
        return storage_paths().data


def _path(home):
    directory = home / "by_path"
    return Storage({"store": FileStore(directory)}, {}, directory)


def _str(home):
    directory = home / "by_str"
    return Storage({"store": FileStore(str(directory))}, {}, directory)


def _default(home):
    return Storage({}, {})


def _default_store(home):
    return Storage({"store": FileStore()}, {})


def _database(home):
    pytest.importorskip("sqlalchemy")
    from aiflow.database import PostgreSQLInstanceDatabase

    db = PostgreSQLInstanceDatabase(f"sqlite:///{home / 'x.sqlite'}")
    db.init()
    return db


def _db(home):
    db = _database(home)
    return Storage({"store": db}, {}, db=db)


def _at_run(home):
    directory = home / "at_run"
    return Storage(
        {"store": FileStore(home / "at_construction")},
        {"store": FileStore(directory)},
        directory,
    )


def _at_run_over_db(home):
    directory = home / "at_run"
    db = _database(home)
    storage = Storage({"store": db}, {"store": FileStore(directory)}, directory)
    storage.overridden = db
    return storage


def _db_at_run(home):
    db = _database(home)
    return Storage({"store": FileStore(home / "at_construction")}, {"store": db}, db=db)


STORAGES = {
    "FileStore(Path)": _path,
    "FileStore(str)": _str,
    "nothing": _default,
    "FileStore()": _default_store,
    "nothing, root changed": _default,
    "PostgreSQL on SQLite": _db,
    "run(store=) over FileStore": _at_run,
    "run(store=FileStore) over PostgreSQL": _at_run_over_db,
    "run(store=PostgreSQL) over FileStore": _db_at_run,
}


# ---------------------------------------------------------------------------
# Entry points: each builds a fresh workflow, runs it and returns its result
# ---------------------------------------------------------------------------


def _workflow(storage):
    """``source`` (x=1) feeds ``stored`` (x=2), the only node that stores."""
    wf = Workflow("stored_result", **storage.construct)
    wf.source = Counted(x=1.0)
    wf.stored = Counted(x=wf.source, store=True)
    return wf


def _graph(storage):
    g = Graph(label="stored_result", **storage.construct)
    g.add_node(Counted(label="source", x=1.0))
    g.add_node(Counted(label="stored", store=True))
    g.add_edge(Edge("source", "y", "stored", "x"))
    return g


def workflow_run(storage):
    wf = _workflow(storage)
    wf.run(**storage.run)
    return wf.stored.outputs.y.value


def graph_run(storage):
    g = _graph(storage)
    g.run(**storage.run)
    return g.nodes["stored"].outputs.y.value


def graph_copy_run(storage):
    g = _graph(storage).copy()
    g.run(**storage.run)
    return g.nodes["stored"].outputs.y.value


def run_with_executor(storage):
    wf = _workflow(storage)
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as executor:
        wf.run(executor=executor, **storage.run)
    return wf.stored.outputs.y.value


def run_store_all(storage):
    wf = _workflow(storage)
    wf.run(store_all=True, **storage.run)
    return wf.stored.outputs.y.value


def group_subgraph(storage):
    wf = Workflow("stored_in_group", **storage.construct)
    wf.source = Counted(x=1.0)
    wf.group = CountedGroup(x=wf.source)
    wf.run(**storage.run)
    return wf.group.outputs.y.value


SWEPT = [5.0, 6.0]


def sweep_in_graph(storage):
    from aiflow.core.stdlib.controls import Map

    wf = Workflow("stored_cells", **storage.construct)
    wf.template = Counted(store=True)
    wf.sweep = Map(node=wf.template, input_label="x", values=SWEPT)
    wf.run(**storage.run)
    return wf.sweep.outputs.results.value


class PicklingExecutor(concurrent.futures.Executor):
    """Sends each task through a pickle, as a process pool or a queue does,
    and runs it here, so ``CALLS`` still counts it."""

    def submit(self, fn, /, *args, **kwargs):
        import cloudpickle

        fn, args, kwargs = cloudpickle.loads(cloudpickle.dumps((fn, args, kwargs)))
        future = concurrent.futures.Future()
        future.set_result(fn(*args, **kwargs))
        return future


def remote_sweep_in_graph(storage):
    """Cells sent to an executor that pickles them: restored and stored on the
    client, around each submission."""
    from aiflow.core.stdlib.controls import Map

    wf = Workflow("stored_cells", **storage.construct)
    wf.template = Counted(store=True)
    wf.sweep = Map(
        node=wf.template, input_label="x", values=SWEPT, executor=PicklingExecutor()
    )
    wf.run(**storage.run)
    return wf.sweep.outputs.results.value


def sweep_bare_node(storage):
    """A template in no workflow names no location: the data directory."""
    from aiflow.core.sweep import run_sweep

    outputs, _, _ = run_sweep(Counted(store=True), "x", SWEPT)
    return outputs


def remote_sweep_outside_graph(storage):
    from aiflow.core.sweep import run_sweep

    wf = Workflow("stored_cells", **storage.construct)
    wf.template = Counted(store=True)
    outputs, _, _ = run_sweep(wf.template, "x", SWEPT, executor=PicklingExecutor())
    return outputs


def sweep_outside_graph(storage):
    from aiflow.core.sweep import run_sweep

    wf = Workflow("stored_cells", **storage.construct)
    wf.template = Counted(store=True)
    outputs, _, _ = run_sweep(wf.template, "x", SWEPT)
    return outputs


def queue_collected(storage):
    """Submitted without waiting, then collected by the next run.

    Each run has an executor cache of its own, so a later run can only get the
    result from the storage under test.  A submission counts as an execution.
    """
    from aiflow.core.remote_cache import mark_non_modal

    cache = pathlib.Path(tempfile.mkdtemp(dir=pathlib.Path.home()))
    executor = FakeClusterExecutor(cache)
    mark_non_modal(executor)

    wf = Workflow("queued", **storage.construct)
    wf.stored = Counted(x=2.0, store=True, executor=executor)
    wf.run(wait=False, **storage.run)
    for submission in wf.last_submissions:
        _write_result(cache, submission.node_hash, 3.0)
    wf.run(**storage.run)
    CALLS.extend([2.0] * len(executor.submissions))
    return wf.stored.outputs.y.value


def store_lookup_and_save(storage):
    """A store used directly: ``lookup``, else run the node and ``save`` it."""
    store = storage.construct.get("store", FileStore())
    node = Counted(x=2.0, store=True)
    key = get_hash(node)
    hit = store.lookup(key)
    if hit is None:
        node.run()
        store.save(node, key, outputs=True)
        return node.outputs.y.value
    return hit.outputs["y"]


#: What a second run must not compute again: the stored node, and the nodes
#: the graph engine prunes upstream of a restored one.
STORED = [2.0]
EVERYTHING = [1.0, 2.0]

#: entry point -> (how to run it, its result, what a second run must not
#: compute, how many results it stores: ``store_all`` stores every node, a
#: sweep every cell)
ENTRIES = {
    "Workflow.run": (workflow_run, 3.0, EVERYTHING, 1),
    "Graph.run": (graph_run, 3.0, EVERYTHING, 1),
    "Graph.copy().run": (graph_copy_run, 3.0, EVERYTHING, 1),
    "run(executor=)": (run_with_executor, 3.0, EVERYTHING, 1),
    "run(store_all=True)": (run_store_all, 3.0, EVERYTHING, 2),
    "GroupNode subgraph": (group_subgraph, 3.0, STORED, 1),
    "run_sweep in a graph run": (sweep_in_graph, [6.0, 7.0], SWEPT, 2),
    "run_sweep outside a graph run": (sweep_outside_graph, [6.0, 7.0], SWEPT, 2),
    "run_sweep remote, in a graph run": (remote_sweep_in_graph, [6.0, 7.0], SWEPT, 2),
    "run_sweep remote, outside a graph run": (
        remote_sweep_outside_graph,
        [6.0, 7.0],
        SWEPT,
        2,
    ),
    "run_sweep on a bare node": (sweep_bare_node, [6.0, 7.0], SWEPT, 2),
    "run(wait=False), collected": (queue_collected, 3.0, STORED, 1),
    "ResultStore.lookup / save": (store_lookup_and_save, 3.0, STORED, 1),
}

#: Entry points that take no store at ``run()``.
NO_RUN_STORE = {
    "run_sweep outside a graph run",
    "run_sweep remote, outside a graph run",
    "run_sweep on a bare node",
    "ResultStore.lookup / save",
}

#: Entry points that take no configuration at all.
UNCONFIGURED = {"run_sweep on a bare node"}
#: Configurations that name no location: the configured data directory.
DEFAULT = {"nothing", "nothing, root changed"}


def _cases():
    for entry in ENTRIES:
        for storage in STORAGES:
            if storage.startswith("run(store=") and entry in NO_RUN_STORE:
                continue
            if entry in UNCONFIGURED and storage not in DEFAULT:
                continue
            yield pytest.param(entry, storage, id=f"{entry} | {storage}")


def stored_results():
    """Every stored result anywhere in the test's ``HOME``, which is the
    test's own (see ``tests/unit/conftest.py``)."""
    return set(pathlib.Path.home().rglob("*.hdf5"))


@pytest.fixture
def storage(request):
    storage = STORAGES[request.param](pathlib.Path.home())
    storage.name = request.param
    yield storage
    for db in (storage.db, storage.overridden):
        if db is not None:
            db.close()


@pytest.mark.parametrize("entry, storage", list(_cases()), indirect=["storage"])
def test_a_result_is_restored_from_where_it_was_stored(entry, storage):
    run, result, skipped, count = ENTRIES[entry]
    home = pathlib.Path.home()
    root_changed = storage.name == "nothing, root changed"
    if root_changed:
        # A result stored under the root configured first, then the root
        # changed in the same process, as saving the settings does.
        save_section("core", {"root": str(home / "first_root")})
        assert run(storage) == result
        save_section("core", {"root": str(home / "second_root")})
    earlier = stored_results()
    location = storage.location
    assert not location.exists(), "created before anything was written into it"
    CALLS.clear()

    assert run(storage) == result
    assert set(skipped) <= set(CALLS), (
        "the first run restored a result stored elsewhere"
    )
    stored = stored_results() - earlier
    assert len(stored) == count and {p.parent for p in stored} == {location}, (
        f"expected {count} results in {location}, not {stored}"
    )
    if storage.db is not None:
        for path in stored:
            row = storage.db.read(path.stem)
            assert row is not None and pathlib.Path(row.output_path) == path, (
                f"no row points to {path}"
            )

    CALLS.clear()
    assert run(storage) == result
    assert not set(skipped) & set(CALLS), f"recomputed {CALLS}"
    assert stored_results() == earlier | stored
    if storage.overridden is not None:
        with storage.overridden.engine.connect() as connection:
            table = storage.overridden.table
            assert connection.execute(table.select()).first() is None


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
