"""A storage failure is never silent, and never costs the run its result.

Brief #161, Decision 4: a lookup that fails is a cache miss, so the node runs;
a save that fails keeps the computed result, so ``run()`` succeeds with the
right port values.  Either way a ``WARNING`` naming the node is logged with the
exception attached.

Each failure is real, not mocked: a storage directory nobody may write to, an
output that cannot be pickled, a stored file that cannot be read, and a
database whose ``read`` or ``create`` raises.  Each runs through every entry
point that consults storage: a plain ``Workflow.run()``,
``Graph.pull_node(logger=…)`` (the GUI's route, whose callback must hear of it
too), ``Workflow.run(executor=…)``, and a sweep
inside a graph run, whose cells are stored one by one, in the run or, for an
executor that pickles them, on the client.
"""

import concurrent.futures
import logging
import os
import pathlib
import stat

import pytest

from aiflow.core import Workflow, as_function_node, get_hash
from aiflow.core.node import set_reserved_port
from aiflow.core.stdlib.controls import Map
from aiflow.database.instance_database.InstanceDatabase import InstanceDatabase

#: The node every case stores, and the label the warning has to name.
LABEL = "stored_node"


@as_function_node("value")
def Twice(x: int = 0):
    value = 2 * x
    return value


class Unpicklable:
    """A value that copies but cannot be pickled, so only a save can fail on it.

    A sweep copies each cell's result; a lock would fail there, before storage.
    """

    def __reduce_ex__(self, protocol):
        raise TypeError("Unpicklable cannot be pickled")

    def __copy__(self):
        return self

    def __deepcopy__(self, memo):
        return self


@as_function_node("unpicklable")
def MakeUnpicklable(x: int = 0):
    unpicklable = Unpicklable()
    return unpicklable


class FailingDB(InstanceDatabase):
    """An in-memory database whose ``read`` or ``create`` raises."""

    def __init__(self, storage_path, fails: str):
        self.storage_path = pathlib.Path(storage_path)
        self.fails = fails
        self.rows = {}

    def _maybe_fail(self, method):
        if method == self.fails:
            raise OSError(f"database {method} failed")

    def init(self):
        pass

    def drop(self):
        self.rows.clear()

    def create(self, node):
        self._maybe_fail("create")
        self.rows[node.hash] = node
        return node.hash

    def read(self, hash):
        self._maybe_fail("read")
        return self.rows.get(hash)

    def update(self, hash, **kwargs):
        for key, value in kwargs.items():
            setattr(self.rows[hash], key, value)

    def delete(self, hash):
        self.rows.pop(hash, None)


# ── Failures: (workflow, node factory, check on a node's output, kind) ───────


def _unwritable_directory(tmp_path):
    if hasattr(os, "geteuid") and os.geteuid() == 0:
        pytest.skip("root can write to any directory")
    directory = tmp_path / "read_only"
    directory.mkdir()
    directory.chmod(stat.S_IRUSR | stat.S_IXUSR)
    wf = Workflow("w", storage_path=directory)
    return wf, Twice, lambda value: value == 6, "save"


def _unpicklable_output(tmp_path):
    wf = Workflow("w", storage_path=tmp_path)
    return wf, MakeUnpicklable, lambda value: isinstance(value, Unpicklable), "save"


def _unreadable_stored_file(tmp_path):
    # The file the lookup finds is not HDF5.  Its key is the stored node's,
    # which does not depend on the workflow around it.
    probe = Workflow("probe")
    setattr(probe, LABEL, Twice(x=3, store=True))
    key = get_hash(getattr(probe, LABEL))
    (tmp_path / f"{key}.hdf5").write_text("not an HDF5 file")
    wf = Workflow("w", storage_path=tmp_path)
    return wf, Twice, lambda value: value == 6, "lookup"


def _database_read_raises(tmp_path):
    wf = Workflow("w", db=FailingDB(tmp_path, fails="read"))
    return wf, Twice, lambda value: value == 6, "lookup"


def _database_create_raises(tmp_path):
    wf = Workflow("w", db=FailingDB(tmp_path, fails="create"))
    return wf, Twice, lambda value: value == 6, "save"


FAILURES = [
    _unwritable_directory,
    _unpicklable_output,
    _unreadable_stored_file,
    _database_read_raises,
    _database_create_raises,
]


# ── Entry points: build the stored node into the workflow, run, check ────────


def _workflow_run(wf, factory, check):
    setattr(wf, LABEL, factory(x=3, store=True))
    wf.run()
    assert check(getattr(wf, LABEL).outputs.ports[_port(factory)].value)


def _workflow_run_with_executor(wf, factory, check):
    setattr(wf, LABEL, factory(x=3, store=True))
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as executor:
        wf.run(executor=executor)
    assert check(getattr(wf, LABEL).outputs.ports[_port(factory)].value)


def _sweep_in_graph_run(wf, factory, check):
    template = factory()
    set_reserved_port(template, "store", True)
    setattr(wf, LABEL, template)
    wf.sweep = Map(node=getattr(wf, LABEL), input_label="x", values=[3, 3])
    wf.run()
    results = wf.sweep.outputs.results.value
    assert len(results) == 2
    assert all(check(value) for value in results)


class PicklingExecutor(concurrent.futures.Executor):
    """Sends each task through a pickle, as a process pool or a queue does, so
    a sweep saves and looks up its cells on the client; runs it here."""

    def submit(self, fn, /, *args, **kwargs):
        import cloudpickle

        fn, args, kwargs = cloudpickle.loads(cloudpickle.dumps((fn, args, kwargs)))
        future = concurrent.futures.Future()
        future.set_result(fn(*args, **kwargs))
        return future


def _remote_sweep_in_graph_run(wf, factory, check):
    template = factory()
    set_reserved_port(template, "store", True)
    setattr(wf, LABEL, template)
    wf.sweep = Map(
        node=getattr(wf, LABEL),
        input_label="x",
        values=[3, 3],
        executor=PicklingExecutor(),
    )
    wf.run()
    results = wf.sweep.outputs.results.value
    assert len(results) == 2
    assert all(check(value) for value in results)


def _graph_pull_node_with_logger(wf, factory, check):
    """The GUI runs through ``Graph.pull_node`` and shows what reaches its
    ``logger`` callback: the warning has to get there too."""
    setattr(wf, LABEL, factory(x=3, store=True))
    messages = []
    wf._graph.pull_node(LABEL, logger=lambda *entry: messages.append(entry))
    assert check(getattr(wf, LABEL).outputs.ports[_port(factory)].value)
    assert any(level == "warning" and LABEL in text for level, text in messages)


def _port(factory):
    return next(iter(factory().outputs.ports))


ENTRY_POINTS = {
    _workflow_run: None,
    _graph_pull_node_with_logger: None,
    _workflow_run_with_executor: None,
    _sweep_in_graph_run: None,
    _remote_sweep_in_graph_run: None,
}


def _cases():
    for entry, stage in ENTRY_POINTS.items():
        for failure in FAILURES:
            marks = []
            if stage is not None:
                marks = pytest.mark.xfail(
                    strict=True,
                    reason=f"#50 / brief #161 Decision 4, {stage}",
                )
            yield pytest.param(
                failure,
                entry,
                id=f"{entry.__name__.lstrip('_')}-{failure.__name__.lstrip('_')}",
                marks=marks,
            )


@pytest.mark.parametrize("failure, entry", list(_cases()))
def test_storage_failure_is_logged_and_the_run_keeps_its_result(
    failure, entry, tmp_path, caplog
):
    wf, factory, check, kind = failure(tmp_path)

    with caplog.at_level(logging.WARNING):
        entry(wf, factory, check)  # the run succeeds with the right values

    warnings = [
        record
        for record in caplog.records
        if record.levelno == logging.WARNING and LABEL in record.getMessage()
    ]
    assert warnings, f"no WARNING naming {LABEL!r} for a failed {kind}"
    assert any(record.exc_info for record in warnings), (
        f"a failed {kind} must carry the exception"
    )
