"""A result that lets a run skip a node's ancestors is the result it restores.

Before a run, nodes upstream of a ``store=True`` node whose result is already
stored are pruned.  The node is then restored in the run itself.  Both steps
must look for the stored result in the same places: if only the first finds it,
the node runs with its ancestors pruned — its inputs, or the executor it is
wired to, were never computed.
"""

import itertools

import pytest

from aiflow.core import NodeStatus, Workflow
from aiflow.database.instance_database.InstanceDatabase import InstanceDatabase
from fixtures.nodes import Add


class InMemoryDatabase(InstanceDatabase):
    """A database whose rows live in a dict; HDF5 files go to ``storage_path``."""

    def __init__(self, storage_path):
        self._rows = {}
        self.storage_path = storage_path
        storage_path.mkdir(parents=True, exist_ok=True)

    def create(self, node_data) -> str:
        self._rows[node_data.hash] = node_data
        return node_data.hash

    def read(self, hash):
        return self._rows.get(hash)

    def update(self, hash, **kwargs) -> None:
        for key, value in kwargs.items():
            setattr(self._rows[hash], key, value)

    def delete(self, hash) -> None:
        self._rows.pop(hash, None)

    def init(self) -> None:
        pass

    def drop(self) -> None:
        self._rows.clear()


# How a run is set up to store results.  The database's directory is a
# subdirectory of DATA_STORAGE, as PostgreSQLInstanceDatabase makes it.
CONFIGURATIONS = ["data_storage", "graph_storage_path", "database"]


def _workflow(configuration, tmp_path):
    wf = Workflow("lookup")
    if configuration == "graph_storage_path":
        wf.storage_path = tmp_path / "graph_storage"
    elif configuration == "database":
        wf.db = InMemoryDatabase(tmp_path / "data_storage" / "table")
    wf.upstream = Add(x=1.0, y=2.0)
    wf.stored = Add(x=wf.upstream, y=10.0, store=True)
    wf.downstream = Add(x=wf.stored, y=100.0)
    return wf


@pytest.mark.parametrize(
    "stored_with, restored_with",
    list(itertools.product(CONFIGURATIONS, CONFIGURATIONS)),
)
def test_a_stored_result_that_prunes_ancestors_is_restored(
    stored_with, restored_with, tmp_path, monkeypatch
):
    # Imported here: other tests re-import the config module, replacing ``paths``.
    from aiflow.core.config import paths

    monkeypatch.setattr(paths, "DATA_STORAGE", tmp_path / "data_storage")
    (tmp_path / "data_storage").mkdir()

    _workflow(stored_with, tmp_path).run()

    wf = _workflow(restored_with, tmp_path)
    wf.run()

    assert wf.downstream.outputs.result.value == 113.0
    if wf.upstream.last_run_status == NodeStatus.NOT_RUN:
        # Pruned — so the stored node must have been restored, not computed.
        assert wf.stored.last_run_status == NodeStatus.CACHED
