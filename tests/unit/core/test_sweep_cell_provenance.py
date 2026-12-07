"""A sweep stores a cell collected from a queue with the provenance of its run.

The cell never ran on the client, so the user and start time come from its
check-point record and the runtime from the executor's cache directory.
"""

import dataclasses
from datetime import datetime

from aiflow.core import get_hash
from aiflow.core.remote_cache import record_submission
from aiflow.core.sweep import _CellStorage, _store_on_client
from fixtures.memory_store import MemoryStore
from fixtures.nodes import Add

SUBMITTED = datetime(2026, 1, 2, 3, 4, 5)


class RecordingStore(MemoryStore):
    """Rows name their submitter; ``saved`` keeps the run info each save saw."""

    def __init__(self, storage_path):
        super().__init__(storage_path)
        self.saved = {}

    def record(self, key):
        row = super().record(key)
        if row is None:
            return None
        return {**row, "user": "submitter", "start_time": SUBMITTED}

    def save(self, node, key, *, outputs, is_terminal=False):
        self.saved[key] = dataclasses.replace(node.run_info)
        super().save(node, key, outputs=outputs, is_terminal=is_terminal)


def test_a_collected_cell_is_saved_with_its_submission_and_job_runtime(
    monkeypatch, tmp_path
):
    monkeypatch.setattr(
        "aiflow.core.remote_cache.queue_runtime", lambda cache, node_hash: 12.5
    )
    store = RecordingStore(tmp_path)
    key = record_submission(
        Add(x=3.0), store, master_hash="sweephash", show_status=False
    )

    # What the sweep's result loop does with the template once the job is back.
    _store_on_client(
        4.0,
        Add(),
        "x",
        3.0,
        _CellStorage(store, True, "sweephash"),
        cache_directory="/cache",
    )

    assert key == get_hash(Add(x=3.0))
    info = store.saved[key]
    assert (info.user, info.start_time) == ("submitter", SUBMITTED)
    assert info.execution_time == 12.5
    assert info.parent_hash == "sweephash"
