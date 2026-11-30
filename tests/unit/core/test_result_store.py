"""The result-store contract, run on core's stores.

The rules are in ``contracts/result_store.py``; ``tests/unit/database`` runs
them on the database's stores.  Here: the five ways to give a ``FileStore`` its
directory (a ``str``, a ``Path``, ``~/…``, the configured data directory, and
the configured data directory changed after the store was made) and the
in-memory check-point store the queue tests use.
"""

from aiflow.core import CheckpointStore, FileStore
from aiflow.core.settings import save_section, storage_paths
from contracts.result_store import *  # noqa: F403
from contracts.result_store import Case
from fixtures.memory_store import MemoryStore


def _file_str(home):
    return Case(FileStore(str(home / "by_str")), lambda: home / "by_str")


def _file_path(home):
    return Case(FileStore(home / "by_path"), lambda: home / "by_path")


def _file_tilde(home):
    return Case(FileStore("~/by_tilde"), lambda: home / "by_tilde")


def _file_default(home):
    return Case(FileStore(), lambda: storage_paths().data)


def _file_default_root_changed(home):
    store = FileStore()
    # Changed after the store was made, as saving the settings does.
    save_section("core", {"root": str(home / "later_root")})
    return Case(store, lambda: storage_paths().data)


def _memory(home):
    return Case(MemoryStore(home / "memory"), lambda: home / "memory")


STORES = {
    "FileStore(str)": _file_str,
    "FileStore(Path)": _file_path,
    "FileStore(~/...)": _file_tilde,
    "FileStore()": _file_default,
    "FileStore(), root changed after": _file_default_root_changed,
    "in-memory CheckpointStore": _memory,
}
CHECKPOINT_STORES = ["in-memory CheckpointStore"]


def test_the_in_memory_store_is_a_checkpoint_store():
    assert isinstance(MemoryStore(), CheckpointStore)


def test_a_file_store_is_not_a_checkpoint_store():
    """File-based check-pointing is out of scope (brief #161)."""
    assert not isinstance(FileStore(), CheckpointStore)
