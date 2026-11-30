"""A :class:`PostgreSQLInstanceDatabase` whose rows live in a dict.

Its store methods (``lookup``, ``save``, ``mark_submitted``, …) are the real
class's, so the rows it writes are the ones PostgreSQL would get; only the row
access (``create``, ``read``, ``update``, ``delete``) is in memory.  It needs
no server and no SQLAlchemy, so it runs on the base install too.

``writes`` lists ``(operation, hash, status)`` for every ``create`` and
``update``, in order.
"""

import dataclasses
import pathlib

from aiflow.database import PostgreSQLInstanceDatabase

#: A database test helper: core tests may not use it (``tests/unit/test_layout.py``).
LAYER = "database"


class MemoryDB(PostgreSQLInstanceDatabase):
    def __new__(cls, *args, **kwargs):
        # Not the per-connection singleton: every double is a database of its own.
        return object.__new__(cls)

    def __init__(self, storage_path=None):
        #: ``None`` stores outputs in the configured data directory.
        self.storage_path = None if storage_path is None else pathlib.Path(storage_path)
        self.rows = {}
        self.writes = []

    def has_column(self, name):
        return True

    def init(self):
        pass

    def drop(self):
        self.rows.clear()

    def close(self):
        pass

    def create(self, node_data):
        """First write wins, as ``INSERT ... ON CONFLICT DO NOTHING`` does."""
        self.writes.append(("create", node_data.hash, node_data.status))
        self.rows.setdefault(node_data.hash, node_data)
        return node_data.hash

    def read(self, hash):
        return self.rows.get(hash)

    def update(self, hash, **kwargs):
        self.writes.append(("update", hash, kwargs.get("status")))
        self.rows[hash] = dataclasses.replace(self.rows[hash], **kwargs)

    def delete(self, hash):
        self.rows.pop(hash, None)
