"""Fixtures for the node-discovery tests.

The index needs sim-atlas, which only the ``discovery`` extra installs; the
test modules that use it skip without it.
"""

import pytest


@pytest.fixture
def index(node_package):
    """A built index of the throwaway node package (``tests/unit/conftest.py``)."""
    from aiflow.discovery.index import NodeIndex

    idx = NodeIndex(node_package)
    idx.build()
    return idx
