"""Fixtures for the node-discovery tests.

The index needs sim-atlas, which only the ``discovery`` extra installs; the
test modules that use it skip without it.
"""

import pytest


def _index_package(index, *, force=False):
    from aiflow.discovery.library import NodeLibrary, node_modules

    library = NodeLibrary(index.root.name, index.root, "configured")
    for module in node_modules(library):
        parts = module.split(".")[1:]
        index.index_file(index.root.joinpath(*parts).with_suffix(".py"), force=force)


@pytest.fixture
def index_package():
    """``index_package(index, force=False)`` indexes every node module below
    ``index.root``, the modules ``node_modules`` lists, as
    ``NodeDiscovery.build`` does."""
    return _index_package


@pytest.fixture
def index(node_package):
    """An index of the throwaway node package (``tests/unit/conftest.py``)."""
    from aiflow.discovery.index import NodeIndex

    idx = NodeIndex(node_package)
    _index_package(idx)
    return idx
