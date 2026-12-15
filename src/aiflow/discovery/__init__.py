"""Node discovery: which node libraries and nodes exist, locally and remotely.

A layer above :mod:`aiflow.core`, with its own extra, ``discovery`` (sim-atlas,
sim-atlas-toolkit, sim-atlas-models 0.20).

- :class:`NodeDiscovery` (per process: :func:`get_discovery`) is the one
  interface every consumer reads: the libraries
  (:mod:`aiflow.discovery.library`), their nodes, search over libraries and
  servers, and writes into the ``custom_nodes`` package.
  :class:`DiscoveryConfig` is its section of the config file.
- :mod:`aiflow.discovery.index` keeps a local sim-atlas index of the node
  modules of a library; :class:`NodeDiscovery` imports it only when nodes are
  asked for.
- :mod:`aiflow.discovery.parser` is aiflow's sim-atlas parser plugin, which
  turns an aiflow node into a sim-atlas record.  It and the index are the only
  modules here that need the extra.
- :mod:`aiflow.discovery.sources` queries several catalogs (the local index,
  sim-atlas servers over HTTP) and merges their hits.
- :mod:`aiflow.discovery.catalog_client` is the stdlib-only HTTP client for a
  sim-atlas server.

Importing this package loads no sim-atlas.
"""

from aiflow.discovery.config import DiscoveryConfig
from aiflow.discovery.core import NodeDiscovery, NodeEntry, get_discovery
from aiflow.discovery.library import ENTRY_POINT_GROUP, NodeLibrary

__all__: list[str] = [
    "ENTRY_POINT_GROUP",
    "DiscoveryConfig",
    "NodeDiscovery",
    "NodeEntry",
    "NodeLibrary",
    "get_discovery",
]
