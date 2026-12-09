"""Node discovery: which node libraries and nodes exist, locally and remotely.

A layer above :mod:`aiflow.core`, with its own extra, ``discovery`` (sim-atlas).

- :mod:`aiflow.discovery.index` keeps a local sim-atlas index of the node
  modules of a library; it is the only module here that needs sim-atlas.
- :mod:`aiflow.discovery.sources` queries several catalogs (the local index,
  sim-atlas servers over HTTP) and merges their hits.
- :mod:`aiflow.discovery.catalog_client` is the stdlib-only HTTP client for a
  sim-atlas server.

Importing this package loads none of them.
"""

__all__: list[str] = []
