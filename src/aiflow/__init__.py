"""pyiron aiflow.

Subpackages:

- ``aiflow.core``: the workflow engine (graphs, nodes, edges, execution, stdlib)
- ``aiflow.database``: hash-based result caching and persistent storage
- ``aiflow.ai``: the AI workflow assistant (extra ``[ai]``)
- ``aiflow.gui``: the Jupyter ReactFlow widget (extra ``[gui]``)

This module deliberately imports nothing, so ``import aiflow.core`` does not
pull in the GUI or the assistant.

It also defines no ``__version__``: the node hash records the top-level
package's ``__version__`` (``aiflow.core.storage.reconstruction.util.get_type``),
so a real version here would invalidate every cached result on each release.
Use ``importlib.metadata.version("aiflow")`` for the installed version.
"""
