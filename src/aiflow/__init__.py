"""pyiron aiflow.

The public API is what this module exports::

    from aiflow import Workflow, as_function_node

Subpackages:

- ``aiflow.core``: the workflow engine (graphs, nodes, edges, execution, stdlib)
- ``aiflow.database``: hash-based result caching and persistent storage
- ``aiflow.ai``: the AI workflow assistant (extra ``[ai]``)
- ``aiflow.gui``: the Jupyter ReactFlow widget (extra ``[gui]``)

The public names are loaded from ``aiflow.core`` on first use, so importing
this module imports nothing, and ``import aiflow.database`` does not pull in
the engine, the GUI or the assistant.

It also defines no ``__version__``: the node hash records the top-level
package's ``__version__`` (``aiflow.database.obj_reconstruction.util.get_type``),
so a real version here would invalidate every cached result on each release.
Use ``importlib.metadata.version("aiflow")`` for the installed version.
"""

import importlib
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from aiflow.core import (
        Workflow,
        as_function_node,
        as_inp_dataclass_node,
        as_out_dataclass_node,
    )

__all__ = [
    "Workflow",
    "as_function_node",
    "as_inp_dataclass_node",
    "as_out_dataclass_node",
]


def __getattr__(name: str):
    if name in __all__:
        return getattr(importlib.import_module("aiflow.core"), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted([*globals(), *__all__])
