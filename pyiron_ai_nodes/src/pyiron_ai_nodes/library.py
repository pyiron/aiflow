"""``pyiron_nodes`` as a node library for the :mod:`pyiron_ai` assistant.

Registered under the ``pyiron_ai.node_libraries`` entry point (see this
package's ``pyproject.toml``), so installing ``pyiron_ai_nodes`` next to
``pyiron_nodes`` is all it takes for the assistant to compose workflows from it.

Describing the library does not import it: its source directory is located with
:func:`importlib.util.find_spec`, which never executes the package, so the heavy
dependencies behind ``pyiron_nodes`` load only once a workflow uses one of its
nodes.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Optional

from pyiron_ai.node_library import NodeLibrary

#: Import name of the library this plugin describes.
PACKAGE = "pyiron_nodes"

#: The library-specific companion to ``docs/llm_workflow_guide.md``.  It sits
#: in a directory of its own so that it can be handed to an agent with
#: ``--add-dir`` without also exposing the rest of this package.
GUIDES_DIR = Path(__file__).resolve().parent / "guides"
NODE_GUIDE = GUIDES_DIR / "node_guide.md"

#: Shown in ``NODE_INDEX.md`` as the example import.
EXAMPLE_IMPORT = f"from {PACKAGE}.atomistic.structure.build import Bulk"

#: Parts of the library that are not nodes for a workflow to use: the
#: hand-written reference workflows, and the benchmark harness's own nodes.
EXCLUDE = ("Workflows", "benchmark.py")

DESCRIPTION = (
    "computational materials science: maths, DataFrames, plotting, control "
    "flow, atomistic structure building, interatomic potentials, DFT/MD "
    "engines and executors"
)


def package_root() -> Optional[Path]:
    """The ``pyiron_nodes`` source directory, or ``None`` when not installed."""
    try:
        spec = importlib.util.find_spec(PACKAGE)
    except (ImportError, ValueError):
        return None
    if spec is None or not spec.submodule_search_locations:
        return None
    root = Path(list(spec.submodule_search_locations)[0])
    return root if root.is_dir() else None


def library(root: Optional[str | Path] = None) -> Optional[NodeLibrary]:
    """The :class:`~pyiron_ai.node_library.NodeLibrary` for ``pyiron_nodes``.

    *root* overrides where the sources are, e.g. a mirror with the reference
    workflows removed.  ``None`` when the library is not installed.
    """
    root = Path(root) if root is not None else package_root()
    if root is None:
        return None
    return NodeLibrary(
        name=PACKAGE,
        root=root,
        description=DESCRIPTION,
        guide=NODE_GUIDE,
        example_import=EXAMPLE_IMPORT,
        exclude=EXCLUDE,
    )
