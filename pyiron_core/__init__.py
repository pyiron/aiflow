"""Top‑level shim for ``pyiron_core``.

This package re‑exports the implementation that lives under ``src/pyiron_core``.
It enables statements like:

    import pyiron_core.pyiron_workflow as wf

by adding the implementation directory to ``sys.path`` and extending the
package ``__path__`` so submodule imports resolve correctly.
"""

import sys
from pathlib import Path
import importlib

# Directory containing the real implementation (``src/pyiron_core``).
_IMPL_DIR = Path(__file__).resolve().parents[1] / "src" / "pyiron_core"

# Add the implementation directory to ``sys.path`` if not already present.
_impl_path_str = str(_IMPL_DIR)
if _impl_path_str not in sys.path:
    sys.path.insert(0, _impl_path_str)

# Extend the package ``__path__`` so that ``import pyiron_core.<module>`` works.
# This makes Python treat the implementation directory as part of the package.
if hasattr(__path__, "append"):
    __path__.append(_impl_path_str)
else:
    __path__ = [_impl_path_str]

# Import and expose the workflow module.
pyiron_workflow = importlib.import_module("pyiron_workflow")

__all__ = ["pyiron_workflow"]
