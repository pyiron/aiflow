"""Temporary alias: ``core`` is now ``aiflow.core``.

``import core`` and ``import core.<anything>`` return the very module objects of
``aiflow.core`` and ``aiflow.core.<anything>``, so ``core.node.Node is
aiflow.core.node.Node``, ``isinstance`` checks agree, and pickles, saved graphs
and code that name ``core.…`` keep resolving.  A plain ``sys.modules`` swap would
not do: ``import core.node`` would then load ``node.py`` a second time as a
separate module.

This package exists for ``pyiron_nodes``, ``sim_atlas_toolkit`` and user code
written before the move, and will be removed.  Import from ``aiflow.core``.
"""

import importlib
import importlib.abc
import importlib.util
import sys
import warnings

warnings.warn(
    "the 'core' package is now 'aiflow.core'; import from aiflow.core instead "
    "(this alias will be removed)",
    DeprecationWarning,
    stacklevel=2,
)

_PREFIX = __name__ + "."


class _AliasLoader(importlib.abc.Loader):
    def create_module(self, spec):
        module = importlib.import_module("aiflow." + spec.name)
        self._real_spec = module.__spec__
        return module

    def exec_module(self, module):
        # Already executed as aiflow.core.…; the import system has meanwhile
        # replaced __spec__ with the alias's, which reload() and relative
        # imports would trip over.
        module.__spec__ = self._real_spec


class _AliasFinder(importlib.abc.MetaPathFinder):
    """Resolve ``core.x.y`` to the already (or newly) imported ``aiflow.core.x.y``."""

    def find_spec(self, fullname, path=None, target=None):
        if not fullname.startswith(_PREFIX):
            return None
        if importlib.util.find_spec("aiflow." + fullname) is None:
            return None
        return importlib.util.spec_from_loader(fullname, _AliasLoader())


if not any(isinstance(f, _AliasFinder) for f in sys.meta_path):
    sys.meta_path.insert(0, _AliasFinder())

import aiflow.core as _real  # noqa: E402

# Submodules of aiflow.core imported so far get their core.* names right away;
# later ones go through _AliasFinder.
for _name, _mod in list(sys.modules.items()):
    if _name.startswith("aiflow.core."):
        sys.modules.setdefault(_name[len("aiflow.") :], _mod)

# Replace this module with the real package: ``import core`` returns it.
sys.modules[__name__] = _real
