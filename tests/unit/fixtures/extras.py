"""Skip marks for tests that need one of aiflow's extras.

The tests under ``tests/unit/core`` and ``tests/unit/database`` run on the base
install, without extras (CI's ``base-install`` job).  A case there that needs
the GUI carries :data:`needs_gui` and is skipped where the extra is missing;
with every extra installed, it runs as any other test.
"""

import importlib.util

import pytest

#: Whether the ``gui`` extra is installed: ``aiflow.gui`` imports ipywidgets.
HAS_GUI = importlib.util.find_spec("ipywidgets") is not None

needs_gui = pytest.mark.skipif(not HAS_GUI, reason="needs the gui extra")
