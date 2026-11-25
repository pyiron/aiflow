"""Skip marks for tests of rules that span packages.

The tests of ``aiflow.core`` and ``aiflow.database`` never need an extra (see
``tests/unit/test_layout.py``).  A rule that spans the packages, such as "every
consumer resolves a secret the same way", is tested directly in ``tests/unit``
over every package; the cases of a package whose extra is not installed carry
:data:`needs_gui` and are skipped (CI's ``base-install`` job).
"""

import importlib.util

import pytest

#: Whether the ``gui`` extra is installed: ``aiflow.gui`` imports ipywidgets.
HAS_GUI = importlib.util.find_spec("ipywidgets") is not None

needs_gui = pytest.mark.skipif(not HAS_GUI, reason="needs the gui extra")
