"""
tests/conftest.py
─────────────────
Pytest configuration and shared fixtures.

Adds the tests/ directory to sys.path so that test modules can import
from tests.fixtures without needing an installed package.
"""

import sys
import pathlib

# Make `tests/` importable as a package root so that
# `from tests.fixtures.nodes import Add` works in all test files.
TEST_ROOT = pathlib.Path(__file__).parent
if str(TEST_ROOT) not in sys.path:
    sys.path.insert(0, str(TEST_ROOT.parent))

# Also make the tests/ directory itself importable for direct imports
# like `from fixtures.nodes import Add` (shorter form).
if str(TEST_ROOT) not in sys.path:
    sys.path.insert(0, str(TEST_ROOT))
