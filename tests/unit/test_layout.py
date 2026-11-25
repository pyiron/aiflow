"""The tests of a package import only that package and the ones below it.

``aiflow.core`` and ``aiflow.database`` work without ``aiflow.ai`` and
``aiflow.gui``, so their tests must too: a core test that reaches into the GUI
tests the GUI, and passes or skips depending on what else is installed.  A rule
that spans packages is tested here, directly in ``tests/unit``.
"""

import ast
import pathlib

import pytest

UNIT = pathlib.Path(__file__).parent

#: The packages above core and database, which their tests must not import.
ABOVE = ("aiflow.ai", "aiflow.gui")


def _imports(path: pathlib.Path) -> set[str]:
    """Every module *path* imports, at any depth, including ``from x import y``
    as both ``x`` and ``x.y``."""
    found = set()
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            found.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module and not node.level:
            found.add(node.module)
            found.update(f"{node.module}.{alias.name}" for alias in node.names)
    return found


@pytest.mark.parametrize("package", ["core", "database"])
def test_core_and_database_tests_import_neither_the_assistant_nor_the_gui(package):
    offending = {
        str(path.relative_to(UNIT)): sorted(
            name for name in _imports(path) if name.startswith(ABOVE)
        )
        for path in sorted((UNIT / package).rglob("*.py"))
    }
    assert {path: names for path, names in offending.items() if names} == {}
