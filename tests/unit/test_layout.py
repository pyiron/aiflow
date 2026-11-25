"""A package imports only itself and the packages below it; so do its tests.

``aiflow.core`` is the bottom layer: it imports nothing from ``aiflow.database``,
``aiflow.ai`` or ``aiflow.gui``.  ``aiflow.core`` and ``aiflow.database`` work
without ``aiflow.ai`` and ``aiflow.gui``, so their tests must too: a core test
that reaches into the GUI tests the GUI, and passes or skips depending on what
else is installed.  A rule that spans packages is tested here, directly in
``tests/unit``.
"""

import ast
import collections
import pathlib

import pytest

UNIT = pathlib.Path(__file__).parent
CORE = UNIT.parents[1] / "src" / "aiflow" / "core"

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


#: The packages above core, which its source must not import.
ABOVE_CORE = ("aiflow.database", "aiflow.ai", "aiflow.gui")

#: Core's imports of the packages above it that are still left, one entry per
#: import statement: ``(module under aiflow/core, imported name)``.  The list
#: may only shrink: an entry whose import is gone fails the test too.
ALLOWED_ABOVE_CORE = [
    # _handle_node_storage: store_node_in_database.  Stage 5 (#167).
    ("graph.py", "aiflow.database"),
    # Recording rows of nodes without store=True: store_node_in_database.
    # Stage 5 (#167).
    ("graph.py", "aiflow.database"),
    # _store_instance: store_node_in_database.  Stage 7 (#169).
    ("sweep.py", "aiflow.database"),
    # GraphExecutor._get_pyiron_database: store_node_in_database.  Stage 6 (#168).
    ("executor.py", "aiflow.database"),
    # GroupNode._get_pyiron_database.  Stage 8 (#170).
    ("node.py", "aiflow.database"),
    # is_outstanding_submission / is_checkpoint_row: the STATUS_* constants.
    # Stage 7 (#169).
    ("remote_cache.py", "aiflow.database.STATUS_SUBMITTED"),
    ("remote_cache.py", "aiflow.database.STATUS_INCOMPLETE"),
    # record_submission: the check-point row, store_node_in_database.
    # Stage 7 (#169).
    ("remote_cache.py", "aiflow.database"),
]


def _imported_names(path: pathlib.Path, package: str) -> list[str]:
    """One absolute name per name *path* imports, at any depth.

    ``import a.b`` gives ``a.b``; ``from a import b`` gives ``a.b``; relative
    imports are resolved against *package*, the dotted package of *path*.
    """
    names = []
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            names.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            base = package.split(".")
            if node.level:
                base = base[: len(base) - node.level + 1]
                module = ".".join(base + ([node.module] if node.module else []))
            else:
                module = node.module
            names.extend(f"{module}.{alias.name}" for alias in node.names)
    return names


def _is_within(name: str, packages: tuple[str, ...]) -> bool:
    return any(name == p or name.startswith(p + ".") for p in packages)


def test_core_imports_no_package_above_it_except_the_shrinking_allow_list():
    found = collections.Counter()
    for path in sorted(CORE.rglob("*.py")):
        module = path.relative_to(CORE)
        package = ".".join(("aiflow", "core", *module.parent.parts))
        for name in _imported_names(path, package):
            if _is_within(name, ABOVE_CORE):
                found[(module.as_posix(), name)] += 1
    allowed = collections.Counter(ALLOWED_ABOVE_CORE)

    new = sorted((found - allowed).elements())
    gone = sorted((allowed - found).elements())
    assert not new, f"core imports a package above it: {new}"
    assert not gone, f"remove these entries from ALLOWED_ABOVE_CORE: {gone}"
