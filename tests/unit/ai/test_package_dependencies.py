"""Subpackages depend only downward: ``gui → ai, database → core``.

``aiflow.ai`` and ``aiflow.database`` must work without the GUI extra, so
neither may import ``aiflow.gui``, not even lazily inside a function.  The
modules are discovered by walking the packages, so a new module is covered
without touching this file.
"""

import ast
import os
import pathlib
import subprocess
import sys

import pytest

import aiflow

SOURCE = pathlib.Path(aiflow.__file__).resolve().parent

#: The packages that must not depend on the GUI.
BELOW_GUI = ("ai", "database")
FORBIDDEN = "aiflow.gui"


def _module_name(path: pathlib.Path) -> str:
    parts = path.relative_to(SOURCE.parent).with_suffix("").parts
    return ".".join(parts[:-1] if parts[-1] == "__init__" else parts)


FILES = sorted(
    path for package in BELOW_GUI for path in (SOURCE / package).rglob("*.py")
)
MODULES = [_module_name(path) for path in FILES]


def _imported_modules(path: pathlib.Path):
    """Every module an ``import`` statement in *path* names, made absolute."""
    package = _module_name(path)
    if path.name != "__init__.py":
        package = package.rpartition(".")[0]
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            yield from (alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                base = package.rsplit(".", node.level - 1)[0]
                module = f"{base}.{node.module}" if node.module else base
            else:
                module = node.module
            # ``from aiflow import gui`` names the subpackage as an alias.
            yield module
            yield from (f"{module}.{alias.name}" for alias in node.names)


def test_no_import_statement_names_aiflow_gui():
    """Also catches what the check below cannot see, such as an import inside
    a function that only runs on some code path."""
    offenders = [
        f"{path.relative_to(SOURCE)}: {module}"
        for path in FILES
        for module in _imported_modules(path)
        if module == FORBIDDEN or module.startswith(FORBIDDEN + ".")
    ]
    assert offenders == []


@pytest.mark.slow
def test_importing_ai_and_database_does_not_load_aiflow_gui():
    """Checked in a fresh interpreter, so nothing this session loaded leaks in.

    A module whose import fails because an optional third-party package is
    missing (an extra that is not installed) is skipped; a missing ``aiflow``
    module is never a reason to skip.
    """
    code = (
        "import importlib, sys\n"
        f"for name in {MODULES!r}:\n"
        "    try:\n"
        "        importlib.import_module(name)\n"
        "    except ModuleNotFoundError as e:\n"
        "        if (e.name or '').split('.')[0] in ('', 'aiflow'):\n"
        "            raise\n"
        f"print(sorted(m for m in sys.modules if m.startswith({FORBIDDEN!r})))\n"
    )
    pythonpath = os.pathsep.join(
        filter(None, [str(SOURCE.parent), os.environ.get("PYTHONPATH")])
    )
    out = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
        env={**os.environ, "PYTHONPATH": pythonpath},
    )
    assert out.returncode == 0, out.stderr
    assert out.stdout.strip().endswith("[]"), out.stdout
