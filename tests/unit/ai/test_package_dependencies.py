"""Importing ``aiflow.ai`` or ``aiflow.database`` loads no package beside or above it.

Both must work without the GUI extra, and neither needs the other: they build
on ``aiflow.core`` only.  Which package may import which is
checked by reading the source in ``tests/unit/test_layout.py``; this checks
what importing them actually loads.  The modules are discovered by walking the
packages, so a new module is covered without touching this file.
"""

import os
import pathlib
import subprocess
import sys

import pytest

import aiflow

SOURCE = pathlib.Path(aiflow.__file__).resolve().parent

#: Each package below the GUI, and the packages importing it must not load.
FORBIDDEN = {
    "ai": ("aiflow.gui", "aiflow.database"),
    "database": ("aiflow.gui", "aiflow.ai"),
}


def _module_name(path: pathlib.Path) -> str:
    parts = path.relative_to(SOURCE.parent).with_suffix("").parts
    return ".".join(parts[:-1] if parts[-1] == "__init__" else parts)


@pytest.mark.slow
@pytest.mark.parametrize("package", FORBIDDEN)
def test_importing_ai_or_database_loads_no_package_beside_or_above_it(package):
    """Checked in a fresh interpreter, so nothing this session loaded leaks in.

    Every module of *package* is imported.  A module whose import fails because
    an optional third-party package is missing (an extra that is not installed)
    is skipped; a missing ``aiflow`` module is never a reason to skip.
    """
    modules = [_module_name(p) for p in sorted((SOURCE / package).rglob("*.py"))]
    assert modules, f"no modules found under {SOURCE / package}"
    code = (
        "import importlib, sys\n"
        f"for name in {modules!r}:\n"
        "    try:\n"
        "        importlib.import_module(name)\n"
        "    except ModuleNotFoundError as e:\n"
        "        if (e.name or '').split('.')[0] in ('', 'aiflow'):\n"
        "            raise\n"
        f"print([m for m in {FORBIDDEN[package]!r} if m in sys.modules])\n"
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
