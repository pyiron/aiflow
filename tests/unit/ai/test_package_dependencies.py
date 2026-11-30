"""Importing ``aiflow.ai`` or ``aiflow.database`` loads no ``aiflow.gui`` module.

Both must work without the GUI extra.  Which package may import which is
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
