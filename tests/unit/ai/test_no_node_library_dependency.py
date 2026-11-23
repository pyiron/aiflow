"""aiflow must work without any particular node library installed.

A node library pulls in a heavy scientific stack; everything that needs one
lives in that library (its plugin) or in the evals.  aiflow finds a library
only through the ``aiflow.node_libraries`` entry point.  These tests keep it
that way for every module under ``src/aiflow``, not only ``aiflow.ai``.
"""

import os
import pathlib
import subprocess
import sys

import pytest

import aiflow

SOURCE = pathlib.Path(aiflow.__file__).resolve().parent

#: Node libraries aiflow must never load or name.
NODE_LIBRARIES = ("aiflow_nodes", "pyiron_nodes")
#: Top-level packages aiflow must never load: the node libraries, and the
#: evals, which depend on one.
FORBIDDEN = (*NODE_LIBRARIES, "aiflow_evals")


def _module_name(path: pathlib.Path) -> str:
    parts = path.relative_to(SOURCE.parent).with_suffix("").parts
    return ".".join(parts[:-1] if parts[-1] == "__init__" else parts)


MODULES = sorted(_module_name(path) for path in SOURCE.rglob("*.py"))


@pytest.mark.slow
def test_no_aiflow_module_imports_a_node_library():
    """Checked in a fresh interpreter, so nothing this test session loaded leaks in.

    The interpreter imports the ``aiflow`` the modules were collected from,
    not whichever checkout the environment's install points at.  A module whose import fails because an optional third-party package is
    missing (an extra that is not installed) is skipped; a missing node
    library or a missing ``aiflow`` module is never a reason to skip.
    """
    code = (
        "import importlib, sys\n"
        f"forbidden = {FORBIDDEN!r}\n"
        f"for name in {MODULES!r}:\n"
        "    try:\n"
        "        importlib.import_module(name)\n"
        "    except ModuleNotFoundError as e:\n"
        "        missing = (e.name or '').split('.')[0]\n"
        "        if missing in forbidden or missing in ('', 'aiflow'):\n"
        "            raise\n"
        "loaded = sorted(m for m in sys.modules if m.split('.')[0] in forbidden)\n"
        "print(loaded)\n"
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
    assert out.stdout.strip().splitlines()[-1] == "[]", out.stdout


def test_aiflow_does_not_name_a_node_library():
    """Not in code, not in prompts, not in examples: aiflow is library-agnostic.

    This also catches what the check above cannot see, such as an import
    inside a function.
    """
    offenders = [
        f"{path.relative_to(SOURCE)}:{n}"
        for path in SOURCE.rglob("*")
        if path.is_file() and path.suffix in (".py", ".md", ".json", ".txt")
        for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1)
        if any(name in line for name in NODE_LIBRARIES)
    ]
    assert offenders == []
