"""``aiflow.ai`` must work without any particular node library installed.

A node library such as ``aiflow_nodes`` pulls in a heavy scientific stack;
everything that needs one lives in that library (its plugin) or in the evals.
These tests keep it that way.
"""

import pathlib
import subprocess
import sys

import aiflow.ai

SOURCE = pathlib.Path(aiflow.ai.__file__).resolve().parent

MODULES = sorted(
    f"aiflow.ai.{path.stem}" for path in SOURCE.glob("*.py") if path.stem != "__init__"
)


def test_no_aiflow_ai_module_imports_a_node_library():
    """Checked in a fresh interpreter, so nothing this test session loaded leaks in."""
    code = (
        "import importlib, sys\n"
        f"for name in {MODULES!r}:\n"
        "    importlib.import_module(name)\n"
        "loaded = sorted(m for m in sys.modules\n"
        "                if m.split('.')[0] in ('aiflow_nodes', 'pyiron_nodes', 'aiflow_evals'))\n"
        "print(loaded)\n"
    )
    out = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    )
    assert out.stdout.strip() == "[]", out.stdout


def test_aiflow_ai_does_not_name_a_node_library():
    """Not in code, not in prompts: the assistant is library-agnostic."""
    offenders = [
        f"{path.name}:{n}"
        for path in SOURCE.rglob("*")
        if path.is_file() and path.suffix in (".py", ".md", ".json", ".txt")
        for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1)
        if "aiflow_nodes" in line or "pyiron_nodes" in line
    ]
    assert offenders == []
