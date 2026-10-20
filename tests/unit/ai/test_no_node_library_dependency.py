"""``aiflow.ai`` must work without any particular node library installed.

``pyiron_nodes`` pulls in a heavy scientific stack; everything that needs it
lives in ``pyiron_ai_nodes``.  These tests keep it that way.
"""

import pathlib
import subprocess
import sys

import aiflow.ai

SOURCE = pathlib.Path(aiflow.ai.__file__).resolve().parent

MODULES = sorted(
    f"aiflow.ai.{path.stem}" for path in SOURCE.glob("*.py") if path.stem != "__init__"
)


def test_no_aiflow_ai_module_imports_pyiron_nodes():
    """Checked in a fresh interpreter, so nothing this test session loaded leaks in."""
    code = (
        "import importlib, sys\n"
        f"for name in {MODULES!r}:\n"
        "    importlib.import_module(name)\n"
        "loaded = sorted(m for m in sys.modules\n"
        "                if m.split('.')[0] in ('pyiron_nodes', 'pyiron_ai_nodes'))\n"
        "print(loaded)\n"
    )
    out = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    )
    assert out.stdout.strip() == "[]", out.stdout


def test_aiflow_ai_does_not_name_pyiron_nodes():
    """Not in code, not in prompts: the assistant is library-agnostic."""
    offenders = [
        f"{path.name}:{n}"
        for path in SOURCE.rglob("*")
        if path.is_file() and path.suffix in (".py", ".md", ".json", ".txt")
        for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1)
        if "pyiron_nodes" in line
    ]
    assert offenders == []
