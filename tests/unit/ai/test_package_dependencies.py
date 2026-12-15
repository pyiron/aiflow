"""Importing a package below the GUI loads no package beside or above it.

``aiflow.ai``, ``aiflow.database`` and ``aiflow.discovery`` must work without
the GUI extra.  ``aiflow.database`` and ``aiflow.discovery`` build on
``aiflow.core`` only, ``aiflow.ai`` on core and ``aiflow.discovery``.  Nor does
``aiflow.ai`` load what only its harnesses need: each harness under
``aiflow.ai.harnesses`` brings its own extra.  Which package may import which is
checked by reading the source in ``tests/unit/test_layout.py``; this checks
what importing them actually loads.  The modules are discovered by walking the
packages, so a new module is covered without touching this file.
"""

import ast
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
    "database": ("aiflow.gui", "aiflow.ai", "aiflow.discovery"),
    "discovery": ("aiflow.gui", "aiflow.ai", "aiflow.database"),
}


#: The top-level packages that only a harness may load.
HARNESS_ONLY = ("claude_agent_sdk", "deepagents", "langchain", "langgraph")


def _module_name(path: pathlib.Path) -> str:
    parts = path.relative_to(SOURCE.parent).with_suffix("").parts
    return ".".join(parts[:-1] if parts[-1] == "__init__" else parts)


def _modules(package: str) -> list[str]:
    modules = [_module_name(p) for p in sorted((SOURCE / package).rglob("*.py"))]
    assert modules, f"no modules found under {SOURCE / package}"
    return modules


def _loaded_after_importing(modules: list[str], wanted: str) -> list[str]:
    """The modules matching *wanted* (an expression on ``m``) in ``sys.modules``
    after importing *modules* in a fresh interpreter, so nothing this session
    loaded leaks in.

    A module whose import fails because an optional third-party package is
    missing (an extra that is not installed) is skipped; a missing ``aiflow``
    module is never a reason to skip.
    """
    code = (
        "import importlib, sys\n"
        f"for name in {modules!r}:\n"
        "    try:\n"
        "        importlib.import_module(name)\n"
        "    except ModuleNotFoundError as e:\n"
        "        if (e.name or '').split('.')[0] in ('', 'aiflow'):\n"
        "            raise\n"
        f"print(sorted(m for m in sys.modules if {wanted}))\n"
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
    return ast.literal_eval(out.stdout.strip().splitlines()[-1])


@pytest.mark.slow
@pytest.mark.parametrize("package", FORBIDDEN)
def test_importing_a_package_loads_no_package_beside_or_above_it(package):
    """Every module of *package* is imported."""
    forbidden = FORBIDDEN[package]
    assert _loaded_after_importing(_modules(package), f"m in {forbidden!r}") == []


@pytest.mark.slow
def test_aiflow_ai_outside_its_harnesses_loads_no_harness_dependency():
    """Every module of ``aiflow.ai`` but those of its harnesses is imported."""
    modules = [m for m in _modules("ai") if not m.startswith("aiflow.ai.harnesses.")]
    wanted = f"m.split('.')[0].startswith({HARNESS_ONLY!r})"
    assert _loaded_after_importing(modules, wanted) == []


@pytest.mark.slow
def test_aiflow_discovery_outside_its_index_loads_no_sim_atlas():
    """Every module of ``aiflow.discovery`` but its index and its sim-atlas
    parser is imported: only listing nodes needs sim-atlas, so libraries, the
    configuration and remote search work without it."""
    needs_sim_atlas = {"aiflow.discovery.index", "aiflow.discovery.parser"}
    modules = [m for m in _modules("discovery") if m not in needs_sim_atlas]
    wanted = "m.split('.')[0].startswith('sim_atlas')"
    assert _loaded_after_importing(modules, wanted) == []
