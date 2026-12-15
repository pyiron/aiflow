"""``aiflow.core`` and its standard library import without third-party extras.

``aiflow.core`` needs only the base install (numpy, h5py, executorlib, …) and
loads none of these just to be imported; pandas, keyring, sim-atlas, any node
library and the packages above core (``aiflow.database``, ``aiflow.discovery``,
``aiflow.ai``, ``aiflow.gui``) are not needed at all.  The database nodes, in
turn, never load the GUI.
"""

import os
import pathlib
import subprocess
import sys

import pytest

from aiflow.core._html import html_table

HEAVY = (
    "pandas",
    "numpy",
    "executorlib",
    "h5py",
    "aiflow.database",
    "aiflow.discovery",
    "aiflow.ai",
    "aiflow.gui",
    "sim_atlas",
    "sim_atlas_toolkit",
    "sim_atlas_models",
    "pyiron_nodes",
    "aiflow_nodes",
    "keyring",
)
#: The packages above core.
ABOVE_CORE = ("aiflow.database", "aiflow.discovery", "aiflow.ai", "aiflow.gui")
CORE_AND_STDLIB = (
    "aiflow.core",
    "aiflow.core.settings",
    "aiflow.core.secrets",
    "aiflow.core.stdlib",
    "aiflow.core.stdlib.controls",
    "aiflow.core.stdlib.executors",
    "aiflow.core.stdlib.utilities",
    "aiflow.core.stdlib.files",
)


def _every_core_module() -> tuple[str, ...]:
    import aiflow.core

    root = pathlib.Path(aiflow.core.__file__).parent
    return tuple(
        ".".join(
            ("aiflow", "core", *p.relative_to(root).with_suffix("").parts)
        ).removesuffix(".__init__")
        for p in sorted(root.rglob("*.py"))
    )


def _python(*args, cwd=None):
    """Run Python on this checkout's aiflow, not on the installed one."""
    import aiflow

    src = str(pathlib.Path(aiflow.__file__).parents[1])
    return subprocess.run(
        [sys.executable, *args],
        capture_output=True,
        text=True,
        cwd=cwd,
        env={**os.environ, "PYTHONPATH": src},
    )


@pytest.mark.parametrize(
    "imported, forbidden",
    [
        pytest.param(CORE_AND_STDLIB, HEAVY, id="core-and-stdlib"),
        pytest.param(  # what the static check in test_layout.py reads, run
            _every_core_module(),
            (*ABOVE_CORE, "sim_atlas", "sim_atlas_toolkit", "sim_atlas_models"),
            id="every-core-module",
            marks=pytest.mark.slow,
        ),
        pytest.param(  # loads sqlalchemy and h5py: ~1 s
            ("aiflow.database.nodes",),
            ("aiflow.gui", "pyiron_nodes", "aiflow_nodes"),
            id="database-nodes",
            marks=pytest.mark.slow,
        ),
    ],
)
def test_importing_a_package_loads_none_of_its_forbidden_modules(imported, forbidden):
    code = (
        f"import sys, {', '.join(imported)}; "
        f"print([m for m in {forbidden!r} if m in sys.modules])"
    )
    out = _python("-c", code)
    assert out.returncode == 0, out.stderr
    assert out.stdout.strip() == "[]"


_STDLIB_WORKFLOW = """
import sys

sys.modules["pandas"] = None  # any import of pandas now raises ImportError

from aiflow.core import Workflow, as_function_node
from aiflow.core.stdlib.controls import Branch, Map, Reduce, Sweep, WhileLoop
from aiflow.core.stdlib.executors import ThreadPoolExecutor
from aiflow.core.stdlib.files import ReadJSON, WriteJSON
from aiflow.core.stdlib.utilities import (
    DictOf, GetItem, Len, Less, Linspace, Not, Product, Value, Zip
)


@as_function_node
def Half(x: float = 0.0):
    y = x / 2
    return y


@as_function_node
def Add(acc: float = 0.0, x: float = 0.0):
    total = acc + x
    return total


@as_function_node
def Halve(x: float = 8.0):
    x_new = x / 2
    done = x_new < 1
    return x_new, done


wf = Workflow("no_pandas")
wf.values = Linspace(x_min=0.0, x_max=4.0, num_points=3)
wf.pool = ThreadPoolExecutor(max_workers=2)
wf.half = Half()
wf.mapped = Map(node=wf.half, input_label="x", values=wf.values, executor=wf.pool)
wf.swept = Sweep(node=wf.half, input_label="x", values=wf.values)
wf.add = Add()
wf.ones = Value(literal="[1.0]")
wf.cells = Product(a=wf.values, b=wf.ones)
wf.pairs = Zip(a=wf.values, b=wf.values)
wf.total = Reduce(node=wf.add, input_label="acc, x", values=wf.values, initial=0.0)
wf.add_cell = Add()
wf.grid = Map(node=wf.add_cell, input_label="acc, x", values=wf.cells)
wf.halve = Halve()
wf.loop = WhileLoop(step=wf.halve)
wf.n = Len(obj=wf.pairs)
wf.first = GetItem(obj=wf.values, index=0)
wf.small = Less(x=wf.first, y=wf.n)
wf.big = Not(x=wf.small)
wf.then_node = Half(x=10.0)
wf.else_node = Half(x=20.0)
wf.choice = Branch(condition=wf.big, then_node=wf.then_node, else_node=wf.else_node)
wf.summary = DictOf(items={"loop": wf.loop.outputs.n_steps, "choice": wf.choice})
wf.write = WriteJSON(data=wf.summary, path="summary.json")
wf.read = ReadJSON(path=wf.write)
wf.run()
print(
    wf.mapped.outputs.results.value,
    wf.swept.outputs.records.value[2]["y"],
    wf.total.outputs.result.value,
    wf.grid.outputs.results.value,
    wf.read.outputs.data.value,
)
"""


@pytest.mark.slow
def test_the_stdlib_runs_without_pandas(tmp_path):
    script = tmp_path / "no_pandas.py"
    script.write_text(_STDLIB_WORKFLOW)
    out = _python(str(script), cwd=tmp_path)
    assert out.returncode == 0, out.stderr
    assert out.stdout.strip().splitlines()[-1] == (
        "[0.0, 1.0, 2.0] 2.0 6.0 [1.0, 3.0, 5.0] {'loop': 4, 'choice': 10.0}"
    )


def test_html_table_escapes_and_keeps_column_order():
    html = html_table([{"b": "<x>", "a": 1}, {"a": 2}], columns=["a", "b"])
    assert html.index("<th>a</th>") < html.index("<th>b</th>")
    assert "&lt;x&gt;" in html and "<x>" not in html
    assert html.count("<tr>") == 3  # header + two rows
