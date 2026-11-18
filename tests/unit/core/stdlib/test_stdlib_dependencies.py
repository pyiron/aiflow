"""``aiflow.core`` and its standard library import without third-party extras.

``aiflow.core`` depends on numpy, aiflow.database and executorlib only, and loads
none of them just to be imported; pandas, the GUI and any node library are not
needed at all.
"""

import os
import pathlib
import subprocess
import sys

import pytest

from aiflow.core._html import html_table

HEAVY = ("pandas", "numpy", "executorlib", "h5py", "aiflow.gui", "pyiron_nodes")


def test_importing_core_and_the_stdlib_loads_nothing_heavy():
    code = (
        "import sys, aiflow.core, aiflow.core.stdlib, aiflow.core.stdlib.controls, aiflow.core.stdlib.executors,"
        " aiflow.core.stdlib.utilities; "
        f"print([m for m in {HEAVY!r} if m in sys.modules])"
    )
    out = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    )
    assert out.stdout.strip() == "[]"


_STDLIB_WORKFLOW = """
import sys

sys.modules["pandas"] = None  # any import of pandas now raises ImportError

from aiflow.core import Workflow, as_function_node
from aiflow.core.stdlib.controls import Branch, Map, Reduce, Sweep, WhileLoop
from aiflow.core.stdlib.executors import ThreadPoolExecutor
from aiflow.core.stdlib.utilities import GetItem, Linspace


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
wf.total = Reduce(node=wf.add, input_label="acc, x", values=wf.values, initial=0.0)
wf.halve = Halve()
wf.loop = WhileLoop(step=wf.halve)
wf.first = GetItem(obj=wf.values, index=0)
wf.then_node = Half(x=10.0)
wf.else_node = Half(x=20.0)
wf.choice = Branch(condition=True, then_node=wf.then_node, else_node=wf.else_node)
wf.run()
print(
    wf.mapped.outputs.results.value,
    wf.swept.outputs.records.value[2]["y"],
    wf.total.outputs.result.value,
    wf.loop.outputs.n_steps.value,
    wf.choice.outputs.result.value,
)
"""


@pytest.mark.slow
def test_the_stdlib_runs_without_pandas(tmp_path):
    import aiflow

    script = tmp_path / "no_pandas.py"
    script.write_text(_STDLIB_WORKFLOW)
    src = str(
        pathlib.Path(aiflow.__file__).parents[1]
    )  # this checkout, not the install
    out = subprocess.run(
        [sys.executable, str(script)],
        capture_output=True,
        text=True,
        cwd=tmp_path,
        env={**os.environ, "PYTHONPATH": src},
    )
    assert out.returncode == 0, out.stderr
    assert out.stdout.strip().splitlines()[-1] == "[0.0, 1.0, 2.0] 2.0 6.0 4 5.0"


def test_html_table_escapes_and_keeps_column_order():
    html = html_table([{"b": "<x>", "a": 1}, {"a": 2}], columns=["a", "b"])
    assert html.index("<th>a</th>") < html.index("<th>b</th>")
    assert "&lt;x&gt;" in html and "<x>" not in html
    assert html.count("<tr>") == 3  # header + two rows
