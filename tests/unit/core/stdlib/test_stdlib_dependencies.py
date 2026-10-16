"""``core`` and its standard library import without third-party extras.

``core`` depends on numpy, pyiron_database and executorlib only, and loads
none of them just to be imported; pandas, the GUI and any node library are not
needed at all.
"""

import subprocess
import sys

from core._html import html_table

HEAVY = ("pandas", "numpy", "executorlib", "h5py", "pyironflow", "pyiron_nodes")


def test_importing_core_and_the_stdlib_loads_nothing_heavy():
    code = (
        "import sys, core, core.stdlib, core.stdlib.controls, core.stdlib.executors,"
        " core.stdlib.utilities; "
        f"print([m for m in {HEAVY!r} if m in sys.modules])"
    )
    out = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    )
    assert out.stdout.strip() == "[]"


def test_html_table_escapes_and_keeps_column_order():
    html = html_table([{"b": "<x>", "a": 1}, {"a": 2}], columns=["a", "b"])
    assert html.index("<th>a</th>") < html.index("<th>b</th>")
    assert "&lt;x&gt;" in html and "<x>" not in html
    assert html.count("<tr>") == 3  # header + two rows
