"""A small node library written to disk, in the shape a rename leaves it in.

``install_library(root, ...)`` writes the package ``mignodes`` (modules
``foo`` and ``bar``) and the module ``othernodes`` under *root* and forgets any
earlier import of them, so a test can install the library before a rename,
then the one after it, and load the renamed workflow against that.  *root*
must be on ``sys.path``.

- ``mignodes.foo.Static`` (``static`` names where it lives): inputs
  ``structure`` and ``energy`` (*inp*), output ``energy`` (*out*);
- ``mignodes.foo.Other``: the same ports, so a port of that name on another
  class is at hand;
- ``mignodes.foo.Join``: a ``PortList`` input ``items`` (*items*);
- ``mignodes.foo.Pair`` (*pair* names where it lives): a group of two ``Static``
  nodes, the second fed by the first, with input ``structure`` (*pair_inp*) and
  output ``energy`` (the group's own, not renamed with *out*);
- ``othernodes.Static`` and ``othernodes.Join``: classes of the same names in
  another module.
"""

import importlib
import shutil
import sys
from pathlib import Path

HEADER = "from aiflow.core import PortList, Workflow, as_function_node, group_node\n"


def _function_node(name: str, inp: str, out: str) -> str:
    return f"""

@as_function_node({out!r})
def {name}(structure: str = "Al", {inp}: float = 0.0) -> float:
    return {inp} + len(structure)
"""


def _join(items: str) -> str:
    return f"""

@as_function_node("result")
def Join({items}: PortList = PortList(["p", "q"])) -> list:
    result = [value for _, value in {items}.items()]
    return result
"""


def install_library(
    root: Path,
    *,
    static: str = "mignodes.foo.Static",
    inp: str = "energy",
    out: str = "energy",
    items: str = "items",
    pair_inp: str = "structure",
    pair: str = "mignodes.foo.Pair",
) -> None:
    module, name = static.rsplit(".", 1)
    pair_module, pair_name = pair.rsplit(".", 1)
    package = root / "mignodes"
    package.mkdir(parents=True, exist_ok=True)
    (package / "__init__.py").write_text("")
    foo = bar = HEADER
    if module == "mignodes.foo":
        foo += _function_node(name, inp, out)
    else:
        bar += _function_node(name, inp, out)
        foo += f"from mignodes.bar import {name}\n"
    foo += _function_node("Other", "energy", "energy")
    foo += _join(items)
    group = f"""

@group_node("energy")
def {pair_name}({pair_inp}: str = "Al"):
    inner = Workflow({pair_name!r})
    inner.s = {name}(structure={pair_inp})
    inner.t = {name}({inp}=inner.s.outputs[{out!r}])
    return inner.t.outputs[{out!r}]
"""
    if pair_module == "mignodes.foo":
        foo += group
    else:
        if module == "mignodes.foo":
            bar += f"from mignodes.foo import {name}\n"
        bar += group
    (package / "foo.py").write_text(foo)
    (package / "bar.py").write_text(bar)
    (root / "othernodes.py").write_text(
        HEADER + _function_node("Static", "energy", "energy") + _join("items")
    )
    # A rewrite of the same size within a second would reuse stale bytecode.
    for cache in (root / "__pycache__", package / "__pycache__"):
        shutil.rmtree(cache, ignore_errors=True)
    importlib.invalidate_caches()
    forget_library()


def forget_library() -> None:
    for name in list(sys.modules):
        if name == "othernodes" or name.partition(".")[0] == "mignodes":
            del sys.modules[name]
