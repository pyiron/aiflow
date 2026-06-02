"""
tests/fixtures/nodes.py
───────────────────────
Shared node definitions for unit tests.

All nodes defined here are at module level and therefore fully picklable
(pickle requires the class to be importable by dotted path at the module
level where it was defined).

Import in tests::

    from tests.fixtures.nodes import Add, Mul, Greet, Toggle, Square
"""

from core.node import as_function_node
from core.groups import group_node
from core import Workflow


# ── Arithmetic nodes ──────────────────────────────────────────────────────────


@as_function_node
def Add(x: float = 0.0, y: float = 0.0, store=False) -> float:
    result = x + y
    return result


@as_function_node
def Mul(x: float = 1.0, y: float = 1.0, store=False) -> float:
    result = x * y
    return result


@as_function_node("mean")
def Mean(values: list = None) -> float:
    mean = sum(values) / len(values) if values else 0.0
    return mean


# ── String / bool / int nodes (used for pickle type-preservation tests) ───────


@as_function_node("out")
def Greet(name: str = "world") -> str:
    out = f"hello {name}"
    return out


@as_function_node("out")
def Toggle(flag: bool = False) -> bool:
    out = not flag
    return out


@as_function_node("out")
def Square(n: int = 1) -> int:
    out = n * n
    return out


# ── WorkflowGroup factories ───────────────────────────────────────────────────


@group_node("sum")
def AddGroup(x: float = 0.0, y: float = 0.0):
    wf = Workflow("inner")
    wf.add = Add(x=x, y=y)
    return wf.add


@group_node("product", "total")
def MulAddGroup(x: float = 1.0, y: float = 1.0, z: float = 0.0):
    wf = Workflow("inner")
    wf.mul = Mul(x=x, y=y)
    wf.add = Add(x=wf.mul.outputs.result, y=z)
    return wf.mul, wf.add
