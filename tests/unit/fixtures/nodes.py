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

from typing import Optional

from aiflow.core import (
    PortList,
    Workflow,
    as_inp_dataclass_node,
    as_out_dataclass_node,
)
from aiflow.core.groups import group_node
from aiflow.core.node import as_function_node

# ── Arithmetic nodes ──────────────────────────────────────────────────────────


@as_function_node
def Add(x: float = 0.0, y: float = 0.0, store=False) -> float:
    result = x + y
    return result


@as_function_node
def Mul(x: float = 1.0, y: float = 1.0, store=False) -> float:
    result = x * y
    return result


@as_function_node
def ScaleBy(x: float, factor: float) -> float:
    """Both parameters are required: neither has a default to fall back on."""
    result = x * factor
    return result


@as_function_node("mean")
def Mean(values: list = None) -> float:
    mean = sum(values) / len(values) if values else 0.0
    return mean


@as_function_node
def EnergyTable(scale: float = 1.0, store=False):
    """A node whose output is a DataFrame."""
    import pandas as pd

    table = pd.DataFrame({"energy": [scale, 2 * scale]})
    return table


@as_function_node
def Need(x: float) -> float:
    """An input without a declared default."""
    y = x
    return y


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


# ── Every node kind, with optional ports ──────────────────────────────────────


@as_function_node("scaled")
def Scale(
    x: float = 1.0,
    factor: float | None = None,
    offset: Optional[int] = None,  # noqa: UP045  (node libraries still write Optional)
) -> float:
    """Scale *x* by *factor* and shift it by *offset*."""
    scaled = x * (1.0 if factor is None else factor) + (offset or 0)
    return scaled


@as_inp_dataclass_node
class Cutoffs:
    radius: float = 1.0
    shells: int | None = None


@as_out_dataclass_node
class EnergyReport:
    energy: float = 0.0
    converged: bool = False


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


@as_function_node
def SplitRange(x: float = 0.0, width: float = 1.0):
    low = x - width
    high = x + width
    return low, high


@group_node("upper")
def UpperBoundGroup(x: float = 0.0, width: float = 1.0):
    """A group whose alias comes off *one port* of a multi-output inner node."""
    wf = Workflow("inner")
    wf.span = SplitRange(x=x, width=width)
    return wf.span.outputs.high


# ── PortList (variable-arity input) nodes ─────────────────────────────────────


@as_function_node("result")
def Combine(
    c: str, inputs_list: PortList = PortList(["a", "b"]), d: str = "test"
) -> list:
    # inputs_list arrives as an ordered dict {label: value}
    result = list(inputs_list.values())
    return result


@as_function_node("result")
def JoinValues(items: PortList = PortList(["a", "b"])) -> list:
    result = [f"{k}={v}" for k, v in items.items()]
    return result


@as_function_node("result")
def TwoPortLists(
    left: PortList = PortList(["l1", "l2"]), right: PortList = PortList(["r1", "r2"])
) -> list:
    result = list(left.values()) + list(right.values())
    return result


@group_node("result")
def CombineGroup(inputs_list: PortList = PortList(["a", "b"])):
    wf = Workflow("CombineGroup")
    wf.combine = JoinValues(items=inputs_list)
    return wf.combine


# ── Typed PortList nodes (item_type drives the GUI's input widgets) ───────────


@as_function_node("result")
def SumInts(values: PortList = PortList[int](["a", "b"])) -> int:
    result = sum(values.values())
    return result


@as_function_node("result")
def JoinTexts(parts: PortList = PortList(["a", "b"], item_type=str)) -> str:
    result = "-".join(parts.values())
    return result


@as_function_node("result")
def OptionalFloats(
    nums: PortList = PortList[float](["a", "b"], required=False),
) -> list:
    result = [v for v in nums.values() if v is not None]
    return result


@group_node("result")
def SumIntsGroup(values: PortList = PortList[int](["a", "b"])):
    wf = Workflow("SumIntsGroup")
    wf.total = SumInts(values=values)
    return wf.total


@group_node("result")
def BroadcastGroup(x: float = 0.0):
    """A single boundary parameter fans out to two inner nodes."""
    wf = Workflow("inner")
    wf.shifted = Add(x=x, y=1.0)
    wf.scaled = Mul(x=x, y=2.0)
    wf.combined = Add(x=wf.shifted, y=wf.scaled)
    return wf.combined


# ── Nodes and groups carrying a non-primitive input ──────────────────────────


class Token:
    """A plain user object: picklable, compared by value."""

    def __init__(self, n):
        self.n = n

    def __eq__(self, other):
        return isinstance(other, Token) and other.n == self.n

    __hash__ = None


def make_value(kind: str):
    """One value of each kind that a port can carry, by name."""
    import numpy as np
    import pandas as pd

    return {
        "ndarray": lambda: np.arange(5),
        "dataframe": lambda: pd.DataFrame({"a": [1, 2]}),
        "list": lambda: [1, 2, 3],
        "dict": lambda: {"a": 1},
        "tuple": lambda: (1, 2),
        "np_int": lambda: np.int64(7),
        "object": lambda: Token(4),
        "primitive": lambda: 3,
    }[kind]()


def same_value(a, b) -> bool:
    import numpy as np
    import pandas as pd

    if type(a) is not type(b):
        return False
    if isinstance(a, pd.DataFrame):
        return a.equals(b)
    if isinstance(a, np.ndarray):
        return bool(np.array_equal(a, b))
    return bool(a == b)


@as_function_node("echoed")
def Echo(value: object = None, k: float = 0.0):
    echoed = value
    return echoed


@group_node("echoed")
def EchoGroup(value: object = None, k: float = 0.0):
    wf = Workflow("inner")
    wf.echo = Echo(value=value, k=k)
    return wf.echo


@group_node("echoed")
def BakedEchoGroup(kind: str = "ndarray", k: float = 0.0):
    wf = Workflow("inner")
    wf.echo = Echo(value=make_value(kind), k=k)
    return wf.echo


@group_node("echoed")
def NestedEchoGroup(k: float = 0.0):
    wf = Workflow("outer")
    wf.inner = EchoGroup(k=k)
    return wf.inner


# ── Nodes whose default is a primitive that other values compare equal to ────


@as_function_node("value")
def ZeroDefault(x: object = 0):
    value = x
    return value


@as_function_node("value")
def FloatZeroDefault(x: object = 0.0):
    value = x
    return value


@as_function_node("value")
def ContainerDefaults(
    items: object = [0],  # noqa: B006
    mapping: object = {"a": 1},  # noqa: B006
    nested: object = [[0]],  # noqa: B006
    pair: object = ({"a": 1},),
):
    value = (items, mapping, nested, pair)
    return value


@group_node("value")
def ZeroDefaultGroup(x: object = 0):
    wf = Workflow("inner")
    wf.n = ZeroDefault(x=x)
    return wf.n


# ── Values that cannot be compared with == in a boolean context ──────────────


class _Unbool:
    def __bool__(self):
        raise ValueError("The truth value is ambiguous")


class Ambiguous:
    """A user value whose ``==`` and ``!=`` return something with no truth value,
    as numpy arrays and pandas frames do."""

    def __eq__(self, other):
        return _Unbool()

    def __ne__(self, other):
        return _Unbool()

    __hash__ = None


@as_function_node("out")
def Hold(obj: object = None):
    out = obj
    return out


@as_function_node("out")
def HoldNumber(x: object = 0):
    out = x
    return out


@group_node("out")
def HoldGroup(obj: object = None):
    wf = Workflow("inner")
    wf.h = Hold(obj=obj)
    return wf.h
