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

from aiflow.core import PortList, Workflow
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


# ── Non-primitive inputs (copies sent to workers) ─────────────────────────────
# ``data`` takes an array or a DataFrame: a value the save format drops.  Every
# constant below sums to 6.0, so a test can compare run results directly.


@as_function_node("total")
def Total(data: object = None, offset: float = 0.0) -> float:
    import numpy as np

    total = float(np.asarray(data).sum()) + offset
    return total


@as_function_node("data")
def PassOn(data: object = None) -> object:
    """Hands its input on: an upstream node for an edge into a group."""
    return data


@group_node("total")
def TotalGroup(data: object = None, offset: float = 0.0):
    wf = Workflow("TotalGroup")
    wf.total = Total(data=data, offset=offset)
    return wf.total


@group_node("total")
def ArrayConstTotalGroup(offset: float = 0.0):
    """A non-primitive constant inside the body, not on the surface."""
    import numpy as np

    wf = Workflow("ArrayConstTotalGroup")
    wf.total = Total(data=np.arange(4.0), offset=offset)
    return wf.total


@group_node("total")
def FrameConstTotalGroup(offset: float = 0.0):
    """As ArrayConstTotalGroup, with a DataFrame constant."""
    import pandas as pd

    wf = Workflow("FrameConstTotalGroup")
    wf.total = Total(
        data=pd.DataFrame({"a": [0.0, 1.0], "b": [2.0, 3.0]}), offset=offset
    )
    return wf.total


@group_node("total")
def NestedTotalGroup():
    """A TotalGroup one level down; its ``data`` is set on the inner group."""
    wf = Workflow("NestedTotalGroup")
    wf.inner = TotalGroup()
    return wf.inner
