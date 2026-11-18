"""Small helpers for values, lists, objects and conditions.

Pure Python: nothing here imports a third-party package, so they work in any
workflow.  Sweeps over these values are in :mod:`aiflow.core.stdlib.controls`;
the comparisons and the logical ``And``, ``Or`` and ``Not`` give ``Branch`` and
loops their conditions.  They work on truth values: element-wise operations on
arrays belong in a node library.
"""

from aiflow.core import PortList, as_function_node


@as_function_node("item")
def GetItem(obj, index: int | str):
    return obj[index]


@as_function_node("list")
def Prepend(x, xs: list | None = None) -> list:
    if xs is None:
        xs = []
    return [x, *xs]


@as_function_node("list")
def Append(xs: list, x) -> list:
    if xs is None:
        xs = []
    return [*xs, x]


@as_function_node("list")
def ListOf(items: PortList = PortList(["x1", "x2"])) -> list:
    """Collect a variable number of inputs into a list.

    Add, rename and remove inputs with the "+" and "x" buttons on the node.
    """
    list_out = [v for v in items.values() if v is not None]
    return list_out


@as_function_node("list")
def ListOfStrings(
    items: PortList = PortList[str](["x1", "x2"], required=False),
) -> list:
    """Collect a variable number of text inputs into a list.

    Add, rename and remove inputs with the "+" and "x" buttons on the node.
    Typed ports get an editable field in the GUI; blank ones are skipped.
    """
    list_out = [v for v in items.values() if v is not None]
    return list_out


@as_function_node("list")
def ListOfIntegers(
    items: PortList = PortList[int](["x1", "x2"], required=False),
) -> list:
    """Collect a variable number of integer inputs into a list.

    Add, rename and remove inputs with the "+" and "x" buttons on the node.
    Typed ports get an editable field in the GUI; blank ones are skipped.
    """
    list_out = [v for v in items.values() if v is not None]
    return list_out


@as_function_node("list")
def ListOfFloats(
    items: PortList = PortList[float](["x1", "x2"], required=False),
) -> list:
    """Collect a variable number of float inputs into a list.

    Add, rename and remove inputs with the "+" and "x" buttons on the node.
    Typed ports get an editable field in the GUI; blank ones are skipped.
    """
    list_out = [v for v in items.values() if v is not None]
    return list_out


@as_function_node("list")
def ListOfBooleans(
    items: PortList = PortList[bool](["x1", "x2"], required=False),
) -> list:
    """Collect a variable number of boolean inputs into a list.

    Add, rename and remove inputs with the "+" and "x" buttons on the node.
    Typed ports get a checkbox in the GUI; blank ones are skipped.
    """
    list_out = [v for v in items.values() if v is not None]
    return list_out


@as_function_node("range")
def Range(start: int = 0, stop: int = 0, step: int = 1) -> list:
    """The integers ``start, start + step, …`` below ``stop``, as a list."""
    return list(range(start, stop, step))


@as_function_node("linspace")
def Linspace(
    x_min: float = 0,
    x_max: float = 10,
    num_points: int = 50,
    endpoint: bool = True,
) -> list:
    """``num_points`` evenly spaced values from ``x_min`` to ``x_max``, as a list.

    The values to sweep over: lattice constants, temperatures, a 1d mesh.
    ``endpoint`` says whether ``x_max`` is included.
    """
    num_points = int(num_points)
    if num_points <= 0:
        return []
    if num_points == 1:
        return [float(x_min)]
    step = (x_max - x_min) / (num_points - 1 if endpoint else num_points)
    linspace = [x_min + i * step for i in range(num_points)]
    if endpoint:
        linspace[-1] = float(x_max)  # exact, whatever the rounding
    return linspace


@as_function_node
def GetAttribute(obj, attr: str):
    """The attribute ``attr`` of ``obj``; a missing one raises ``AttributeError``."""
    value = getattr(obj, attr)
    return value


@as_function_node
def Print(x):
    """Print the input value."""
    print(f"Input value: {x}")
    return x


@as_function_node("or")
def Or(x, y) -> bool:
    """Whether ``x`` or ``y`` is true, as a condition (``bool(x) or bool(y)``)."""
    return bool(x) or bool(y)


@as_function_node("dict")
def DictOf(items: PortList = PortList(["key1", "key2"])) -> dict:
    """Collect a variable number of inputs into a dict keyed by port name.

    Add, rename and remove inputs with the "+" and "x" buttons on the node;
    each port's name is its key.
    """
    return dict(items)


@as_function_node("value")
def Value(literal: str = "None"):
    """The Python literal written in ``literal``: a number, string, list, tuple, dict, …

    Parsed with :func:`ast.literal_eval`, which evaluates literals only, never
    code.  Use it for a value the canvas has no input box for, such as the list
    of tuples a multi-label sweep takes: ``"[(1, 'a'), (2, 'b')]"``.  A port
    drops the quotes around a whole string, so a plain string goes into a
    ``str`` port directly, not through this node.
    """
    import ast

    return ast.literal_eval(literal)


@as_function_node("tuples")
def Zip(lists: PortList = PortList(["a", "b"])) -> list:
    """Pair up the entries of several lists: ``[(a[0], b[0]), (a[1], b[1]), …]``.

    The values a sweep over several labels takes, one tuple per cell.  The
    lists must have the same length.
    """
    return list(zip(*lists.values(), strict=True))


@as_function_node("tuples")
def Product(lists: PortList = PortList(["a", "b"])) -> list:
    """Every combination of the entries of several lists, as tuples.

    The values of a sweep over the full grid of several labels, one tuple per
    cell, the last list varying fastest.
    """
    import itertools

    return list(itertools.product(*lists.values()))


@as_function_node("length")
def Len(obj) -> int:
    """The number of entries of ``obj``."""
    return len(obj)


@as_function_node("equal")
def Equal(x, y):
    """Whether ``x == y``."""
    return x == y


@as_function_node("less")
def Less(x, y):
    """Whether ``x < y``."""
    return x < y


@as_function_node("greater")
def Greater(x, y):
    """Whether ``x > y``."""
    return x > y


@as_function_node("and")
def And(x, y) -> bool:
    """Whether ``x`` and ``y`` are both true, as a condition (``bool(x) and bool(y)``)."""
    return bool(x) and bool(y)


@as_function_node("not")
def Not(x) -> bool:
    """Whether ``x`` is false, as a condition (``not x``)."""
    return not x
