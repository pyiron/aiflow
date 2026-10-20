"""Small helpers for lists, sequences and objects.

Pure Python: nothing here imports a third-party package, so they work in any
workflow.  Sweeps over these values are in :mod:`aiflow.core.stdlib.controls`.
"""

from aiflow.core import PortList, as_function_node


@as_function_node("value")
def Index(values: list, index: int):
    return values[index]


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
    """Get an attribute from an object."""
    try:
        value = obj.__getattribute__(attr)
    except AttributeError:
        value = None
    return value


@as_function_node
def SetAttribute(obj, attr: str, val: str) -> any:
    """Set an attribute on an object."""
    try:
        obj.__setattr__(attr, val)
    except AttributeError:
        print(f"Attribute {attr} not found in object {obj}")
    return obj


@as_function_node
def Print(x):
    """Print the input value."""
    print(f"Input value: {x}")
    return x


@as_function_node("or")
def Or(x, y):
    """Element-wise / boolean ``x | y``, e.g. to combine two masks."""
    return x | y


@as_function_node
def Sleep(seconds: float = 1.0, a: float = 0) -> None:
    """Sleep for a specified number of seconds.

    Parameters
    ----------
    seconds : float, optional
        Number of seconds to sleep (default: 1.0)

    Returns
    -------
    None
    """
    import time

    print("sleep: ", a)
    time.sleep(seconds)
    status = None
    return status


@as_function_node
def InputVector(vec: str = ""):
    try:
        vector = eval(vec)
    except Exception:
        vector = None
    return vector
