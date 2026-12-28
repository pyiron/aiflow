"""Nodes that take a value from the user.

Two kinds, told apart by when the user is asked:

* **Set on the canvas, before the run.**  ``IntSlider``, ``FloatSlider``,
  ``ComboBox``, ``Checkbox`` and ``TextInput`` return the value of their one
  control.  They are ordinary nodes: the value is an input, so changing it gives
  new keys downstream, and going back to an earlier value finds the earlier
  results.
* **Asked during the run.**  ``Confirm``, ``ChooseFrom``, ``AskNumber`` and
  ``AskText`` show the user a prompt, and a value from upstream to decide on,
  and return the answer.  They are declared ``interactive=True``: they run on
  the thread of the run and never restore a result.  What is downstream of them
  is keyed by the answer, so giving the same answer again reuses it.
"""

from typing import Annotated

from aiflow.core import as_function_node
from aiflow.core.interaction import ask
from aiflow.core.widgets import Checkbox as CheckboxWidget
from aiflow.core.widgets import Choice, Slider, Text, option_list


@as_function_node("value")
def IntSlider(
    value: Annotated[int, Slider("minimum", "maximum", "step")] = 50,
    minimum: int = 0,
    maximum: int = 100,
    step: int = 1,
) -> int:
    """An integer set with a slider between ``minimum`` and ``maximum``."""
    return value


@as_function_node("value")
def FloatSlider(
    value: Annotated[float, Slider("minimum", "maximum", "step")] = 0.5,
    minimum: float = 0.0,
    maximum: float = 1.0,
    step: float = 0.01,
) -> float:
    """A float set with a slider between ``minimum`` and ``maximum``."""
    return value


@as_function_node("value")
def ComboBox(
    value: Annotated[str, Choice("options")] = "a",
    options: str = "a, b, c",
) -> str:
    """One of ``options``, picked from a drop-down.

    ``options`` is text split at commas; connect a list to take them from
    upstream.
    """
    return value


@as_function_node("value")
def Checkbox(value: bool = False) -> bool:
    """A True/False switch."""
    return value


@as_function_node("value")
def TextInput(value: Annotated[str, Text()] = "") -> str:
    """Text typed in a box."""
    return value


@as_function_node("go", interactive=True)
def Confirm(prompt: str = "Continue?", value=None) -> bool:
    """Ask a yes/no question while the workflow runs and return the answer.

    ``value`` is shown with the prompt: connect the result the user is to
    decide on.  Feed the answer to ``Branch`` or ``WhileLoop`` to act on it.
    """
    go = ask(prompt, CheckboxWidget(), payload=value)
    return go


@as_function_node("choice", interactive=True)
def ChooseFrom(prompt: str = "Choose:", options: str = "a, b", value=None):
    """Ask the user to pick one of ``options`` while the workflow runs.

    ``options`` is text split at commas; connect a list to take them from
    upstream.
    """
    choice = ask(prompt, Choice(tuple(option_list(options))), payload=value)
    return choice


@as_function_node("number", interactive=True)
def AskNumber(
    prompt: str = "Value:",
    minimum: float = 0.0,
    maximum: float = 1.0,
    value=None,
) -> int | float:
    """Ask the user for a number between ``minimum`` and ``maximum`` while the
    workflow runs.  An int when both limits are ints."""
    number = ask(prompt, Slider(minimum, maximum), payload=value)
    return number


@as_function_node("text", interactive=True)
def AskText(prompt: str = "Text:", value=None) -> str:
    """Ask the user for text while the workflow runs."""
    text = ask(prompt, Text(), payload=value)
    return text
