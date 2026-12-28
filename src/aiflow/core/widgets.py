"""Controls for a value the user sets: a slider, a choice, text, a checkbox.

A widget is plain data, so core stays headless.  It is declared on a port with
``Annotated`` (``value: Annotated[float, Slider(0, 1)] = 0.5``) and tells the
GUI which control to draw; it is also what an interactive node hands to
:func:`aiflow.core.interaction.ask`.  It is never part of a node's hash.

Each widget can say whether a value is acceptable (:meth:`Widget.validate`) and
read one from text (:meth:`Widget.parse`), which is how a console host asks.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import asdict, dataclass, replace
from typing import Any

_TRUE = {"y", "yes", "true", "t", "1"}
_FALSE = {"n", "no", "false", "f", "0"}


def option_list(options: Any) -> list:
    """*options* as a list: a sequence as it is, text split at commas."""
    if isinstance(options, str):
        return [part.strip() for part in options.split(",") if part.strip()]
    return list(options)


class Widget:
    """Base of the widgets; ``kind`` names the control to the GUI."""

    kind: str

    def validate(self, value: Any) -> Any:
        """*value*, if this widget accepts it; raise :class:`ValueError`."""
        return value

    def parse(self, text: str) -> Any:
        """The value *text* stands for; raise :class:`ValueError`."""
        return self.validate(text)

    def resolve(self, lookup: Callable[[str], Any]) -> Widget:
        """This widget with the limits it names filled in.

        A limit given as a string names another port of the node (``Slider(
        "minimum", "maximum")``, ``Choice("options")``); *lookup* gives that
        port's value, so the node's own settings decide the range.  A widget that
        names nothing is returned as it is.
        """
        return self

    def references(self) -> set[str]:
        """The ports of the node this widget takes its limits from."""
        return set()

    def to_dict(self) -> dict:
        """The JSON form the GUI receives."""
        return {"kind": self.kind, **asdict(self)}  # type: ignore[call-overload]


@dataclass(frozen=True)
class Slider(Widget):
    """A number in ``[min, max]``; an int when *min*, *max* and *step* are.

    Each of *min*, *max* and *step* is a number, or the name of another port of
    the node that holds it (see :meth:`Widget.resolve`).
    """

    min: float | str
    max: float | str
    step: float | str | None = None
    log: bool = False
    kind = "slider"

    def __post_init__(self):
        if isinstance(self.min, str) or isinstance(self.max, str):
            return  # checked once resolved
        if not self.min < self.max:
            raise ValueError(f"Slider needs min < max, got {self.min} and {self.max}")
        if self.log and self.min <= 0:
            raise ValueError("a log Slider needs min > 0")

    def references(self) -> set[str]:
        return {v for v in (self.min, self.max, self.step) if isinstance(v, str)}

    def resolve(self, lookup: Callable[[str], Any]) -> Widget:
        return replace(
            self,
            **{
                name: lookup(value)
                for name in ("min", "max", "step")
                if isinstance(value := getattr(self, name), str)
            },
        )

    @property
    def is_int(self) -> bool:
        return all(
            isinstance(v, int) and not isinstance(v, bool)
            for v in (self.min, self.max, self.step if self.step is not None else 1)
        )

    def validate(self, value: Any) -> Any:
        if isinstance(value, bool) or not isinstance(value, int | float):
            raise ValueError(f"{value!r} is not a number")
        if math.isnan(value) or not self.min <= value <= self.max:
            raise ValueError(f"{value} is outside [{self.min}, {self.max}]")
        return value

    def parse(self, text: str) -> Any:
        try:
            number = float(text)
        except ValueError:
            raise ValueError(f"{text!r} is not a number") from None
        if self.is_int and number.is_integer():
            number = int(number)
        return self.validate(number)


@dataclass(frozen=True)
class Choice(Widget):
    """One of *options*: a sequence, or the name of another port of the node
    that holds it, as a list or as text split at commas (see
    :meth:`Widget.resolve`)."""

    options: tuple | str
    kind = "choice"

    def __post_init__(self):
        if isinstance(self.options, str):
            return  # checked once resolved
        object.__setattr__(self, "options", tuple(self.options))
        if not self.options:
            raise ValueError("Choice needs at least one option")

    def references(self) -> set[str]:
        return {self.options} if isinstance(self.options, str) else set()

    def resolve(self, lookup: Callable[[str], Any]) -> Widget:
        if isinstance(self.options, str):
            return replace(self, options=option_list(lookup(self.options)))
        return self

    def to_dict(self) -> dict:
        return {"kind": self.kind, "options": list(self.options)}

    def validate(self, value: Any) -> Any:
        if value not in self.options:
            raise ValueError(f"{value!r} is not one of {list(self.options)}")
        return value

    def parse(self, text: str) -> Any:
        for option in self.options:
            if str(option) == text:
                return option
        raise ValueError(f"{text!r} is not one of {[str(o) for o in self.options]}")


@dataclass(frozen=True)
class Text(Widget):
    """A string, on several lines when *multiline*."""

    multiline: bool = False
    kind = "text"

    def validate(self, value: Any) -> Any:
        if not isinstance(value, str):
            raise ValueError(f"{value!r} is not text")
        return value


@dataclass(frozen=True)
class Checkbox(Widget):
    """A bool."""

    kind = "checkbox"

    def validate(self, value: Any) -> Any:
        if not isinstance(value, bool):
            raise ValueError(f"{value!r} is not True or False")
        return value

    def parse(self, text: str) -> Any:
        word = text.strip().lower()
        if word in _TRUE:
            return True
        if word in _FALSE:
            return False
        raise ValueError(f"{text!r} is not yes or no")
