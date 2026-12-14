"""The value codec: the values a saved workflow can hold.

A closed set of values is saved, both as JSON (:func:`encode` / :func:`decode`)
and as Python source (:func:`to_source`): JSON-native values (finite floats),
tuples, ``pathlib`` paths, ``inf`` / ``-inf`` / ``nan``, numpy arrays and
numpy scalars of bool, int or float dtype (arrays of at most
:data:`MAX_ARRAY_SIZE` elements), and lists and ``str``-keyed dicts of these.
Each decodes to an equal value of the same type.  Any other value raises
:class:`UnsavableValue`.

Values that JSON can't hold are written as tagged dicts,
``{"$aiflow": "<kind>", ...}``; a user dict with a ``"$aiflow"`` key of its own
is wrapped in the ``dict`` kind, so it never reads as a tag.
"""

from __future__ import annotations

import json
import math
import pathlib
import re
from typing import Any

import numpy as np

MAX_ARRAY_SIZE: int = 10_000

TAG = "$aiflow"

# Concrete paths are saved as ``Path`` and load as the platform's concrete
# class; pure paths keep their class.
_PATH_CLASSES = {
    pathlib.PosixPath: "Path",
    pathlib.WindowsPath: "Path",
    pathlib.PurePosixPath: "PurePosixPath",
    pathlib.PureWindowsPath: "PureWindowsPath",
}

_NUMPY_IMPORT = "import numpy as np"
_PATHLIB_IMPORT = "import pathlib"


class UnsavableValue(ValueError):
    """A value outside the codec's closed set.

    ``value`` is the offending value (for a container, the element that can't
    be saved); ``where`` names the port (``"node.port"``) when the caller
    gave it.
    """

    def __init__(self, value: Any, where: str | None = None):
        self.value = value
        self.where = where
        message = f"cannot save a value of type {_type_name(value)}"
        if isinstance(value, np.ndarray | np.generic):
            message += (
                f" with dtype {value.dtype} and {value.size} element(s); only "
                f"bool, int and float dtypes, and arrays of at most "
                f"{MAX_ARRAY_SIZE} elements, can be saved"
            )
        if where is not None:
            message = f"{where}: {message}"
        super().__init__(message)


def _type_name(value: Any) -> str:
    cls = type(value)
    if cls.__module__ == "builtins":
        return cls.__qualname__
    return f"{cls.__module__}.{cls.__qualname__}"


def _supported_dtype(dtype: np.dtype) -> bool:
    # Wider floats (longdouble) would lose precision as a Python float.
    return dtype.kind in "biu" or (dtype.kind == "f" and dtype.itemsize <= 8)


# Reading accepts only what encode writes.


def _path_class(name: str) -> type:
    if name not in _PATH_CLASSES.values():
        raise ValueError(f"unknown saved path class {name!r}")
    return getattr(pathlib, name)


def _array_dtype(name: str) -> np.dtype:
    dtype = np.dtype(name)
    if not _supported_dtype(dtype):
        raise ValueError(f"unsupported saved array dtype {name!r}")
    return dtype


def _scalar_type(name: str) -> type:
    cls = getattr(np, name, None)
    if not (
        isinstance(cls, type)
        and issubclass(cls, np.generic)
        and cls.__name__ == name
        and _supported_dtype(np.dtype(cls))
    ):
        raise ValueError(f"unsupported saved numpy scalar type {name!r}")
    return cls


# ---------------------------------------------------------------------- #
#  JSON                                                                    #
# ---------------------------------------------------------------------- #


def encode(value: Any, *, where: str | None = None) -> Any:
    """Return ``value`` as JSON data; raise :class:`UnsavableValue` if it is
    outside the closed set.  The result passes ``json.dumps(...,
    allow_nan=False)``."""
    cls = type(value)
    # Exact types: a subclass (a bool for an int, np.float64 for a float, a
    # named tuple for a tuple) would come back as a different type.
    if value is None or cls in (bool, int, str):
        return value
    if cls is float:
        if math.isfinite(value):
            return value
        return {TAG: "float", "value": repr(value)}
    if cls is list:
        return [encode(item, where=where) for item in value]
    if cls is tuple:
        return {TAG: "tuple", "items": [encode(item, where=where) for item in value]}
    if cls is dict:
        if not all(type(key) is str for key in value):
            raise UnsavableValue(value, where)
        items = {key: encode(item, where=where) for key, item in value.items()}
        return {TAG: "dict", "items": items} if TAG in value else items
    if cls in _PATH_CLASSES:
        return {TAG: "path", "class": _PATH_CLASSES[cls], "value": str(value)}
    if cls is np.ndarray:
        if not _supported_dtype(value.dtype) or value.size > MAX_ARRAY_SIZE:
            raise UnsavableValue(value, where)
        return {
            TAG: "ndarray",
            "dtype": str(value.dtype),
            "shape": list(value.shape),
            "data": [encode(item) for item in value.ravel().tolist()],
        }
    if (
        isinstance(value, np.generic)
        and getattr(np, cls.__name__, None) is cls  # not a subclass
        and _supported_dtype(value.dtype)
    ):
        # The type's name, not its dtype: np.longlong and np.int64 share a
        # dtype but are different types.
        return {
            TAG: "npscalar",
            "type": cls.__name__,
            "value": encode(value.item()),
        }
    raise UnsavableValue(value, where)


def decode(data: Any) -> Any:
    """Return the value :func:`encode` wrote as ``data``."""
    if isinstance(data, list):
        return [decode(item) for item in data]
    if not isinstance(data, dict):
        return data
    if TAG not in data:
        return {key: decode(item) for key, item in data.items()}
    kind = data[TAG]
    if kind == "float":
        return float(data["value"])
    if kind == "tuple":
        return tuple(decode(item) for item in data["items"])
    if kind == "dict":
        return {key: decode(item) for key, item in data["items"].items()}
    if kind == "path":
        return _path_class(data["class"])(data["value"])
    if kind == "ndarray":
        items = [decode(item) for item in data["data"]]
        return np.array(items, dtype=_array_dtype(data["dtype"])).reshape(data["shape"])
    if kind == "npscalar":
        return _scalar_type(data["type"])(decode(data["value"]))
    raise ValueError(f"unknown saved value kind {kind!r}")


# ---------------------------------------------------------------------- #
#  Python source                                                           #
# ---------------------------------------------------------------------- #


def to_source(value: Any, *, where: str | None = None) -> tuple[str, frozenset[str]]:
    """Return a Python expression for ``value`` and the import statements it
    needs; raise :class:`UnsavableValue` if it is outside the closed set.

    The expression evaluates to ``decode(encode(value))``.
    """
    imports: set[str] = set()
    expression = _source(encode(value, where=where), imports)
    return expression, frozenset(imports)


def string_literal(text: str) -> str:
    """Return a double-quoted Python string literal for ``text``."""
    # JSON's escapes are Python's; a lone surrogate can't be written as UTF-8,
    # so it is escaped too.
    return re.sub(
        "[\ud800-\udfff]",
        lambda match: f"\\u{ord(match.group()):04x}",
        json.dumps(text, ensure_ascii=False),
    )


def _source(data: Any, imports: set[str]) -> str:
    """The expression for encoded ``data``, adding its imports to ``imports``."""
    if isinstance(data, list):
        return "[" + ", ".join(_source(item, imports) for item in data) + "]"
    if isinstance(data, str):
        return string_literal(data)
    if not isinstance(data, dict):
        return repr(data)
    if TAG not in data:
        return _dict_source(data, imports)
    kind = data[TAG]
    if kind == "float":
        return f'float("{data["value"]}")'
    if kind == "tuple":
        items = [_source(item, imports) for item in data["items"]]
        return "(" + ", ".join(items) + ("," if len(items) == 1 else "") + ")"
    if kind == "dict":
        return _dict_source(data["items"], imports)
    if kind == "path":
        imports.add(_PATHLIB_IMPORT)
        return f"pathlib.{data['class']}({string_literal(data['value'])})"
    imports.add(_NUMPY_IMPORT)
    if kind == "ndarray":
        items = _source(data["data"], imports)
        return f"np.array({items}, dtype={string_literal(data['dtype'])}).reshape({tuple(data['shape'])!r})"
    # npscalar
    name = _scalar_type(data["type"]).__name__
    return f"np.{name}({_source(data['value'], imports)})"


def _dict_source(items: dict, imports: set[str]) -> str:
    entries = (
        f"{string_literal(key)}: {_source(item, imports)}"
        for key, item in items.items()
    )
    return "{" + ", ".join(entries) + "}"
