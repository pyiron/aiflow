"""
ports.py
────────
Port primitives and type-checking utilities for the graph system.

Public API
----------
    NotData                 Sentinel for ports without a value
    Port                    Single typed port with value/default/ready state
    PortCollection          Ordered container for ports; supports dot + dict access

Internal helpers (not exported)
--------------------------------
    _resolve_type           Lazily resolve string type specs to real types
    _type_check             isinstance-compatible check supporting typing constructs
"""

from __future__ import annotations

import typing
from typing import Any, Optional, TYPE_CHECKING

import pandas as pd

if TYPE_CHECKING:
    from .node import Node

# ---------------------------------------------------------------------------
# Sentinel
# ---------------------------------------------------------------------------

NotData = "NotData"
"""Sentinel value assigned to ports that have no default and no value yet."""


# ---------------------------------------------------------------------------
# Internal type helpers
# ---------------------------------------------------------------------------


def _resolve_type(type_spec: Any) -> Any:
    """Resolve a string type specification to a real Python type.

    Supports built-in types and :mod:`typing` constructs such as
    ``Optional[Literal['a', 'b']]``, ``List[int]``, ``Union[str, None]``.

    If the string cannot be resolved the original string is returned so that
    callers can decide to skip strict type validation for unknown external
    types.

    Parameters
    ----------
    type_spec:
        A type object or a string representation of one.

    Returns
    -------
    type | str
        The resolved type, or the original string when resolution fails.
    """
    if type_spec is None or not isinstance(type_spec, str):
        return type_spec
    try:
        import builtins

        ns: dict[str, Any] = {
            name: getattr(builtins, name)
            for name in dir(builtins)
            if not name.startswith("_")
        }
        ns.update(
            {
                name: getattr(typing, name)
                for name in dir(typing)
                if not name.startswith("_")
            }
        )
        return eval(type_spec, {}, ns)  # noqa: S307
    except Exception:
        return type_spec


def _type_check(value: Any, typ: Any) -> bool:
    """Return ``True`` if *value* conforms to *typ*.

    Handles:

    * ``None`` type → always passes.
    * String type specifications → resolved via :func:`_resolve_type`.
    * Node subclasses that wrap a dataclass via ``_original_dataclass``
      → unwrapped before checking.
    * :data:`typing.Union` / :data:`typing.Optional`.
    * :data:`typing.Literal`.
    * Plain :class:`type` objects (``int → float`` coercion).
    * Unknown generics → permissive fallback.
    """
    from typing import get_origin, get_args, Literal, Union

    if typ is None:
        return True

    # ── Resolve string specs ──────────────────────────────────────────────
    if isinstance(typ, str):
        resolved = _resolve_type(typ)
        if isinstance(resolved, str):
            return True
        typ = resolved

    # ── Unwrap Node dataclass wrappers ────────────────────────────────────
    if isinstance(typ, type) and hasattr(typ, "_original_dataclass"):
        typ = typ._original_dataclass

    origin = get_origin(typ)
    args = get_args(typ)

    # ── Union (including Optional) ────────────────────────────────────────
    if origin is Union:
        for arg in args:
            if get_origin(arg) is Literal:
                lit_args = get_args(arg)
                cleaned = value.strip("'\"") if isinstance(value, str) else value
                if cleaned in lit_args:
                    return True
        return any(_type_check(value, arg) for arg in args)

    # ── Literal ───────────────────────────────────────────────────────────
    if origin is Literal or (
        getattr(typ, "__origin__", None) is None and hasattr(typ, "__args__")
    ):
        try:
            cleaned = value.strip("'\"") if isinstance(value, str) else value
            return cleaned in args
        except Exception:
            pass

    # ── Plain type ────────────────────────────────────────────────────────
    if isinstance(typ, type):
        if typ is float and isinstance(value, (int, float)):
            return True
        return isinstance(value, typ)

    # ── Fallback ──────────────────────────────────────────────────────────
    try:
        return isinstance(value, typ)
    except Exception:
        return False


# ---------------------------------------------------------------------------
# Port
# ---------------------------------------------------------------------------


class Port:
    """A single typed data port belonging to a :class:`Node`.

    Ports carry a *value*, an optional *default*, a *type* annotation used
    for validation, a *ready* flag that indicates whether the port has
    received a value from an edge or execution result, and a *connected*
    flag managed by the :class:`~graph.Graph` when edges are added or
    removed.

    Parameters
    ----------
    label:
        Human-readable port identifier.
    node:
        The :class:`Node` that owns this port.
    port_type:
        Expected Python type (may be a string that is resolved lazily).
    default:
        Fallback value used when the port has not been supplied a value.
    value:
        Initial value.  When ``None`` the *default* is used as the stored
        ``_value``.  Pass an explicit non-``None`` value to override the
        default.

        .. note::
            To store an explicit ``None`` as the port value — rather than
            falling back to the default — set ``_value`` directly after
            construction::

                port = Port("x", node, float, default=0.0)
                port._value = None
                port.ready  = True

            This is what :meth:`PortCollection.add_with_value` and
            :meth:`_bind_input_alias` do internally.

    has_explicit_default:
        ``True`` when the wrapped function declared a default (including
        ``None``), allowing the executor to distinguish "no default" from
        "default is None".
    """

    NODE_CLASS_NAME_POSTFIX = "_Node"

    def __init__(
        self,
        label: str,
        node: "Node",
        port_type: type | str | None = None,
        default: Any = None,
        value: Any = None,
        has_explicit_default: bool = False,
    ):
        self.label = label
        self.node = node
        self.type = port_type
        self.default = default
        # None for value means "not provided — use default".
        # To store an explicit None, set port._value = None directly after
        # construction (see PortCollection.add_with_value).
        self._value: Any = value if value is not None else default
        self.ready: bool = False
        self._connected: bool = False
        self._has_explicit_default: bool = has_explicit_default
        self._injected: bool = False 

    # ------------------------------------------------------------------ #
    #  Value property                                                      #
    # ------------------------------------------------------------------ #

    @property
    def value(self) -> Any:
        """Current port value."""
        return self._value

    @value.setter
    def value(self, new_value: Any) -> None:
        """Validate and store *new_value*, then set :attr:`ready`."""
        new_value = self._coerce(new_value)
        _type_check(new_value, self.type)
        self._value = new_value
        self.ready = True

    # ------------------------------------------------------------------ #
    #  Public helpers                                                      #
    # ------------------------------------------------------------------ #

    def set_value(self, value: Any) -> "Port":
        """Set value and mark ready. Mirrors :attr:`value` setter; returns *self*."""
        self.value = value
        return self

    def set_input_value(self, value: Any) -> None:
        """Direct assignment used by graph execution wiring."""
        self.value = value

    def reset(self) -> "Port":
        """Reset to default and clear the *ready* flag."""
        self._value = self.default
        self.ready = False
        return self

    @property
    def connected(self) -> bool:
        """``True`` when an edge connects this port to another node's port."""
        return self._connected

    # ------------------------------------------------------------------ #
    #  Type-hint resolution (used by persistence layer)                   #
    # ------------------------------------------------------------------ #

    def type_hint(self, v: Any) -> Any:
        """Reconstruct *v* according to the port's type hint."""
        from pydoc import locate

        if self.type is None:
            return v

        if isinstance(self.type, str):
            if self.type == "builtins.NoneType":
                return v
            if self.type.endswith(self.NODE_CLASS_NAME_POSTFIX):
                my_type = self.type.replace(self.NODE_CLASS_NAME_POSTFIX, "")
                Cls = locate(my_type)
                return Cls().dataclass(**v["__getstate__"])
            # Try pydoc.locate first (handles fully-qualified names like
            # "pandas.DataFrame").  Then fall back to eval for builtins
            # ("int", "float", "str").  If both fail the type string is an
            # import alias ("pd.DataFrame") or is otherwise unresolvable; in
            # that case v is already the correct object (deserialized from
            # pickle) so return it directly rather than crashing.
            resolved = locate(self.type)
            if resolved is not None:
                try:
                    return resolved(v)
                except Exception:
                    return v
            try:
                return eval(self.type)(v)  # noqa: S307
            except Exception:
                return v

        if isinstance(v, dict):
            if "__import_path__" in v and "__getstate__" in v:
                import_path = v["__import_path__"]
                full_name = f"{import_path['module']}.{import_path['qualname']}"
                Cls = locate(full_name)
                state = v["__getstate__"]

                if Cls is not None:

                    # ── pandas DataFrame ──────────────────────────────────
                    # pd.DataFrame.__setstate__ expects the internal pandas
                    # state dict (_mgr, _typ, etc.) produced by __getstate__.
                    # Falling through to pd.DataFrame(state) would interpret
                    # the storage envelope as row data → garbled output.
                    try:
                        import pandas as _pd

                        if issubclass(Cls, _pd.DataFrame):
                            obj = _pd.DataFrame.__new__(_pd.DataFrame)
                            _pd.DataFrame.__setstate__(obj, state)
                            return obj
                    except Exception:
                        pass

                    # ── Node / dataclass nodes ────────────────────────────
                    try:
                        from .node import Node as _Node

                        new_object = Cls.__new__(Cls)
                        if (
                            isinstance(new_object, _Node)
                            and getattr(new_object, "node_type", None)
                            == "out_dataclass_node"
                        ):
                            return new_object.dataclass_type(**state)
                        new_object.__setstate__(state)
                        return new_object
                    except Exception:
                        pass

        return self.type(v)

    # ------------------------------------------------------------------ #
    #  Internal helpers                                                    #
    # ------------------------------------------------------------------ #

    def _coerce(self, value: Any) -> Any:
        """Strip quote wrapping and coerce string→numeric when appropriate."""
        if isinstance(value, str):
            stripped = value.strip("'\"")
            if stripped != value:
                value = stripped
        if isinstance(value, str):
            try:
                if self.type is float:
                    return float(value)
                if self.type is int:
                    return int(value)
            except Exception:
                pass
        return value

    # ------------------------------------------------------------------ #
    #  Dunder                                                              #
    # ------------------------------------------------------------------ #

    def __repr__(self) -> str:
        if self.type is None:
            type_repr = "None"
        elif isinstance(self.type, type):
            type_repr = self.type.__name__
        else:
            type_repr = str(self.type).replace("typing.", "")
        return (
            f"Port(label='{self.label}', type={type_repr}, "
            f"value={self.value}, default={self.default}, "
            f"ready={self.ready})"
        )


# ---------------------------------------------------------------------------
# PortCollection
# ---------------------------------------------------------------------------


class PortCollection:
    """Ordered container for :class:`Port` objects.

    Supports both attribute access (``node.inputs.x``) and dictionary
    access (``node.inputs['x']``).

    Parameters
    ----------
    node:
        The owning :class:`Node`.
    """

    def __init__(self, node: "Node"):
        self.node = node
        self.ports: dict[str, Port] = {}

    # ------------------------------------------------------------------ #
    #  Port registration                                                   #
    # ------------------------------------------------------------------ #

    def add(
        self,
        name: str,
        port_type: type | str | None = None,
        default: Any = None,
        value: Any = None,
        has_explicit_default: bool = False,
    ) -> None:
        """Register a new port.

        .. note::
            Passing ``value=None`` is equivalent to not passing ``value``
            at all — both cause the port to initialise ``_value`` from
            *default*.  To store an explicit ``None`` as the port value,
            use :meth:`add_with_value` or set ``port._value = None``
            directly after calling ``add``.

        Parameters
        ----------
        name:
            Port identifier.  ``"self"`` is reserved and will raise.
        port_type:
            Optional type annotation.
        default:
            Fallback value.
        value:
            Initial value (falls back to *default* when ``None``).
        has_explicit_default:
            See :class:`Port`.
        """
        if name == "self":
            raise ValueError("'self' is a reserved port name.")
        self.ports[name] = Port(
            name, self.node, port_type, default, value, has_explicit_default
        )

    # ------------------------------------------------------------------ #
    #  Access                                                              #
    # ------------------------------------------------------------------ #

    def __getattr__(self, name: str) -> Port:
        ports_dict = self.__dict__.get("ports", {})
        if name in ports_dict:
            return ports_dict[name]
        raise AttributeError(f"Port '{name}' not found in {self.__class__.__name__}")

    def __getitem__(self, name: str) -> Port:
        if name in self.ports:
            return self.ports[name]
        raise KeyError(f"Port '{name}' not found in {self.__class__.__name__}")

    def __setattr__(self, name: str, value: Any) -> None:
        if "ports" in self.__dict__ and name in self.__dict__["ports"]:
            self.__dict__["ports"][name].value = value
        else:
            super().__setattr__(name, value)

    def __contains__(self, name: str) -> bool:
        return name in self.ports

    def __iter__(self):
        return iter(self.ports.values())

    def __len__(self) -> int:
        return len(self.ports)

    # ------------------------------------------------------------------ #
    #  Dict-style helpers                                                  #
    # ------------------------------------------------------------------ #

    def items(self):
        return self.ports.items()

    def values(self):
        return self.ports.values()

    def keys(self):
        return list(self.ports.keys())

    # ------------------------------------------------------------------ #
    #  Rich display                                                        #
    # ------------------------------------------------------------------ #

    def _repr_html_(self) -> str:
        data = {
            "label": [p.label for p in self.ports.values()],
            "type": [
                (
                    p.type.__name__
                    if isinstance(p.type, type)
                    else (str(p.type).replace("typing.", "") if p.type else None)
                )
                for p in self.ports.values()
            ],
            "value": [p.value for p in self.ports.values()],
            "default": [p.default for p in self.ports.values()],
            "ready": [p.ready for p in self.ports.values()],
        }
        return pd.DataFrame(data)._repr_html_()
