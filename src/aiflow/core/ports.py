"""
ports.py
────────
Port primitives and type-checking utilities for the graph system.

Public API
----------
    NotData                 Sentinel for ports without a value
    Port                    Single typed port with value/default/ready state
    PortCollection          Ordered container for ports; supports dot + dict access
    PortList                Declaration of a variable-length group of input ports
    as_port_list            Coerce a default/annotation to a PortList, or None
    declared_port_list      The PortList a parameter's default/annotation declare
    get_port_list           Return the PortList a port declares, or None
    is_port_list_port       True when a port is a PortList declaration
    is_union                True for Union/Optional and ``X | Y`` alike
    resolve_port_types      A function's or dataclass's annotations, resolved

Internal helpers (not exported)
--------------------------------
    _resolve_type           Lazily resolve string type specs to real types
    _type_check             isinstance-compatible check supporting typing constructs
    _coerce_item_type       Normalise a PortList item type (string spec → real type)
    _item_type_to_str       Inverse of the above, for serialisation and codegen
"""

from __future__ import annotations

import inspect
import sys
import types
import typing
import warnings
import weakref
from typing import TYPE_CHECKING, Any

from ._html import html_table
from .widgets import Widget

if TYPE_CHECKING:
    from .node import Node

# ---------------------------------------------------------------------------
# Sentinel
# ---------------------------------------------------------------------------

NotData = "NotData"
"""Sentinel value assigned to ports that have no default and no value yet."""


# ---------------------------------------------------------------------------
# PortList — declaration of a variable number of input ports
# ---------------------------------------------------------------------------


class PortList:
    """Declares that one function parameter expands into *many* input ports.

    Used as a parameter default (or annotation) on ``@as_function_node`` and
    ``@group_node`` factories::

        @as_function_node("result")
        def Combine(c: str, inputs_list: PortList = PortList(["a", "b"])) -> list:
            # inputs_list == {"a": <value of port a>, "b": <value of port b>}
            return list(inputs_list.values())

    The declaring parameter becomes a *hidden* parent port; each entry in
    :attr:`labels` becomes a real, visible input port.  At execution time the
    parameter receives an ordered ``dict`` mapping child label to child value,
    in :attr:`labels` order.

    Ports can be appended, renamed and removed at runtime (from the GUI's
    "+" button, or programmatically via the ``*_port_list_*`` methods on
    :class:`PortCollection`).  :attr:`labels` is the single source of truth
    for which children exist and in what order.

    Parameters
    ----------
    labels:
        Initial child port names.  Order is significant and preserved.
    item_type:
        Port type given to every child port.  ``None`` renders the children
        as non-primitive (connection-only, no inline editor) in the GUI; set
        e.g. ``float`` to get editable fields.  ``PortList[float]`` is
        shorthand for exactly this — see :meth:`__class_getitem__`.  A string
        spec such as ``"Literal['a', 'b']"`` or ``"ase.atoms.Atoms"`` is
        resolved to a real type where possible, which is how generated code
        restores an item type without needing an extra import.
    prefix:
        Base name for auto-generated labels.  Defaults to the declaring
        parameter's name, i.e. ``inputs_list`` yields ``inputs_list_1``.
    required:
        When ``True`` (default) each child behaves like an undefaulted
        parameter: it starts as :data:`NotData` and executing with it unwired
        raises.  When ``False`` an unwired child arrives as ``None``.
    """

    def __init__(
        self,
        labels: "list[str] | tuple[str, ...] | None" = None,
        item_type: Any = None,
        prefix: str | None = None,
        required: bool = True,
    ):
        self.labels: list[str] = list(labels or [])
        self.item_type = _coerce_item_type(item_type)
        self.prefix = prefix
        self.required = required

    # ------------------------------------------------------------------ #
    #  Typed shorthand                                                     #
    # ------------------------------------------------------------------ #

    def __class_getitem__(cls, item_type: Any) -> "_PortListAlias":
        """``PortList[str]`` — a typed factory, also usable as an annotation.

        Equivalent spellings::

            items: PortList = PortList(["a", "b"], item_type=str)
            items: PortList = PortList[str](["a", "b"])
            items: PortList[str] = PortList(["a", "b"])
            items: PortList[str]                      # no default at all
        """
        return _PortListAlias(item_type)

    # ------------------------------------------------------------------ #
    #  Copying                                                             #
    # ------------------------------------------------------------------ #

    def copy(self) -> "PortList":
        """Return an independent copy.

        Signature defaults are evaluated once at ``def`` time and therefore
        shared by every node instance of a class.  ``_setup_ports`` stores a
        copy per node so that adding a port to one node cannot mutate its
        siblings or the class-level declaration.
        """
        return PortList(
            labels=list(self.labels),
            item_type=self.item_type,
            prefix=self.prefix,
            required=self.required,
        )

    # ------------------------------------------------------------------ #
    #  Label generation                                                    #
    # ------------------------------------------------------------------ #

    def next_label(self, taken: "set[str]", parent: str) -> str:
        """Return the first free ``<prefix|parent>_<n>`` name not in *taken*."""
        base = self.prefix or parent
        n = 1
        while f"{base}_{n}" in taken:
            n += 1
        return f"{base}_{n}"

    # ------------------------------------------------------------------ #
    #  Serialisation                                                       #
    # ------------------------------------------------------------------ #

    def to_dict(self) -> dict:
        """JSON-friendly state.  *item_type* becomes a resolvable string."""
        return {
            "labels": list(self.labels),
            "item_type": _item_type_to_str(self.item_type),
            "prefix": self.prefix,
            "required": self.required,
        }

    @classmethod
    def from_dict(cls, state: dict) -> "PortList":
        """Inverse of :meth:`to_dict`; unresolvable types are left as strings."""
        return cls(
            labels=state.get("labels") or [],
            item_type=state.get("item_type"),  # __init__ resolves the string
            prefix=state.get("prefix"),
            required=state.get("required", True),
        )

    # ------------------------------------------------------------------ #
    #  Dunder                                                              #
    # ------------------------------------------------------------------ #

    def __eq__(self, other: Any) -> bool:
        if not isinstance(other, PortList):
            return NotImplemented
        return (
            self.labels == other.labels
            and self.item_type == other.item_type
            and self.prefix == other.prefix
            and self.required == other.required
        )

    def __hash__(self):  # mutable → explicitly unhashable
        return NotImplemented

    def __len__(self) -> int:
        return len(self.labels)

    def __iter__(self):
        return iter(self.labels)

    def __contains__(self, label: str) -> bool:
        return label in self.labels

    def __repr__(self) -> str:
        extra = ""
        if self.item_type is not None:
            extra += f", item_type={_item_type_to_str(self.item_type)}"
        if self.prefix is not None:
            extra += f", prefix={self.prefix!r}"
        if not self.required:
            extra += ", required=False"
        return f"PortList({self.labels!r}{extra})"


class _PortListAlias:
    """``PortList[str]`` — a typed :class:`PortList` factory.

    Also valid as an annotation: ``items: PortList[str]`` declares a portlist
    of strings with no labels yet.  The class is deliberately *callable* so
    that :func:`typing.get_type_hints` accepts it when annotations are
    postponed (``from __future__ import annotations``) — a forward reference
    must evaluate to something type-like, and a callable qualifies.
    """

    __slots__ = ("item_type",)

    def __init__(self, item_type: Any):
        self.item_type = _coerce_item_type(item_type)

    def __call__(
        self,
        labels: "list[str] | tuple[str, ...] | None" = None,
        *,
        prefix: str | None = None,
        required: bool = True,
    ) -> "PortList":
        return PortList(
            labels, item_type=self.item_type, prefix=prefix, required=required
        )

    def to_port_list(self) -> "PortList":
        """The empty :class:`PortList` this alias declares as an annotation."""
        return PortList(item_type=self.item_type)

    def __eq__(self, other: Any) -> bool:
        if not isinstance(other, _PortListAlias):
            return NotImplemented
        return self.item_type == other.item_type

    def __hash__(self):
        return hash(("_PortListAlias", str(self.item_type)))

    def __repr__(self) -> str:
        return f"PortList[{_item_type_to_str(self.item_type)}]"


def as_port_list(candidate: Any) -> "PortList | None":
    """The :class:`PortList` *candidate* stands for, or ``None``.

    Accepts a ``PortList`` instance, the bare ``PortList`` class, a
    ``PortList[T]`` alias and the string forms of the latter two (annotations
    are strings when the defining module uses ``from __future__ import
    annotations``), so callers that inspect a parameter's default or
    annotation only need this one test.
    """
    if isinstance(candidate, PortList):
        return candidate
    if isinstance(candidate, _PortListAlias):
        return candidate.to_port_list()
    if candidate is PortList:
        return PortList()
    if isinstance(candidate, str):
        text = candidate.strip()
        if text == "PortList":
            return PortList()
        if text.startswith("PortList[") and text.endswith("]"):
            return PortList(item_type=text[len("PortList[") : -1].strip())
    return None


_port_types_cache: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()


def resolve_port_types(obj: Any, globalns: dict | None = None) -> dict[str, Any]:
    """The port types *obj*'s annotations declare, resolved as Python would.

    *obj* is a node's function (each annotated parameter, and ``"return"`` for
    its return annotation) or a dataclass (each annotated field).  Under
    ``from __future__ import annotations`` annotations are strings; each is
    evaluated against the globals of the module that defines *obj*, as
    :func:`typing.get_type_hints` does, so the future import makes no
    difference to the port types.  A function carries those globals; a class
    doesn't, and code run with ``exec`` has no module to find them in, so
    *globalns* gives the namespace that defined the class (and its bases from
    the same module); without it, the class's module is used.  An annotation that is not a string passes
    through.  A string the module's globals can't resolve may still name
    builtins and :mod:`typing` constructs (``"Optional[int]"``), as type
    strings read from documents do.

    Each annotation is resolved on its own: one that fails (a name imported
    only under ``TYPE_CHECKING``, an import that raises) stays the string, is
    not type checked, and warns, naming the node and the port.  The others
    still resolve.  Unannotated parameters are absent from the result.

    The result is computed once per *obj*: a node class asks for it every
    time it is instantiated.
    """
    try:
        return dict(_port_types_cache[obj])
    except KeyError:
        pass
    except TypeError:  # not weakly referenceable: resolve, don't cache
        return _resolve_annotations(obj, globalns)
    resolved = _resolve_annotations(obj, globalns)
    _port_types_cache[obj] = resolved
    return dict(resolved)


def _resolve_annotations(obj: Any, namespace: dict | None) -> dict[str, Any]:
    resolved: dict[str, Any] = {}
    for name, annotation, globalns, localns in _annotations(obj, namespace):
        if not isinstance(annotation, str):
            resolved[name] = annotation
            continue
        try:
            value = eval(annotation, globalns, localns)  # noqa: S307
            if isinstance(value, str):  # a quoted annotation, quoted again
                value = eval(value, globalns, localns)  # noqa: S307
        except Exception as exc:
            # Builtins and typing names resolve even where the module lacks
            # them, as they always have for type strings.
            value = _resolve_type(annotation)
            if isinstance(value, str):
                _warn_unresolved(obj, name, annotation, exc, namespace)
        resolved[name] = value
    return resolved


def _annotations(obj: Any, namespace: dict | None):
    """``(name, annotation, globals, locals)`` for each annotation of *obj*."""
    if isinstance(obj, type):
        for base in reversed(obj.__mro__):
            if namespace is not None and base.__module__ == obj.__module__:
                globalns = namespace
            else:
                module = sys.modules.get(base.__module__)
                globalns = getattr(module, "__dict__", {})
            localns = dict(vars(base))
            for name, annotation in inspect.get_annotations(base).items():
                yield name, annotation, globalns, localns
        return
    globalns = getattr(inspect.unwrap(obj), "__globals__", {})
    sig = inspect.signature(obj)
    for name, param in sig.parameters.items():
        if param.annotation is not inspect.Parameter.empty:
            yield name, param.annotation, globalns, None
    if sig.return_annotation is not inspect.Signature.empty:
        yield "return", sig.return_annotation, globalns, None


def _warn_unresolved(
    obj: Any, name: str, annotation: str, exc: Exception, namespace: dict | None
) -> None:
    """Warn at *obj*'s definition that the annotation of *name* stays a string."""
    port = "the return value" if name == "return" else f"port '{name}'"
    message = (
        f"Node '{getattr(obj, '__qualname__', obj)}': the type {annotation!r} of "
        f"{port} cannot be resolved ({type(exc).__name__}: {exc}); it stays a "
        f"string and values on it are not type checked."
    )
    code = getattr(inspect.unwrap(obj), "__code__", None)
    if code is not None:
        filename, lineno = code.co_filename, code.co_firstlineno
    else:
        # A class: its source, unless *namespace* says it isn't in its module.
        try:
            if namespace is not None:
                raise OSError
            filename = inspect.getsourcefile(obj)
            lineno = inspect.getsourcelines(obj)[1]
        except (OSError, TypeError):
            filename = None
        if filename is None:
            warnings.warn(message, UserWarning, stacklevel=5)
            return
    warnings.warn_explicit(
        message,
        UserWarning,
        filename,
        lineno,
        # Without a module, a warning from exec'd code ("<string>") is dropped.
        module=getattr(obj, "__module__", None) or filename,
    )


def declared_port_list(default: Any, annotation: Any) -> "PortList | None":
    """Return the :class:`PortList` a function parameter declares, or ``None``.

    *default* is the parameter's default and *annotation* its annotation as
    :func:`resolve_port_types` gives it; ``inspect.Parameter.empty`` stands
    for either being absent.

    Recognised forms::

        x: PortList = PortList(["a", "b"], item_type=str)   # documented form
        x: PortList = PortList[str](["a", "b"])             # typed shorthand
        x: PortList[str] = PortList(["a", "b"])             # type on the annotation
        x=PortList(["a", "b"])                              # no annotation
        x: PortList[str]                                    # no children yet
        x: PortList                                         # untyped, no children

    The default wins where both carry information, except for ``item_type``:
    an untyped default takes the annotation's item type, so the second and
    third spellings above are equivalent.

    An instance-as-annotation (``x: PortList(["a"])``) is accepted
    defensively but is not a supported form: it makes ``typing.get_type_hints``
    raise, which breaks the node catalogue's separate reflection path.
    """
    empty = inspect.Parameter.empty
    from_default = as_port_list(default) if default is not empty else None
    from_annotation = as_port_list(annotation) if annotation is not empty else None
    if from_default is None:
        return from_annotation
    if (
        from_default.item_type is None
        and from_annotation is not None
        and from_annotation.item_type is not None
    ):
        # Mutates the class-shared declared instance, which is normally the
        # thing to avoid — but the value comes from the same signature and is
        # therefore identical on every call, so the declaration stays the
        # single stable object that ``__reduce__`` compares against.
        from_default.item_type = from_annotation.item_type
    return from_default


def get_port_list(port: "Port") -> "PortList | None":
    """Return the :class:`PortList` *port* declares, or ``None``.

    ``_value`` is checked first because it holds the per-node copy and is the
    authoritative label list; ``type`` is checked last so that a bare
    ``x: PortList`` or ``x: PortList[str]`` annotation is also recognised.
    """
    for candidate in (port._value, port.default):
        if isinstance(candidate, PortList):
            return candidate
    if isinstance(port.type, (PortList, _PortListAlias)):
        return as_port_list(port.type)
    return None


def is_port_list_port(port: "Port") -> bool:
    """``True`` when *port* is a hidden PortList declaration (not a child)."""
    return get_port_list(port) is not None


# ---------------------------------------------------------------------------
# Internal type helpers
# ---------------------------------------------------------------------------


def _coerce_item_type(spec: Any) -> Any:
    """Normalise a :class:`PortList` item type.

    Real types and :mod:`typing` constructs pass through untouched.  A string
    is resolved — first as a dotted import path (``"ase.atoms.Atoms"``), then
    through :func:`_resolve_type` (``"int"``, ``"Literal['a', 'b']"``).  An
    unresolvable string is returned as-is; :func:`_type_check` treats an
    unknown spec as "skip validation", so a workflow referring to a type this
    interpreter cannot import still loads.
    """
    if not isinstance(spec, str):
        return spec

    if "." in spec:
        module_name, _, qualname = spec.rpartition(".")
        try:
            import importlib

            obj = importlib.import_module(module_name)
            for part in qualname.split("."):
                obj = getattr(obj, part)
            return obj
        except Exception:
            pass  # fall through: might still be a typing construct
    return _resolve_type(spec)


def _item_type_to_str(item_type: Any) -> str | None:
    """Inverse of :func:`_coerce_item_type`, for serialisation and codegen.

    Builtins give their bare name (``"int"``), other classes a dotted import
    path, and :mod:`typing` constructs their repr without the ``typing.``
    prefix — ``_resolve_type`` resolves ``"Literal['a', 'b']"`` but not
    ``"typing.Literal['a', 'b']"``.

    The result is a spec :func:`_coerce_item_type` reads back, for saved
    graphs and exported code; it is not the display string the GUI shows
    (``aiflow.gui.gui_utilities.type_to_str``).
    """
    if item_type is None:
        return None
    if isinstance(item_type, str):
        return item_type
    if isinstance(item_type, type):
        if item_type.__module__ == "builtins":
            return item_type.__name__
        return f"{item_type.__module__}.{item_type.__qualname__}"
    text = str(item_type)
    return text[len("typing.") :] if text.startswith("typing.") else text


def values_equal(a: Any, b: Any) -> bool:
    """Whether two user values are equal; never raises.

    ``True`` for the same object, otherwise ``bool(a == b)``.  A comparison that
    has no truth value (a numpy array of several elements, a DataFrame, any
    ``__eq__`` returning something that raises in a boolean context) counts as
    "not known to be equal": ``False``.  Use this wherever a port value, a
    default or a factory argument is compared; a bare ``==`` raises for them.
    """
    if a is b:
        return True
    try:
        return bool(a == b)
    except (ValueError, TypeError):
        return False


def is_union(tp: Any) -> bool:
    """True for ``Union[...]`` / ``Optional[...]`` and for ``X | Y``.

    Before Python 3.14, ``int | None`` is a :class:`types.UnionType`, which
    ``get_origin(tp) is Union`` misses.
    """
    return typing.get_origin(tp) in (typing.Union, types.UnionType)


def split_widget(port_type: Any) -> tuple[Any, Widget | None]:
    """*port_type* without ``Annotated``, and the widget it declared.

    ``Annotated[float, Slider(0, 1)]``, ``Optional[Annotated[...]]`` and
    ``Annotated[...] | None`` give ``float`` (resp. ``Optional[float]``) and the
    ``Slider``: the port's type is what it was without the widget.
    """
    if typing.get_origin(port_type) is typing.Annotated:
        base, *metadata = typing.get_args(port_type)
        inner, inner_widget = split_widget(base)
        declared = next((m for m in metadata if isinstance(m, Widget)), None)
        return inner, declared or inner_widget
    if is_union(port_type):
        parts = [split_widget(arg) for arg in typing.get_args(port_type)]
        if any(
            part != (arg, None) for part, arg in zip(parts, typing.get_args(port_type))
        ):
            widget = next((w for _, w in parts if w is not None), None)
            return typing.Union[tuple(t for t, _ in parts)], widget  # noqa: UP007
    return port_type, None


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
        # Serialised hints keep their module prefix ("typing.Optional[str]"),
        # which the bare names above cannot satisfy.
        ns["typing"] = typing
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
    * :data:`typing.Union` / :data:`typing.Optional` / ``X | Y``.
    * :data:`typing.Literal`.
    * Plain :class:`type` objects (``int → float`` coercion).
    * Unknown generics → permissive fallback.
    """
    from typing import Literal, get_args, get_origin

    if typ is None:
        return True

    # ── PortList declarations carry structure, not a checkable type ───────
    if typ is PortList or isinstance(typ, PortList):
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
    if is_union(typ):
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


#: Types allowed as a port *default*.  Defaults are rendered and edited in the
#: GUI and are written verbatim into the JSON workflow file, so they have to
#: round-trip through JSON unchanged.  Runtime port *values* are deliberately
#: unconstrained — they carry structures, arrays and engine objects.
_JSON_PRIMITIVE_TYPES = (bool, int, float, str, type(None))


def _is_json_primitive(value: Any) -> bool:
    """True for a JSON primitive, or a list/tuple/dict built only from those."""
    if isinstance(value, _JSON_PRIMITIVE_TYPES):
        return True
    if isinstance(value, (list, tuple)):
        return all(_is_json_primitive(v) for v in value)
    if isinstance(value, dict):
        return all(
            isinstance(k, str) and _is_json_primitive(v) for k, v in value.items()
        )
    return False


def validate_port_default(label: str, node: "Node", default: Any) -> None:
    """Raise :class:`TypeError` if *default* is not a JSON primitive.

    Keeping defaults primitive is what lets the GUI render an editable field for
    every port and lets ``Workflow.save()`` emit plain JSON.  It also keeps the
    "has this port been changed from its default?" test — used throughout
    serialisation — cheap and total: see
    :func:`aiflow.core.node._differs_from_default`.

    :class:`PortList` is exempt: it is an internal variadic-port marker, not a
    user-supplied value, and is expanded into real ports before serialisation.
    """
    if isinstance(default, PortList) or _is_json_primitive(default):
        return
    node_label = getattr(node, "label", None) or type(node).__name__
    raise TypeError(
        f"Default for port '{label}' on node '{node_label}' has type "
        f"'{type(default).__name__}', which is not supported. Port defaults must "
        f"be JSON primitives (bool, int, float, str, None, or lists/dicts of "
        f"those) so that the GUI can display them and the workflow can be saved "
        f"as JSON. Declare the port with a primitive default (typically None) "
        f"and supply the {type(default).__name__} as a value or via a connection "
        f"from another node instead."
    )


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

    #: The control the GUI draws for the port; class-level so a port built by
    #: ``__new__`` (``copy()``, unpickling) has one too.
    widget: Widget | None = None

    def __init__(
        self,
        label: str,
        node: "Node",
        port_type: type | str | None = None,
        default: Any = None,
        value: Any = None,
        has_explicit_default: bool = False,
        widget: Widget | None = None,
    ):
        self.label = label
        self.node = node
        # Normalize Literal defaults: Literal["a", "b"] → use "a" as the stored
        # default so the port always holds a real JSON primitive.  The Literal is
        # promoted to port_type when no explicit type was provided, preserving the
        # dropdown hint for the GUI.
        from typing import Literal as _Literal
        from typing import get_args, get_origin

        _lit_origin = get_origin(default)
        if _lit_origin is _Literal:
            _lit_args = get_args(default)
            if not _lit_args or not all(_is_json_primitive(a) for a in _lit_args):
                node_label = getattr(node, "label", None) or type(node).__name__
                raise TypeError(
                    f"Default for port '{label}' on node '{node_label}': "
                    f"Literal args must all be JSON primitives "
                    f"(bool, int, float, str, or None)."
                )
            if port_type is None:
                port_type = default
            default = _lit_args[0]
        # ``Annotated[T, widget]``: the port is a ``T`` that is drawn as *widget*
        # (one the port was copied with wins: a group's port keeps its child's).
        port_type, declared = split_widget(port_type)
        self.widget: Widget | None = widget or declared
        self.type = port_type
        validate_port_default(label, node, default)
        self._validate_widget(default)
        self.default = default
        # None for value means "not provided — use default".
        # To store an explicit None, set port._value = None directly after
        # construction (see PortCollection.add_with_value).
        self._value: Any = value if value is not None else default
        self.ready: bool = False
        self._connected: bool = False
        self._has_explicit_default: bool = has_explicit_default
        self._injected: bool = False
        # Label of the PortList parent this port was generated from; None for
        # ordinary ports and for the parent itself.
        self._portlist_parent: str | None = None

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
        self._validate_widget(new_value)
        self._value = new_value
        self.ready = True

    # ------------------------------------------------------------------ #
    #  Public helpers                                                      #
    # ------------------------------------------------------------------ #

    def set_value(self, value: Any) -> "Port":
        """Set value and mark ready. Mirrors :attr:`value` setter; returns *self*."""
        self.value = value
        return self

    @property
    def has_explicit_default(self) -> bool:
        """``True`` when the port's default was declared (including ``None``)
        and so counts towards the node's hash, see :attr:`default`."""
        return self._has_explicit_default

    def restore(self, value: Any, *, explicit_default: bool = True) -> None:
        """Put back a value read from storage, exactly as it was stored.

        Unlike the :attr:`value` setter this neither coerces nor type-checks:
        an ``int`` stored in a ``float`` port must come back as that ``int``,
        or the restored node would hash differently from the stored one.
        *explicit_default* sets :attr:`has_explicit_default`: a stored input
        was part of the stored hash, so it is explicit unless the caller is
        resetting the port to its default.  :attr:`ready` is left as it is.
        """
        self._value = value
        self._has_explicit_default = explicit_default

    def reset(self) -> "Port":
        """Reset to default and clear the *ready* flag."""
        self._value = self.default
        self.ready = False
        return self

    @property
    def connected(self) -> bool:
        """``True`` when an edge connects this port to another node's port."""
        return self._connected

    def source(self) -> "tuple[Node, str] | None":
        """The node and output handle feeding this input, read from the edges
        of the graph the node is in; the handle is ``"self"`` for an edge that
        passes the node itself.  ``None`` when the port is not connected.

        The last matching edge wins, as it did when ``Graph.add_edge`` recorded
        the source on the port.
        """
        if not self._connected:
            return None
        graph = self.node._graph
        if graph is None:
            return None
        for edge in reversed(graph.edges):
            if edge.target == self.node.label and edge.targetHandle == self.label:
                src = graph.nodes.get(edge.source)
                return None if src is None else (src, edge.sourceHandle)
        return None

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

    def resolved_widget(self) -> Widget | None:
        """The port's widget with the limits it names read from the node's other
        ports (:meth:`~aiflow.core.widgets.Widget.resolve`), or ``None`` when it
        has none or they do not make one: a port that does not exist yet, a
        connected or non-numeric value, a range with ``min >= max``."""
        if self.widget is None:
            return None
        ports = self.node.inputs.ports
        try:
            return self.widget.resolve(lambda label: ports[label].value)
        except (KeyError, TypeError, ValueError):
            return None

    def _validate_widget(self, value: Any, *, relational: bool = False) -> None:
        """Refuse a plain value the port's widget does not offer.  A reference
        (another port or node, a group's placeholder) is not a value to check.

        A widget whose limits are other ports' values is checked only with
        *relational*, when the node runs (:meth:`check_widget`): while a node is
        being set up the other ports are not final, so what is accepted would
        depend on the order the ports were set in."""
        if not isinstance(value, str | int | float):
            return
        if self.widget is not None and self.widget.references() and not relational:
            return
        widget = self.resolved_widget()
        if widget is not None:
            widget.validate(value)

    def check_widget(self) -> None:
        """Refuse the port's current value if its widget, with the limits the
        node's ports hold now, does not offer it."""
        try:
            self._validate_widget(self._value, relational=True)
        except ValueError as error:
            raise ValueError(
                f"input '{self.label}' of '{self.node.label}': {error}"
            ) from None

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
        # The GUI sends JSON numbers, so a float port typed as "1" arrives as
        # int.  json.dumps(1) != json.dumps(1.0), which would change the node
        # hash and lose the cache match for an otherwise unchanged value.
        if (
            self.type is float
            and isinstance(value, int)
            and not isinstance(value, bool)
        ):
            return float(value)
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


def resolve_port_value(port: Port) -> Any:
    """The value *port* holds, with every Port reference followed.

    ``Graph.add_edge`` stores the *source Port* in a connected target's
    ``_value`` so the GUI can show connectivity; whoever needs the data itself
    (a run wiring its inputs, a group pushing its surface values into its
    children, a copy sent to a worker) resolves it here, and nowhere else.
    """
    val = port._value
    depth = 0
    max_depth = 100
    while isinstance(val, Port):
        depth += 1
        if depth > max_depth:
            raise RuntimeError(
                f"Circular Port reference detected after {max_depth} "
                f"dereferences on port '{port.label}'"
            )
        val = val._value
    return val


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
        widget: Widget | None = None,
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
        widget:
            The control the GUI draws, when *port_type* does not carry one.
        """
        if name == "self":
            raise ValueError("'self' is a reserved port name.")
        self.ports[name] = Port(
            name, self.node, port_type, default, value, has_explicit_default, widget
        )

    # ------------------------------------------------------------------ #
    #  PortList children                                                   #
    #                                                                      #
    #  These five methods are the ONLY sanctioned way to mutate the        #
    #  parent-PortList / child-port pair.  Each one keeps                  #
    #  ``parent._value.labels`` (the source of truth) in step with         #
    #  ``self.ports`` and re-establishes port ordering, so no caller has   #
    #  to remember to do either.                                           #
    # ------------------------------------------------------------------ #

    def _port_list_parent(self, parent: str) -> PortList:
        """Return *parent*'s PortList, raising if it isn't one."""
        if parent not in self.ports:
            raise ValueError(f"Port '{parent}' not found")
        port_list = get_port_list(self.ports[parent])
        if port_list is None:
            raise ValueError(f"Port '{parent}' is not a PortList declaration")
        return port_list

    def reserved_names(self, extra: "set[str] | None" = None) -> set[str]:
        """Names a dynamic port may not take.

        Includes both port collections (a child must not shadow an output
        handle either), the reserved port names, and every attribute of this
        class — ``inputs.items`` resolves to the bound ``items()`` method, not
        to a port, so a port called ``items`` is unreachable by attribute
        access and must be rejected.
        """
        from .node import RESERVED_PORTS

        names = set(self.ports) | set(RESERVED_PORTS) | {"label", "self"}
        # dir(type(self)) catches methods; __dict__ catches the instance
        # attributes set in __init__ ("ports", "node"), which dir() on the
        # class alone would miss.
        names |= set(dir(type(self))) | set(self.__dict__)
        node = self.node
        for attr in ("inputs", "outputs"):
            other = getattr(node, attr, None)
            if other is not None and other is not self:
                names |= set(getattr(other, "ports", {}))
        return names | (extra or set())

    def _validate_new_port_name(self, name: str, parent: str) -> None:
        if not isinstance(name, str) or not name.isidentifier():
            raise ValueError(
                f"'{name}' is not a valid port name — port names must be "
                f"valid Python identifiers."
            )
        taken = self.reserved_names()
        # The name being replaced is legitimately "taken" by itself.
        if name in taken:
            raise ValueError(
                f"Cannot name a dynamic port of '{parent}' '{name}': the name "
                f"is already used by another port or is reserved."
            )

    def set_port_list(self, parent: str, labels: "list[str]") -> None:
        """Make *parent*'s children exactly *labels*, in that order.

        Idempotent: existing children keep their values, missing ones are
        created, extra ones are dropped.  Note this removes ports **without**
        touching edges — callers holding a :class:`~graph.Graph` must use
        ``Graph.remove_port_list_port`` so that edges are cleaned up too.
        """
        port_list = self._port_list_parent(parent)
        labels = list(labels)
        if len(set(labels)) != len(labels):
            raise ValueError(f"Duplicate port names in {labels!r}")

        for stale in [lbl for lbl in port_list.labels if lbl not in labels]:
            self.ports.pop(stale, None)
        port_list.labels = labels
        for label in labels:
            if label not in self.ports:
                self._create_port_list_child(parent, port_list, label)
            else:
                self.ports[label]._portlist_parent = parent
        self._reorder_port_list(parent)

    def add_port_list_port(self, parent: str, label: str | None = None) -> str:
        """Append one child to *parent*.  Returns the label actually used."""
        port_list = self._port_list_parent(parent)
        if label is None:
            label = port_list.next_label(self.reserved_names(), parent)
        self._validate_new_port_name(label, parent)
        self._create_port_list_child(parent, port_list, label)
        port_list.labels.append(label)
        self._reorder_port_list(parent)
        return label

    def remove_port_list_port(self, parent: str, label: str) -> None:
        """Drop child *label* from *parent* (does not touch edges)."""
        port_list = self._port_list_parent(parent)
        if label not in port_list.labels:
            raise ValueError(f"'{label}' is not a dynamic port of '{parent}'")
        port_list.labels.remove(label)
        self.ports.pop(label, None)
        self._reorder_port_list(parent)

    def rename_port_list_port(self, parent: str, old: str, new: str) -> None:
        """Rename child *old* to *new*, keeping its position and value."""
        port_list = self._port_list_parent(parent)
        if old not in port_list.labels:
            raise ValueError(f"'{old}' is not a dynamic port of '{parent}'")
        if new == old:
            return
        self._validate_new_port_name(new, parent)
        port = self.ports.pop(old)
        port.label = new
        self.ports[new] = port
        port_list.labels[port_list.labels.index(old)] = new
        self._reorder_port_list(parent)

    def _create_port_list_child(
        self, parent: str, port_list: PortList, label: str
    ) -> None:
        """Add one child port matching *port_list*'s item type and requiredness.

        ``required=True`` reproduces an undefaulted function parameter exactly
        (``NotData`` / ``ready=False``), so the existing readiness checks and
        the GUI's mandatory marker apply with no special-casing.
        """
        self.add(
            label,
            port_type=port_list.item_type,
            default=None,
            has_explicit_default=not port_list.required,
        )
        child = self.ports[label]
        child._value = NotData if port_list.required else None
        child.ready = not port_list.required
        child._portlist_parent = parent

    def _reorder_port_list(self, parent: str) -> None:
        """Move *parent*'s children to sit directly after it, in label order.

        Ports are stored in a plain dict, so a newly added port lands at the
        very end — for ``f(c, inputs_list=PortList([...]), d="x")`` that would
        put a new dynamic port after ``d``.  Rebuilding here keeps each group
        contiguous and in ``labels`` order while preserving the relative order
        of every other port, which is what the GUI's parallel arrays, code
        generation, and positional port indexing all rely on.
        """
        port_list = get_port_list(self.ports[parent])
        if port_list is None:
            return
        children = set(port_list.labels)
        rebuilt: dict[str, Port] = {}
        for name, port in self.ports.items():
            if name in children:
                continue
            rebuilt[name] = port
            if name == parent:
                for label in port_list.labels:
                    if label in self.ports:
                        rebuilt[label] = self.ports[label]
        self.__dict__["ports"] = rebuilt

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
        rows = [
            {
                "label": p.label,
                "type": (
                    p.type.__name__
                    if isinstance(p.type, type)
                    else (str(p.type).replace("typing.", "") if p.type else None)
                ),
                "value": p.value,
                "default": p.default,
                "ready": p.ready,
            }
            for p in self.ports.values()
        ]
        return html_table(rows, columns=["label", "type", "value", "default", "ready"])
