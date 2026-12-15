"""
groups.py
─────────
Workflow-level group abstractions.

All structural graph logic (edge inspection, subgraph extraction,
grouping, ungrouping) lives in graph.py.  This module provides:

    GroupPortRegistry       Named boundary-port alias store (on GroupNode)
    WorkflowGroupFactory    Callable factory produced by @group_node
    group_node              Decorator: function → WorkflowGroupFactory

Note: WorkflowGroup has been merged into GroupNode.  A backward-
compatible alias ``WorkflowGroup = GroupNode`` is provided at the
bottom of this module for code that imports the old name directly.
"""

from __future__ import annotations

import inspect
import logging
from functools import wraps
from typing import Any

from .node import GroupNode, Node, Port
from .ports import (
    NotData,
    PortList,
    declared_port_list,
    get_port_list,
    resolve_port_types,
)

__all__ = [
    "GroupPortRegistry",
    "WorkflowGroupFactory",
    "group_node",
]


# =========================================================================== #
#  GroupPortRegistry                                                            #
# =========================================================================== #


class GroupPortRegistry:
    """
    Named alias store for group boundary ports.

    Accessed via ``wf.grp.inputs`` and ``wf.grp.outputs``.

    Assignment::

        wf.grp.inputs.my_label  = wf.child.inputs.port_name
        wf.grp.outputs.my_label = wf.child.outputs.port_name

    Read-back::

        port = wf.grp.outputs.features

    Deletion::

        del wf.grp.inputs.my_label
    """

    # Set with object.__setattr__ in __init__; declared so that type checkers
    # don't resolve them through __getattr__.
    _kind: str
    _group: GroupNode
    _aliases: dict[str, Port]

    def __init__(self, kind: str, group: "GroupNode"):
        object.__setattr__(self, "_kind", kind)
        object.__setattr__(self, "_group", group)
        object.__setattr__(self, "_aliases", {})

    # ── Assignment ────────────────────────────────────────────────────── #

    def __setattr__(self, alias: str, port: Any) -> None:
        if alias.startswith("_"):
            object.__setattr__(self, alias, port)
            return

        # ── Value assignment (scalar values, not Port objects) ────────────
        if self._kind == "inputs" and alias in self._aliases:
            if not isinstance(port, Port):
                self._aliases[alias].value = port
                return

        # ── Port assignment (alias creation/reassignment) ────────────────
        self._validate(alias, port)

        group = self._group
        # Delegate to _bind_input/output_alias so the alias appears in
        # GroupNode.inputs/outputs (PortCollection) as well as in _aliases.
        if self._kind == "inputs":
            group._bind_input_alias(alias, port)
        elif self._kind == "outputs":
            group._bind_output_alias(alias, port)
        else:
            port = group._resolve_to_boundary_port(self._kind, port)
            self._aliases[alias] = port
        logging.info(
            "Group '%s' %s alias '%s' → %s/%s",
            group.label,
            self._kind,
            alias,
            self._aliases.get(alias, port).node.label,
            self._aliases.get(alias, port).label,
        )

    def _validate(self, alias: str, port: Any) -> None:
        if not isinstance(port, Port):
            raise TypeError(
                f"Expected a Port instance, got {type(port).__name__}. "
                f"Usage: wf.grp.{self._kind}.{alias} = "
                f"wf.<node>.{self._kind}.<port_name>"
            )
        node_label = port.node.label
        if node_label not in self._group.node_labels:
            raise ValueError(
                f"Port '{port.label}' belongs to node '{node_label}', "
                f"which is not a member of group '{self._group.label}'. "
                f"Members: {self._group.node_labels}"
            )
        port_kind = self._resolve_kind(port)
        if port_kind != self._kind:
            raise ValueError(
                f"Port '{port.label}' is an {port_kind} port but was "
                f"assigned to group.{self._kind}. "
                f"Use: wf.grp.{port_kind}.{alias} = ..."
            )
        if alias in self._aliases:
            old = self._aliases[alias]
            logging.warning(
                "Group '%s': alias '%s' reassigned from %s/%s to %s/%s",
                self._group.label,
                alias,
                old.node.label,
                old.label,
                port.node.label,
                port.label,
            )

    def _resolve_kind(self, port: Port) -> str:
        node = port.node
        if port.label in node.inputs.ports:
            return "inputs"
        if port.label in node.outputs.ports:
            return "outputs"
        raise ValueError(
            f"Port '{port.label}' not found in inputs or outputs of node '{node.label}'"
        )

    # ── Read-back ─────────────────────────────────────────────────────── #

    def __getattr__(self, alias: str) -> Port:
        aliases = object.__getattribute__(self, "_aliases")
        if alias in aliases:
            return aliases[alias]
        raise AttributeError(
            f"Group '{self._group.label}' has no {self._kind} alias "
            f"'{alias}'. Available: {list(aliases)}"
        )

    # ── Deletion ──────────────────────────────────────────────────────── #

    def __delattr__(self, alias: str) -> None:
        if alias in self._aliases:
            del self._aliases[alias]
            logging.info(
                "Group '%s': removed %s alias '%s'",
                self._group.label,
                self._kind,
                alias,
            )
        else:
            raise AttributeError(
                f"No {self._kind} alias '{alias}' in group '{self._group.label}'"
            )

    # ── Inspection ────────────────────────────────────────────────────── #

    def __iter__(self):
        return iter(self._aliases.items())

    def __len__(self) -> int:
        return len(self._aliases)

    def keys(self):
        return list(self._aliases.keys())

    def __repr__(self) -> str:
        lines = [
            f"  {alias:20s} → {p.node.label}/{p.label}"
            for alias, p in self._aliases.items()
        ]
        header = f"Group '{self._group.label}' {self._kind}:"
        return "\n".join([header] + lines) if lines else f"{header} (none)"


# =========================================================================== #
#  Sentinel helpers (internal to WorkflowGroupFactory)                         #
# =========================================================================== #


class _SentinelPort:
    """
    Placeholder for undeclared inputs inside a @group_node function body.
    Used ONLY for alias discovery during WorkflowGroupFactory.__call__.
    """

    is_sentinel: bool = True

    def __init__(self, alias: str):
        self.alias = alias
        self.label = alias
        self.node: Node | None = None

    def __repr__(self) -> str:
        return f"_SentinelPort('{self.alias}')"


def _is_sentinel(value: Any) -> bool:
    return getattr(value, "is_sentinel", False) is True


class _GraphWrapper:
    """Minimal wrapper to give _find_port_by_value a ._graph attribute."""

    def __init__(self, graph):
        self._graph = graph


# =========================================================================== #
#  WorkflowGroupFactory                                                         #
# =========================================================================== #


class WorkflowGroupFactory:
    """
    Callable factory produced by @group_node.
    Each call returns a fresh, independent GroupNode.
    """

    def __init__(
        self,
        fn,
        group_name: str,
        input_aliases: list[str],
        output_aliases: list[str],
    ):
        self._fn = fn
        self.group_name = group_name
        self.input_aliases = input_aliases
        self.output_aliases = output_aliases
        self._sentinel_port_map: dict[str, Port] = {}
        # Aliases declared as PortList in the factory signature.  Their child
        # ports do not exist until the body has run, so their kwargs are held
        # back from the usual scalar/connection split and applied afterwards.
        self._portlist_aliases: dict[str, PortList] = {}
        port_types = resolve_port_types(fn)
        for pname, param in inspect.signature(fn).parameters.items():
            declared = declared_port_list(
                param.default, port_types.get(pname, inspect.Parameter.empty)
            )
            if declared is not None:
                self._portlist_aliases[pname] = declared
        wraps(fn)(self)

    # ================================================================== #
    #  __call__                                                            #
    # ================================================================== #

    def __call__(self, **input_values: Any) -> GroupNode:
        from .node import _RESERVED_PORT_DEFAULTS, RESERVED_PORTS

        # Pop reserved-port kwargs that are not declared as function parameters.
        # Declared reserved ports are handled normally; undeclared ones are
        # added to the GroupNode after construction.
        reserved_overrides = {
            k: input_values.pop(k)
            for k in list(input_values)
            if k in RESERVED_PORTS and k not in self.input_aliases
        }

        # PortList declarations are held back: the body must run before the
        # child ports exist, so they are materialised in _clear_sentinels.
        portlist_overrides = {
            k: input_values.pop(k)
            for k in list(input_values)
            if k in self._portlist_aliases
        }

        unknown = set(input_values) - set(self.input_aliases)
        # Kwargs naming a dynamic child of a PortList boundary are also unknown
        # at this point, for the same reason.  Defer them rather than reject.
        deferred_children: dict[str, Any] = {}
        if unknown and self._portlist_aliases:
            deferred_children = {k: input_values.pop(k) for k in unknown}
            unknown = set()
        if unknown:
            raise ValueError(
                f"Unknown input alias(es) {unknown} for group "
                f"'{self.group_name}'. Declared: {self.input_aliases}"
            )

        # Separate external Port/Node connections from scalar values.
        # External connections must NOT enter the inner workflow — they
        # belong to the outer graph and would corrupt the subgraph topology.
        external_connections: dict[str, Any] = {}
        scalar_values: dict[str, Any] = {}
        for alias, val in input_values.items():
            if isinstance(val, (Port, Node)):
                external_connections[alias] = val
            else:
                scalar_values[alias] = val

        # Build effective kwargs: sentinels for missing + external inputs,
        # scalars passed through directly.
        effective: dict[str, Any] = {}
        for alias in self.input_aliases:
            if alias in scalar_values:
                effective[alias] = scalar_values[alias]
            else:
                effective[alias] = _SentinelPort(alias)

        # Run the decorated function with sentinels for external inputs.
        return_value = self._fn(**effective)
        if not isinstance(return_value, (list, tuple)):
            return_value = [return_value]

        if len(return_value) != len(self.output_aliases):
            raise ValueError(
                f"@group_node declared {len(self.output_aliases)} output "
                f"alias(es) {self.output_aliases} but function returned "
                f"{len(return_value)} value(s)."
            )

        # Recover internal workflow.
        local_wf = self._extract_workflow(return_value)
        if local_wf is None:
            raise RuntimeError(
                f"Could not resolve internal Workflow from return value "
                f"of '{self.group_name}'."
            )

        # Clear sentinels; record alias→port mapping.
        self._clear_sentinels(local_wf, portlist_overrides)

        # Record scalar input ports.
        self._record_scalar_input_ports(local_wf, scalar_values)

        # Build GroupNode.
        wg = GroupNode(
            label=self.group_name,
            subgraph=local_wf._graph,
        )

        # Bind output aliases.
        for alias, retval in zip(self.output_aliases, return_value):
            port = self._resolve_port(retval)
            wg._bind_output_alias(alias, port)

        # Bind input aliases.
        # For external connections: bind the alias so the group-surface port
        # exists, then set its _value to the external Port/Node so that
        # Workflow._add_node's existing edge-inference loop picks it up.
        for alias in self.input_aliases:
            raw = effective[alias]
            port = self._resolve_input_alias(wg, alias, raw)
            if port is not None:
                wg._bind_input_alias(alias, port)

            # If this alias had an external connection, store it as the
            # group-surface port's _value so _add_node can create the edge.
            if alias in external_connections and alias in wg.inputs.ports:
                wg.inputs.ports[alias]._value = external_connections[alias]
                wg.inputs.ports[alias].ready = True

        # Register extra child ports that share an alias with the primary port.
        # These are not wired as group-surface boundary ports (the primary handles
        # that), but _forward_inputs must push the value into all of them.
        for alias, extra_ports in self._extra_sentinel_ports.items():
            wg._extra_exposed_input_map[alias] = [
                (p.node.label, p.label) for p in extra_ports
            ]

        # Kwargs naming a dynamic child of a PortList boundary.  These surface
        # ports only came into existence with the alias binding above, which is
        # why they could not be resolved with the rest.
        for name, value in deferred_children.items():
            gport = wg.inputs.ports.get(name)
            if gport is None:
                raise ValueError(
                    f"Unknown input alias '{name}' for group "
                    f"'{self.group_name}'. Declared: {self.input_aliases}; "
                    f"dynamic ports: {sorted(wg.inputs.ports)}"
                )
            if isinstance(value, (Port, Node)):
                # Left as the port's value so Workflow._add_node's edge
                # inference creates the edge, exactly as for a plain alias.
                gport._value = value
                gport.ready = True
            else:
                gport.value = value

        # Factory metadata.
        import hashlib as _hashlib
        import inspect as _inspect

        wg._factory_name = self.group_name
        wg._factory_module = self._fn.__module__
        # A factory defined inside a function cannot be imported from its module.
        wg._factory_nested = "<locals>" in self._fn.__qualname__
        # exec()'d factory functions have __module__=None; normalise so that
        # the stored _module_path is consistent with notebook-defined groups.
        _fn_module = self._fn.__module__ or "__main__"
        wg._module_path = f"{_fn_module}.{self.group_name}"
        try:
            _src = _inspect.getsource(self._fn)
            wg._factory_source = _src
            wg._factory_version = _hashlib.sha256(_src.encode()).hexdigest()[:16]
        except (OSError, TypeError):
            wg._factory_source = None
            wg._factory_version = "source_unavailable"

        def _factory_input(alias: str) -> Any:
            if alias in self._portlist_aliases:
                # The labels, not the PortList itself: this dict is replayed as
                # source by the code generator, where a list is a valid literal.
                surface = get_port_list(wg.inputs.ports.get(alias))
                return list(surface.labels) if surface is not None else None
            if alias in input_values:
                return input_values[alias]
            if alias in wg.inputs.ports:
                return wg.inputs.ports[alias]._value
            return None

        wg._factory_inputs = {
            alias: _factory_input(alias)
            for alias in self.input_aliases
            if alias not in RESERVED_PORTS
        }

        # What the signature declares as defaults, for the code generator: the
        # hash flag cleared below no longer says which parameters had one, and a
        # default of None looks the same as no default at all.
        wg._factory_defaults = {
            pname: param.default
            for pname, param in inspect.signature(self._fn).parameters.items()
            if pname in self.input_aliases
            and pname not in self._portlist_aliases
            and isinstance(param.default, (str, int, float, bool, type(None)))
        }

        # Add reserved ports that were passed as kwargs but not declared in
        # the factory function signature.
        for pname, pval in reserved_overrides.items():
            port_type, default = _RESERVED_PORT_DEFAULTS[pname]
            wg.inputs.add(
                pname,
                port_type=port_type,
                default=default,
                value=pval,
                has_explicit_default=True,
            )

        # _clear_sentinels marks every factory parameter that has a default as
        # explicitly defaulted, which forces it into the node hash.  That makes
        # the hash depend on the factory signature rather than on the values:
        # adding a new defaulted parameter changes the hash of every existing
        # call, so DB entries written before the parameter existed stop
        # matching after a reload.  Clear the flag for ports still sitting at
        # their default so the hash covers only values that actually differ.
        # `ready` is set independently by _clear_sentinels, so value
        # forwarding into the subgraph is unaffected.
        for alias, port in wg.inputs.ports.items():
            if alias in RESERVED_PORTS:
                continue
            if getattr(port, "_has_explicit_default", False):
                try:
                    if port._value == port.default:
                        port._has_explicit_default = False
                except Exception:
                    pass

        return wg

    # ================================================================== #
    #  Input alias resolution                                              #
    # ================================================================== #

    def _resolve_input_alias(
        self,
        wg: GroupNode,
        alias: str,
        raw: Any,
    ) -> Port | None:
        if _is_sentinel(raw):
            return self._sentinel_port_map.get(alias)

        if isinstance(raw, Port) or isinstance(raw, Node):
            return self._find_wired_port(wg, raw)

        port = self._sentinel_port_map.get(alias)
        if port is not None:
            return port

        return self._find_port_by_value(wg, raw)

    def _record_scalar_input_ports(
        self,
        local_wf,
        input_values: dict[str, Any],
    ) -> None:
        for alias, value in input_values.items():
            if isinstance(value, Port) or isinstance(value, Node):
                continue
            if alias in self._sentinel_port_map:
                continue

            matched: Port | None = None

            for node in local_wf._graph.nodes.values():
                port = node.inputs.ports.get(alias)
                if port is not None and port._value == value:
                    if matched is None:
                        matched = port
                    else:
                        # Additional sinks for the same scalar alias: track so
                        # _extra_exposed_input_map is populated (via __call__'s
                        # _extra_sentinel_ports transfer) and save_as_code emits
                        # `alias=alias` for all of them.
                        self._extra_sentinel_ports.setdefault(alias, []).append(port)

            if matched is None:
                matched = self._find_port_by_value(
                    _GraphWrapper(local_wf._graph), value
                )

            if matched is not None:
                self._sentinel_port_map[alias] = matched
            else:
                internal_port_values = {}
                for node_label, node in local_wf._graph.nodes.items():
                    port = node.inputs.ports.get(alias)
                    if port is not None:
                        internal_port_values[node_label] = port._value

                if internal_port_values:
                    port_detail = ", ".join(
                        f"{lbl}.{alias}={v!r}"
                        for lbl, v in internal_port_values.items()
                    )
                    reason = (
                        f"Internal node(s) have a port named '{alias}' but "
                        f"with a different value: {port_detail}. "
                        f"The factory body may use a hardcoded literal instead "
                        f"of the parameter."
                    )
                else:
                    reason = (
                        f"No internal node has an input port named '{alias}'. "
                        f"The factory body does not pass '{alias}' to any "
                        f"internal node constructor."
                    )

                logging.warning(
                    "group_node '%s': input alias '%s' = %r could not be "
                    "bound to any internal port.\n  Reason: %s",
                    self.group_name,
                    alias,
                    value,
                    reason,
                )

    def _find_port_by_value(
        self,
        wg_or_wrapper,
        value: Any,
    ) -> Port | None:
        graph = getattr(wg_or_wrapper, "_graph", None)
        if graph is None:
            # wg_or_wrapper is a GroupNode — use its subgraph
            graph = getattr(wg_or_wrapper, "subgraph", None)
        if graph is None:
            return None
        for node in graph.nodes.values():
            for port in node.inputs.ports.values():
                try:
                    if port._value == value:
                        return port
                except Exception:
                    if port._value is value:
                        return port
        return None

    # ================================================================== #
    #  Sentinel management                                                 #
    # ================================================================== #

    def _clear_sentinels(
        self, local_wf, portlist_overrides: dict | None = None
    ) -> None:
        self._sentinel_port_map = {}
        self._extra_sentinel_ports: dict[str, list] = {}
        portlist_overrides = portlist_overrides or {}

        sig = inspect.signature(self._fn)
        fn_defaults: dict[str, Any] = {
            pname: param.default
            for pname, param in sig.parameters.items()
            if param.default is not inspect.Parameter.empty
        }

        # list() because materialising a PortList adds ports to the collection
        # being iterated.
        for node in local_wf._graph.nodes.values():
            for port in list(node.inputs.ports.values()):
                if not _is_sentinel(port._value):
                    continue

                sentinel = port._value
                alias = sentinel.alias

                # First port seen for this alias becomes the boundary representative;
                # additional ports sharing the same alias are tracked separately so
                # _forward_inputs can push the value into all of them.
                if alias not in self._sentinel_port_map:
                    self._sentinel_port_map[alias] = port
                else:
                    self._extra_sentinel_ports.setdefault(alias, []).append(port)

                if alias in self._portlist_aliases:
                    self._materialise_port_list(
                        port,
                        alias,
                        self._portlist_aliases[alias],
                        portlist_overrides.get(alias),
                    )

                elif alias in fn_defaults:
                    fn_default = fn_defaults[alias]
                    port._value = fn_default
                    port.default = fn_default
                    port._has_explicit_default = True
                    port.ready = True

                elif port._has_explicit_default and port.default is not None:
                    port._value = port.default
                    port.ready = True

                else:
                    port._value = NotData
                    port.ready = False

    def _materialise_port_list(
        self,
        port: Port,
        alias: str,
        declared: PortList,
        override: Any,
    ) -> None:
        """Turn a sentinel on a PortList parameter into real child ports.

        The inner node arrived with whatever *its own* signature declared, so
        the ports it already has must be cleared before the factory's labels
        (or the caller's override) are applied.  The clearing runs through
        ``set_port_list`` on a per-node copy: ``get_port_list`` would otherwise
        fall back to ``port.default``, which is the declaration instance shared
        by every node of that class, and emptying that would strip the ports
        from every future instance.
        """
        collection = port.node.inputs
        # The inner port's own name, which need not match the factory's alias
        # (``JoinValues(items=inputs_list)`` binds alias "inputs_list" to port
        # "items").
        name = port.label

        labels = list(declared.labels)
        base = declared
        values: dict[str, Any] = {}
        if override is not None:
            if isinstance(override, PortList):
                base, labels = override, list(override.labels)
            elif isinstance(override, dict):
                labels, values = list(override), dict(override)
            elif isinstance(override, (list, tuple)):
                labels = list(override)
            else:
                raise ValueError(
                    f"Input alias '{alias}' of group '{self.group_name}' is a "
                    f"PortList; expected a list of port names, a dict of "
                    f"name -> value, or a PortList, got "
                    f"{type(override).__name__}."
                )

        current = get_port_list(port)
        per_node = current.copy() if current is not None else base.copy()
        per_node.labels = [
            lbl
            for lbl, p in collection.ports.items()
            if getattr(p, "_portlist_parent", None) == name
        ]
        port._value = per_node
        collection.set_port_list(name, [])

        per_node.item_type = base.item_type
        per_node.prefix = base.prefix
        per_node.required = base.required
        port.default = base
        port._has_explicit_default = True
        port.ready = True
        collection.set_port_list(name, labels)

        for label, value in values.items():
            child = collection.ports[label]
            if isinstance(value, (Port, Node)):
                child._value = value
                child.ready = True
            elif value is NotData:
                child._value = NotData
                child.ready = False
            else:
                child.value = value

    # ================================================================== #
    #  Private helpers                                                     #
    # ================================================================== #

    def _extract_workflow(self, return_values: list) -> Any:
        for rv in return_values:
            if isinstance(rv, Node):
                wf = getattr(rv, "_workflow", None)
                if wf is not None:
                    return wf
            node = getattr(rv, "node", None)
            if node is not None:
                wf = getattr(node, "_workflow", None)
                if wf is not None:
                    return wf
        return None

    def _resolve_port(self, retval: Node | Port) -> Port:
        if isinstance(retval, Port):
            return retval
        if isinstance(retval, Node):
            outputs = retval.outputs.ports
            if len(outputs) == 1:
                return list(outputs.values())[0]
            raise ValueError(
                f"Node '{retval.label}' has {len(outputs)} output ports. "
                f"Return a specific port explicitly: "
                f"return wf.node.outputs.port_name"
            )
        raise TypeError(
            f"Return value must be a Node or Port, got {type(retval).__name__}"
        )

    def _find_wired_port(
        self,
        wg: GroupNode,
        source: Port | Node,
    ) -> Port | None:
        source_label = source.node.label if isinstance(source, Port) else source.label
        for edge in wg.subgraph.edges:
            if getattr(edge, "source", None) == source_label:
                target_node = wg.subgraph.nodes.get(getattr(edge, "target", None))
                if target_node is not None:
                    return target_node.inputs.ports.get(
                        getattr(edge, "targetHandle", None)
                    )
        return None

    def __repr__(self) -> str:
        return (
            f"WorkflowGroupFactory('{self.group_name}', "
            f"inputs={self.input_aliases}, "
            f"outputs={self.output_aliases})"
        )


# =========================================================================== #
#  group_node decorator                                                         #
# =========================================================================== #


def group_node(*output_aliases: str, name: str | None = None):
    """
    Decorator: transform a workflow-building function into a reusable
    WorkflowGroupFactory.

    Parameters
    ----------
    *output_aliases : str
        Names for the output boundary ports.
    name : str, optional
        Override the factory's group name (defaults to function name).

    Examples
    --------
    ::

        @group_node("out")
        def my_group(x=1.0, y=2.0):
            wf = Workflow("my_group")
            wf.add = AddNode(a=x, b=y)
            return wf.add

        wf.grp = my_group(x=3.0)
    """

    def decorator(fn) -> WorkflowGroupFactory:
        sig = inspect.signature(fn)
        input_aliases = list(sig.parameters.keys())
        group_name = name or fn.__name__
        return WorkflowGroupFactory(
            fn=fn,
            group_name=group_name,
            input_aliases=input_aliases,
            output_aliases=list(output_aliases),
        )

    return decorator


# =========================================================================== #
#  Backward-compatibility alias                                                 #
# =========================================================================== #

# WorkflowGroup has been merged into GroupNode.
# This alias preserves imports in user code and legacy pickle files.
WorkflowGroup = GroupNode
