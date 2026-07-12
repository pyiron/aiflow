"""
groups.py
─────────
Workflow-level group abstractions.

All structural graph logic (edge inspection, subgraph extraction,
grouping, ungrouping) lives in graph.py.  This module provides:

    NodeGroup               Thin metadata proxy over a Graph GroupNode
    WorkflowGroupFactory    Callable factory produced by @group_node
    group_node              Decorator: function → WorkflowGroupFactory

Note: WorkflowGroup has been merged into GroupNode.  A backward-
compatible alias ``WorkflowGroup = GroupNode`` is provided at the
bottom of this module for code that imports the old name directly.
"""

from __future__ import annotations

import copy as _copy
import inspect
import logging
from functools import wraps
from typing import Any, Optional, Union

from .node import Node, GroupNode, Port
from .ports import NotData

__all__ = [
    "NodeGroup",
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

    def __init__(self, kind: str, group: "NodeGroup | GroupNode"):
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
        if hasattr(group, "_resolve_to_boundary_port"):
            port = group._resolve_to_boundary_port(self._kind, port)

        self._aliases[alias] = port
        logging.info(
            "Group '%s' %s alias '%s' → %s/%s",
            group.label,
            self._kind,
            alias,
            port.node.label,
            port.label,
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
            f"Port '{port.label}' not found in inputs or outputs "
            f"of node '{node.label}'"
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
                f"No {self._kind} alias '{alias}' in "
                f"group '{self._group.label}'"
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
#  NodeGroup  — thin workflow-level proxy, no graph logic                      #
# =========================================================================== #


class NodeGroup:
    """
    Workflow-level proxy over a :class:`~node.GroupNode`.

    Created when the user writes::

        wf.prep = [wf.load, wf.clean, wf.encode]

    Parameters
    ----------
    label : str
        The group name / workflow attribute name.
    group_node : GroupNode
        The graph-level group node produced by Graph.group_nodes().
    graph : Graph
        The parent workflow's top-level graph.
    """

    def __init__(self, label: str, group_node: GroupNode, graph):
        self.label = label
        self._group_node = group_node
        self._graph = graph
        self.inputs = GroupPortRegistry("inputs", self)
        self.outputs = GroupPortRegistry("outputs", self)

    # ── Membership ────────────────────────────────────────────────────── #

    @property
    def node_labels(self) -> list[str]:
        return list(self._group_node.subgraph.nodes.keys())

    # ── Edge inspection ───────────────────────────────────────────────── #

    @property
    def internal_edges(self) -> list:
        return list(self._group_node.subgraph.edges)

    @property
    def incoming_edges(self) -> list:
        return [
            e for e in self._graph.edges if getattr(e, "target", None) == self.label
        ]

    @property
    def outgoing_edges(self) -> list:
        return [
            e for e in self._graph.edges if getattr(e, "source", None) == self.label
        ]

    @property
    def boundary_edges(self) -> dict[str, list]:
        return {
            "incoming": self.incoming_edges,
            "outgoing": self.outgoing_edges,
        }

    # ── Interface summary ─────────────────────────────────────────────── #

    @property
    def interface(self) -> dict:
        named_inputs = {a: (p.node.label, p.label) for a, p in self.inputs}
        named_outputs = {a: (p.node.label, p.label) for a, p in self.outputs}

        auto_inputs: dict[str, tuple] = {}
        for gport, bp in getattr(self._group_node, "_input_boundaries", {}).items():
            auto_inputs[gport] = (bp.internal_node_label, bp.internal_port_name)
        for gport, (nl, pl) in getattr(
            self._group_node, "_exposed_input_map", {}
        ).items():
            auto_inputs[gport] = (nl, pl)

        auto_outputs: dict[str, tuple] = {}
        for gport, bp in getattr(self._group_node, "_output_boundaries", {}).items():
            auto_outputs[gport] = (bp.internal_node_label, bp.internal_port_name)
        for gport, (nl, pl) in getattr(
            self._group_node, "_exposed_output_map", {}
        ).items():
            auto_outputs[gport] = (nl, pl)

        return {
            "inputs": {**auto_inputs, **named_inputs},
            "outputs": {**auto_outputs, **named_outputs},
        }

    # ── Port access ───────────────────────────────────────────────────── #

    def get_input_port(self, name: str):
        return self._group_node.inputs.ports.get(name)

    def get_output_port(self, name: str):
        return self._group_node.outputs.ports.get(name)

    def _resolve_to_boundary_port(self, kind: str, port: Port) -> Port:
        """Delegate to the underlying GroupNode."""
        return self._group_node._resolve_to_boundary_port(kind, port)

    # ── Subgraph extraction ───────────────────────────────────────────── #

    def as_subgraph(self):
        return self._group_node.subgraph

    # ── copy → GroupNode ──────────────────────────────────────────────── #

    def copy(self, name: Optional[str] = None) -> GroupNode:
        from .graph import Graph as _Graph

        wg_name = name or self.label
        new_graph = _Graph(label=wg_name)
        node_map: dict[str, Node] = {}

        for lbl, original in self._group_node.subgraph.nodes.items():
            new_node = _copy.deepcopy(original)
            new_node.label = lbl
            new_node._workflow = None
            new_node.inputs.node = new_node
            new_node.outputs.node = new_node
            for port in new_node.inputs.ports.values():
                port.node = new_node
            for port in new_node.outputs.ports.values():
                port.node = new_node
            new_graph.add_node(new_node)
            node_map[lbl] = new_node

        for edge in self._group_node.subgraph.edges:
            new_graph.add_edge(_copy.deepcopy(edge))

        wg = GroupNode(label=wg_name, subgraph=new_graph)

        # Re-bind named input aliases
        for alias, original_port in self.inputs:
            node_lbl = original_port.node.label
            port_lbl = original_port.label
            # If the stored port is a GroupNode boundary port, resolve to the
            # internal node.  Cross-group edges populate _input_boundaries but
            # NOT _exposed_input_map, so check both.
            if original_port.node is self._group_node:
                internal = self._group_node._exposed_input_map.get(port_lbl)
                if internal is None:
                    bp = self._group_node._input_boundaries.get(port_lbl)
                    if bp is not None:
                        internal = (bp.internal_node_label, bp.internal_port_name)
                if internal is not None:
                    node_lbl, port_lbl = internal
            if node_lbl in node_map and port_lbl in node_map[node_lbl].inputs.ports:
                src_port = node_map[node_lbl].inputs.ports[port_lbl]
                wg._bind_input_alias(alias, src_port)
            else:
                logging.warning(
                    "copy: could not rebind input alias '%s' → %s/%s",
                    alias, node_lbl, port_lbl,
                )

        # Re-bind named output aliases
        for alias, original_port in self.outputs:
            node_lbl = original_port.node.label
            port_lbl = original_port.label
            # If the stored port is a GroupNode boundary port, resolve to the
            # internal node.  Cross-group edges populate _output_boundaries but
            # NOT _exposed_output_map, so check both.
            if original_port.node is self._group_node:
                internal = self._group_node._exposed_output_map.get(port_lbl)
                if internal is None:
                    bp = self._group_node._output_boundaries.get(port_lbl)
                    if bp is not None:
                        internal = (bp.internal_node_label, bp.internal_port_name)
                if internal is not None:
                    node_lbl, port_lbl = internal
            if node_lbl in node_map and port_lbl in node_map[node_lbl].outputs.ports:
                src_port = node_map[node_lbl].outputs.ports[port_lbl]
                wg._bind_output_alias(alias, src_port)
            else:
                logging.warning(
                    "copy: could not rebind output alias '%s' → %s/%s",
                    alias, node_lbl, port_lbl,
                )

        # Copy auto-exposed boundary input ports
        for gport, bp in getattr(self._group_node, "_input_boundaries", {}).items():
            if bp.internal_node_label in node_map:
                port = node_map[bp.internal_node_label].inputs.ports.get(
                    bp.internal_port_name
                )
                if port and gport not in wg.inputs.ports:
                    wg._bind_input_alias(gport, port)

        for gport, (nl, pl) in getattr(
            self._group_node, "_exposed_input_map", {}
        ).items():
            if nl in node_map:
                port = node_map[nl].inputs.ports.get(pl)
                if port and gport not in wg.inputs.ports:
                    wg._bind_input_alias(gport, port)

        # Copy auto-exposed boundary output ports
        for gport, bp in getattr(self._group_node, "_output_boundaries", {}).items():
            if bp.internal_node_label in node_map:
                port = node_map[bp.internal_node_label].outputs.ports.get(
                    bp.internal_port_name
                )
                if port and gport not in wg.outputs.ports:
                    wg._bind_output_alias(gport, port)

        for gport, (nl, pl) in getattr(
            self._group_node, "_exposed_output_map", {}
        ).items():
            if nl in node_map:
                port = node_map[nl].outputs.ports.get(pl)
                if port and gport not in wg.outputs.ports:
                    wg._bind_output_alias(gport, port)

        logging.info(
            "NodeGroup '%s' copied → GroupNode '%s' "
            "(%d nodes, %d inputs, %d outputs)",
            self.label, wg_name, len(node_map),
            len(wg.inputs), len(wg.outputs),
        )
        return wg

    # ── Python data model ─────────────────────────────────────────────── #

    def __contains__(self, item: Union[str, Node]) -> bool:
        label = item if isinstance(item, str) else item.label
        return label in self._group_node.subgraph.nodes

    def __iter__(self):
        yield from self._group_node.subgraph.nodes.values()

    def __len__(self) -> int:
        return len(self._group_node.subgraph.nodes)

    def __repr__(self) -> str:
        members = ", ".join(self._group_node.subgraph.nodes.keys())
        return (
            f"NodeGroup('{self.label}', [{members}], "
            f"inputs={len(self.inputs)}, outputs={len(self.outputs)})"
        )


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
        self.node: Optional[Node] = None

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
        wraps(fn)(self)

    # ================================================================== #
    #  __call__                                                            #
    # ================================================================== #

    def __call__(self, **input_values: Any) -> GroupNode:
        from .node import RESERVED_PORTS, _RESERVED_PORT_DEFAULTS

        # Pop reserved-port kwargs that are not declared as function parameters.
        # Declared reserved ports are handled normally; undeclared ones are
        # added to the GroupNode after construction.
        reserved_overrides = {
            k: input_values.pop(k)
            for k in list(input_values)
            if k in RESERVED_PORTS and k not in self.input_aliases
        }

        unknown = set(input_values) - set(self.input_aliases)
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
        self._clear_sentinels(local_wf)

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

        # Factory metadata.
        import hashlib as _hashlib
        import inspect as _inspect

        wg._factory_name = self.group_name
        wg._factory_module = self._fn.__module__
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

        wg._factory_inputs = {
            alias: (
                input_values[alias]
                if alias in input_values
                else (
                    wg.inputs.ports[alias]._value
                    if alias in wg.inputs.ports
                    else None
                )
            )
            for alias in self.input_aliases
            if alias not in RESERVED_PORTS
        }

        # Add reserved ports that were passed as kwargs but not declared in
        # the factory function signature.
        for pname, pval in reserved_overrides.items():
            port_type, default = _RESERVED_PORT_DEFAULTS[pname]
            wg.inputs.add(
                pname, port_type=port_type, default=default,
                value=pval, has_explicit_default=True,
            )

        return wg

    # ================================================================== #
    #  Input alias resolution                                              #
    # ================================================================== #

    def _resolve_input_alias(
        self,
        wg: GroupNode,
        alias: str,
        raw: Any,
    ) -> Optional[Port]:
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

            matched: Optional[Port] = None

            for node in local_wf._graph.nodes.values():
                port = node.inputs.ports.get(alias)
                if port is not None and port._value == value:
                    matched = port
                    break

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
                    self.group_name, alias, value, reason,
                )

    def _find_port_by_value(
        self,
        wg_or_wrapper,
        value: Any,
    ) -> Optional[Port]:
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

    def _clear_sentinels(self, local_wf) -> None:
        self._sentinel_port_map = {}

        sig = inspect.signature(self._fn)
        fn_defaults: dict[str, Any] = {
            pname: param.default
            for pname, param in sig.parameters.items()
            if param.default is not inspect.Parameter.empty
        }

        for node in local_wf._graph.nodes.values():
            for port in node.inputs.ports.values():
                if not _is_sentinel(port._value):
                    continue

                sentinel = port._value
                alias = sentinel.alias

                self._sentinel_port_map[alias] = port

                if alias in fn_defaults:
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

    def _resolve_port(self, retval: Union[Node, Port]) -> Port:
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
            f"Return value must be a Node or Port, "
            f"got {type(retval).__name__}"
        )

    def _find_wired_port(
        self,
        wg: GroupNode,
        source: Union[Port, Node],
    ) -> Optional[Port]:
        source_label = (
            source.node.label if isinstance(source, Port) else source.label
        )
        for edge in wg.subgraph.edges:
            if getattr(edge, "source", None) == source_label:
                target_node = wg.subgraph.nodes.get(
                    getattr(edge, "target", None)
                )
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


def group_node(*output_aliases: str, name: Optional[str] = None):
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