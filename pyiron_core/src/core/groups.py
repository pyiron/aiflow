"""
groups.py
─────────
Workflow-level group abstractions.

All structural graph logic (edge inspection, subgraph extraction,
grouping, ungrouping) lives in graph.py.  This module provides:

    NodeGroup               Thin metadata proxy over a Graph group
    WorkflowGroup           Self-contained workflow fragment (IS a GroupNode)
    WorkflowGroupFactory    Callable factory produced by @group_node
    group_node              Decorator: function → WorkflowGroupFactory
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
    "WorkflowGroup",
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

    def __init__(self, kind: str, group: "NodeGroup | WorkflowGroup"):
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
                f"No {self._kind} alias '{alias}' in " f"group '{self._group.label}'"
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
    Workflow-level proxy over a :class:`~graph.GroupNode`.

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

    def __init__(self, label: str, group_node, graph):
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
        if self._group_node is None:
            return port
        child_node_label = port.node.label
        child_port_label = port.label
        if kind == "outputs":
            for gport, bp in getattr(
                self._group_node, "_output_boundaries", {}
            ).items():
                if (
                    bp.internal_node_label == child_node_label
                    and bp.internal_port_name == child_port_label
                ):
                    return self._group_node.outputs.ports[gport]
            for gport, (nl, pl) in getattr(
                self._group_node, "_exposed_output_map", {}
            ).items():
                if nl == child_node_label and pl == child_port_label:
                    return self._group_node.outputs.ports[gport]
        else:
            for gport, bp in getattr(self._group_node, "_input_boundaries", {}).items():
                if (
                    bp.internal_node_label == child_node_label
                    and bp.internal_port_name == child_port_label
                ):
                    return self._group_node.inputs.ports[gport]
            for gport, (nl, pl) in getattr(
                self._group_node, "_exposed_input_map", {}
            ).items():
                if nl == child_node_label and pl == child_port_label:
                    return self._group_node.inputs.ports[gport]
        return port

    # ── Subgraph extraction ───────────────────────────────────────────── #

    def as_subgraph(self):
        return self._group_node.subgraph

    # ── copy → WorkflowGroup ─────────────────────────────────────────── #

    def copy(self, name: Optional[str] = None) -> "WorkflowGroup":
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

        wg = WorkflowGroup(name=wg_name, graph=new_graph, node_map=node_map)

        # Re-bind named input aliases
        for alias, original_port in self.inputs:
            node_lbl = original_port.node.label
            port_lbl = original_port.label
            if node_lbl in node_map and port_lbl in node_map[node_lbl].inputs.ports:
                src_port = node_map[node_lbl].inputs.ports[port_lbl]
                wg._bind_input_alias(alias, src_port)
            else:
                logging.warning(
                    "copy: could not rebind input alias '%s' → %s/%s",
                    alias,
                    node_lbl,
                    port_lbl,
                )

        # Re-bind named output aliases
        for alias, original_port in self.outputs:
            node_lbl = original_port.node.label
            port_lbl = original_port.label
            if node_lbl in node_map and port_lbl in node_map[node_lbl].outputs.ports:
                src_port = node_map[node_lbl].outputs.ports[port_lbl]
                wg._bind_output_alias(alias, src_port)
            else:
                logging.warning(
                    "copy: could not rebind output alias '%s' → %s/%s",
                    alias,
                    node_lbl,
                    port_lbl,
                )

        # Copy auto-exposed boundary ports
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
            "NodeGroup '%s' copied → WorkflowGroup '%s' "
            "(%d nodes, %d inputs, %d outputs)",
            self.label,
            wg_name,
            len(node_map),
            len(wg.inputs),
            len(wg.outputs),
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


def _reconstruct_workflow_group() -> "WorkflowGroup":
    """
    Pickle reconstruction helper for WorkflowGroup.

    Returns an uninitialised WorkflowGroup shell; pickle then calls
    __setstate__ on it to restore the full state.  We cannot use
    __new__ directly in __reduce__ args because __new__ bypasses
    __init__ and leaves subgraph unset.

    Instead we return a minimal shell created via object.__new__ —
    __setstate__ calls WorkflowGroup.__init__ explicitly as its
    first step.
    """
    return object.__new__(WorkflowGroup)


# =========================================================================== #
#  WorkflowGroup — IS a GroupNode                                             #
# =========================================================================== #


class WorkflowGroup(GroupNode):
    """
    A self-contained, reusable workflow fragment that IS a GroupNode.

    Produced by WorkflowGroupFactory.__call__() and NodeGroup.copy().

    Because WorkflowGroup inherits from GroupNode (which inherits from Node):

    * Workflow.__setattr__ handles it via the ``isinstance(value, Node)``
      branch — no special-casing needed.
    * graph.run() executes it directly via GroupNode.execute().
    * All port wiring, edge creation, and GUI rendering work without
      modification.
    * _add_node_edge() creates correct edges automatically.

    The GroupPortRegistry (``input_registry`` / ``output_registry``) provides
    the named-alias API used by WorkflowGroupFactory for alias binding.
    The actual PortCollections (``self.inputs`` / ``self.outputs``) inherited
    from Node are what the graph execution engine uses.
    """

    def __init__(
        self,
        name: str,
        graph: "Graph",
        node_map: dict[str, Node],
    ):
        super().__init__(label=name, subgraph=graph)

        self._input_boundaries: dict[str, "BoundaryPort"] = {}
        self._output_boundaries: dict[str, "BoundaryPort"] = {}
        self._exposed_input_map: dict[str, tuple] = {}
        self._exposed_output_map: dict[str, tuple] = {}
        self._node_map: dict[str, Node] = node_map
        self._input_registry = GroupPortRegistry("inputs", self)
        self._output_registry = GroupPortRegistry("outputs", self)

        # Set _module_path so serialisation/deserialisation works correctly.
        # Graph.__setstate__ uses this to reconstruct nodes via get_node_from_path.
        # For WorkflowGroup the type is saved as "GroupNode" (ends with "GroupNode")
        # which triggers the GroupNode branch in __setstate__, not get_node_from_path.
        self._module_path = f"{self.__class__.__module__}.{self.__class__.__name__}"
        self._source = None

    # ── node_labels — required by GroupPortRegistry.validate ─────────── #

    @property
    def node_labels(self) -> list[str]:
        return list(self.subgraph.nodes.keys())

    # ── Named-alias registries ────────────────────────────────────────── #

    @property
    def input_registry(self) -> GroupPortRegistry:
        return self._input_registry

    @property
    def output_registry(self) -> GroupPortRegistry:
        return self._output_registry

    # ── Interface summary ─────────────────────────────────────────────── #

    @property
    def interface(self) -> dict:
        return {
            "inputs": {a: (p.node.label, p.label) for a, p in self._input_registry},
            "outputs": {a: (p.node.label, p.label) for a, p in self._output_registry},
        }

    # ── Alias binding helpers ─────────────────────────────────────────── #

    def _bind_input_alias(self, alias: str, child_port: Port) -> None:
        from .graph import BoundaryPort

        if alias in self.inputs.ports:
            # Port already exists — update value directly
            p = self.inputs.ports[alias]
            p._value = child_port._value  # direct assignment — None preserved
            p.ready = child_port.ready
            self._input_registry._aliases[alias] = child_port
            return

        # Create port WITHOUT passing value through Port.__init__
        # (Port.__init__ loses None via "value if value is not None else default")
        self.inputs.add(
            alias,
            port_type=child_port.type,
            default=child_port.default,
            has_explicit_default=child_port._has_explicit_default,
            # value intentionally omitted — set directly below
        )
        p = self.inputs.ports[alias]
        p._value = child_port._value  # direct assignment — None preserved
        p.ready = child_port.ready

        bp = BoundaryPort(
            group_port_name=alias,
            internal_node_label=child_port.node.label,
            internal_port_name=child_port.label,
            is_input=True,
        )
        self._input_boundaries[alias] = bp
        self._exposed_input_map[alias] = (child_port.node.label, child_port.label)
        self._input_registry._aliases[alias] = child_port

    def _bind_output_alias(self, alias: str, child_port: Port) -> None:
        """
        Register *alias* as an output boundary port backed by *child_port*.

        Adds to:
        - self.outputs PortCollection (used by graph execution engine)
        - self._output_boundaries     (BoundaryPort metadata)
        - self._exposed_output_map    (child node/port mapping)
        - self._output_registry       (named alias API)
        """
        from .graph import BoundaryPort

        if alias in self.outputs.ports:
            self._output_registry._aliases[alias] = child_port
            return

        self.outputs.add(
            alias,
            port_type=child_port.type,
            default=child_port.default,
            value=child_port._value,
            has_explicit_default=child_port._has_explicit_default,
        )
        self.outputs.ports[alias].ready = child_port.ready

        bp = BoundaryPort(
            group_port_name=alias,
            internal_node_label=child_port.node.label,
            internal_port_name=child_port.label,
            is_input=False,
        )
        self._output_boundaries[alias] = bp
        self._exposed_output_map[alias] = (child_port.node.label, child_port.label)
        self._output_registry._aliases[alias] = child_port

    # ── Compatibility shim ────────────────────────────────────────────── #

    @property
    def embedding_node(self) -> "WorkflowGroup":
        """WorkflowGroup IS the node — return self."""
        return self

    # ── execute() is inherited from GroupNode ─────────────────────────── #
    # GroupNode.execute() calls:
    #   _forward_inputs()          → pushes group input port values to children
    #   self.subgraph.run()        → executes the internal graph
    #   _collect_subgraph_outputs() → pulls child output values to group ports
    # This is exactly what WorkflowGroup needs.

    def __repr__(self) -> str:
        return (
            f"WorkflowGroup('{self.label}', "
            f"nodes={self.node_labels}, "
            f"inputs={list(self.inputs.ports)}, "
            f"outputs={list(self.outputs.ports)})"
        )

    def copy(self) -> "WorkflowGroup":
        """
        Deep-copy this WorkflowGroup, preserving the subgraph and all
        boundary metadata.  Overrides Node.copy() which uses __new__ and
        would bypass __init__, leaving self.subgraph unset.
        """
        import copy as _copy
        from .graph import Graph as _Graph, BoundaryPort

        # Build a new internal graph with copied nodes
        new_graph = _Graph(label=self.subgraph.label)
        node_map: dict[str, Node] = {}

        for lbl, original in self.subgraph.nodes.items():
            new_node = _copy.deepcopy(original)
            new_node.label = lbl
            new_node._workflow = None
            new_node.inputs.node = new_node
            new_node.outputs.node = new_node
            for port in new_node.inputs.ports.values():
                port.node = new_node
            for port in new_node.outputs.ports.values():
                port.node = new_node
            new_graph.nodes[lbl] = new_node
            node_map[lbl] = new_node

        for edge in self.subgraph.edges:
            new_graph.edges.append(_copy.deepcopy(edge))

        # Create new WorkflowGroup via __init__ (sets subgraph correctly)
        new_wg = WorkflowGroup(
            name=self.label,
            graph=new_graph,
            node_map=node_map,
        )

        # Copy boundary metadata
        new_wg._input_boundaries = {
            k: BoundaryPort(
                group_port_name=v.group_port_name,
                internal_node_label=v.internal_node_label,
                internal_port_name=v.internal_port_name,
                is_input=v.is_input,
            )
            for k, v in self._input_boundaries.items()
        }
        new_wg._output_boundaries = {
            k: BoundaryPort(
                group_port_name=v.group_port_name,
                internal_node_label=v.internal_node_label,
                internal_port_name=v.internal_port_name,
                is_input=v.is_input,
            )
            for k, v in self._output_boundaries.items()
        }
        new_wg._exposed_input_map = dict(self._exposed_input_map)
        new_wg._exposed_output_map = dict(self._exposed_output_map)

        # Copy input ports with their values
        for port_name, port in self.inputs.ports.items():
            if port_name not in new_wg.inputs.ports:
                new_wg.inputs.add(
                    port_name,
                    port_type=port.type,
                    default=port.default,
                    value=port._value,
                    has_explicit_default=port._has_explicit_default,
                )
            else:
                p = new_wg.inputs.ports[port_name]
                p._value = port._value
                p.ready = port.ready
                p._has_explicit_default = port._has_explicit_default
                p.default = port.default

        # Copy output ports with their values
        for port_name, port in self.outputs.ports.items():
            if port_name not in new_wg.outputs.ports:
                new_wg.outputs.add(
                    port_name,
                    port_type=port.type,
                    default=port.default,
                    value=port._value,
                    has_explicit_default=port._has_explicit_default,
                )
            else:
                p = new_wg.outputs.ports[port_name]
                p._value = port._value
                p.ready = port.ready
                p._has_explicit_default = port._has_explicit_default
                p.default = port.default

        # Rebind registry aliases to copied ports
        for alias, orig_port in self._input_registry._aliases.items():
            child_node = node_map.get(orig_port.node.label)
            if child_node is not None:
                child_port = child_node.inputs.ports.get(orig_port.label)
                if child_port is not None:
                    new_wg._input_registry._aliases[alias] = child_port

        for alias, orig_port in self._output_registry._aliases.items():
            child_node = node_map.get(orig_port.node.label)
            if child_node is not None:
                child_port = child_node.outputs.ports.get(orig_port.label)
                if child_port is not None:
                    new_wg._output_registry._aliases[alias] = child_port

        new_wg.parent = self.parent
        new_wg.expanded = self.expanded
        new_wg._graph = self._graph

        return new_wg

    #######################################################################
    # helpers for pickle serialization
    #######################################################################
    def __getstate__(self) -> dict:
        from .node import _serialise_port  # module-level function

        input_aliases = {
            alias: (port.node.label, port.label)
            for alias, port in self._input_registry._aliases.items()
            if port.node is not None
        }
        output_aliases = {
            alias: (port.node.label, port.label)
            for alias, port in self._output_registry._aliases.items()
            if port.node is not None
        }

        state = {
            "type": "core.groups.WorkflowGroup",
            "label": self.label,
            "parent": (
                self.parent
                if isinstance(self.parent, str)
                else getattr(self.parent, "label", None) if self.parent else None
            ),
            "expanded": getattr(self, "expanded", False),
            "input_ports": {
                name: _serialise_port(port) for name, port in self.inputs.ports.items()
            },
            "output_ports": {
                name: _serialise_port(port) for name, port in self.outputs.ports.items()
            },
            "input_boundaries": {
                gport: bp.to_dict() for gport, bp in self._input_boundaries.items()
            },
            "output_boundaries": {
                gport: bp.to_dict() for gport, bp in self._output_boundaries.items()
            },
            "exposed_input_map": {
                k: list(v) for k, v in self._exposed_input_map.items()
            },
            "exposed_output_map": {
                k: list(v) for k, v in self._exposed_output_map.items()
            },
            "input_aliases": {
                alias: (port.node.label, port.label)
                for alias, port in self._input_registry._aliases.items()
                if port.node is not None
            },
            "output_aliases": {
                alias: (port.node.label, port.label)
                for alias, port in self._output_registry._aliases.items()
                if port.node is not None
            },
            "subgraph": self.subgraph.__getstate__(),
            # Factory metadata for DB reconstruction
            "factory_name": getattr(self, "_factory_name", None),
            "factory_module": getattr(self, "_factory_module", None),
            "factory_version": getattr(self, "_factory_version", None),
            "factory_source": getattr(self, "_factory_source", None),
            "factory_inputs": getattr(self, "_factory_inputs", {}),
        }
        return state

    def __setstate__(self, state: dict) -> None:
        from .graph import Graph as _Graph, BoundaryPort
        from .node import _restore_port_from_dict

        # ── Detect save format ─────────────────────────────────────────────
        # New format: has "subgraph" key (saved by WorkflowGroup.__getstate__)
        # Old format: no "subgraph" key (saved by Graph.__getstate__ which
        #             stores children flat with "parent" field; subgraph is
        #             reconstructed by Graph.__setstate__ Pass 2)
        has_new_format = "subgraph" in state

        if has_new_format:
            # ── New format: reconstruct subgraph from nested state ─────────
            subgraph = _Graph()
            subgraph.__setstate__(state["subgraph"])
            node_map = dict(subgraph.nodes)
        else:
            # ── Old format: subgraph is empty; Graph.__setstate__ Pass 2
            #    will populate it by inserting children whose parent == label.
            subgraph = _Graph()
            node_map = {}

        # Call __init__ — sets self.subgraph, self.inputs, self.outputs, etc.
        WorkflowGroup.__init__(
            self,
            name=state["label"],
            graph=subgraph,
            node_map=node_map,
        )

        self.parent = state.get("parent")
        self.expanded = state.get("expanded", False)

        # ── Boundary metadata ──────────────────────────────────────────────
        self._input_boundaries = {
            gport: BoundaryPort.from_dict(d)
            for gport, d in state.get("input_boundaries", {}).items()
        }
        self._output_boundaries = {
            gport: BoundaryPort.from_dict(d)
            for gport, d in state.get("output_boundaries", {}).items()
        }
        self._exposed_input_map = {
            k: tuple(v) for k, v in state.get("exposed_input_map", {}).items()
        }
        self._exposed_output_map = {
            k: tuple(v) for k, v in state.get("exposed_output_map", {}).items()
        }

        # ── Port restoration ───────────────────────────────────────────────
        # New format uses "input_ports"/"output_ports"
        # Old format uses "group_input_ports"/"group_output_ports"
        input_ports_key = "input_ports" if has_new_format else "group_input_ports"
        output_ports_key = "output_ports" if has_new_format else "group_output_ports"

        for port_name, pdata in state.get(input_ports_key, {}).items():
            _restore_port_from_dict(self.inputs, port_name, pdata)

        for port_name, pdata in state.get(output_ports_key, {}).items():
            _restore_port_from_dict(self.outputs, port_name, pdata)

        # ── Registry aliases ───────────────────────────────────────────────
        # Only restorable in new format (old format has no alias serialisation)
        if has_new_format:
            for alias, (node_lbl, port_lbl) in state.get("input_aliases", {}).items():
                child_node = subgraph.nodes.get(node_lbl)
                if child_node is not None:
                    child_port = child_node.inputs.ports.get(port_lbl)
                    if child_port is not None:
                        self._input_registry._aliases[alias] = child_port

            for alias, (node_lbl, port_lbl) in state.get("output_aliases", {}).items():
                child_node = subgraph.nodes.get(node_lbl)
                if child_node is not None:
                    child_port = child_node.outputs.ports.get(port_lbl)
                    if child_port is not None:
                        self._output_registry._aliases[alias] = child_port
        # ── Restore factory metadata ───────────────────────────────────
        self._factory_name = state.get("factory_name")
        self._factory_module = state.get("factory_module")
        self._factory_version = state.get("factory_version")
        self._factory_source = state.get("factory_source")
        self._factory_inputs = state.get("factory_inputs", {})

    def __reduce__(self):
        return (_reconstruct_workflow_group, (), self.__getstate__())


# =========================================================================== #
#  _SentinelPort                                                                #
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


# =========================================================================== #
#  WorkflowGroupFactory                                                         #
# =========================================================================== #


class WorkflowGroupFactory:
    """
    Callable factory produced by @group_node.
    Each call returns a fresh, independent WorkflowGroup (which IS a GroupNode).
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

    def __call__(self, **input_values: Any) -> WorkflowGroup:
        """
        Instantiate a new WorkflowGroup.

        Sentinel lifecycle
        ------------------
        1. _SentinelPort placeholders injected for missing inputs.
        2. fn(**effective) builds the internal workflow.
        3. _clear_sentinels() replaces sentinels; records alias→port map.
        4. _record_scalar_inputs() records ports that received scalar values.
        5. WorkflowGroup assembled; aliases bound via _bind_input/output_alias.
        """
        unknown = set(input_values) - set(self.input_aliases)
        if unknown:
            raise ValueError(
                f"Unknown input alias(es) {unknown} for group "
                f"'{self.group_name}'. Declared: {self.input_aliases}"
            )

        # ── Step 1: sentinels for missing inputs ───────────────────────────
        effective: dict[str, Any] = {
            alias: _SentinelPort(alias)
            for alias in self.input_aliases
            if alias not in input_values
        }
        effective.update(input_values)

        # ── Step 2: run the decorated function ─────────────────────────────
        return_value = self._fn(**effective)
        if not isinstance(return_value, (list, tuple)):
            return_value = [return_value]

        if len(return_value) != len(self.output_aliases):
            raise ValueError(
                f"@group_node declared {len(self.output_aliases)} output "
                f"alias(es) {self.output_aliases} but function returned "
                f"{len(return_value)} value(s)."
            )

        # ── Step 3: recover internal workflow ──────────────────────────────
        local_wf = self._extract_workflow(return_value)
        if local_wf is None:
            raise RuntimeError(
                f"Could not resolve internal Workflow from return value "
                f"of '{self.group_name}'."
            )

        # ── Step 4: clear sentinels; record alias→port mapping ─────────────
        self._clear_sentinels(local_wf)

        # ── Step 4b: record ports that received scalar values directly ──────
        self._record_scalar_input_ports(local_wf, input_values)

        # ── Step 5: build WorkflowGroup ────────────────────────────────────
        node_map = dict(local_wf._graph.nodes)
        wg = WorkflowGroup(
            name=self.group_name,
            graph=local_wf._graph,
            node_map=node_map,
        )

        # ── Step 6: bind output aliases ────────────────────────────────────
        for alias, retval in zip(self.output_aliases, return_value):
            port = self._resolve_port(retval)
            wg._bind_output_alias(alias, port)

        # ── Step 7: bind input aliases ─────────────────────────────────────
        for alias in self.input_aliases:
            raw = effective[alias]
            port = self._resolve_input_alias(wg, alias, raw)
            if port is not None:
                wg._bind_input_alias(alias, port)

        logging.info(
            "WorkflowGroupFactory '%s' instantiated: inputs=%s outputs=%s",
            self.group_name,
            list(wg.inputs.ports),
            list(wg.outputs.ports),
        )

        # ── Stamp factory metadata for DB hash computation ────────────
        import hashlib as _hashlib
        import inspect as _inspect

        wg._factory_name = self.group_name
        wg._factory_module = self._fn.__module__
        try:
            _src = _inspect.getsource(self._fn)
            wg._factory_source = _src
            wg._factory_version = _hashlib.sha256(_src.encode()).hexdigest()[:16]
        except (OSError, TypeError):
            wg._factory_source = None
            wg._factory_version = "source_unavailable"

        # Exact scalar inputs passed by caller (used in DB inputs field)
        wg._factory_inputs = {
            alias: (
                input_values[alias]
                if alias in input_values
                else (
                    wg.inputs.ports[alias]._value if alias in wg.inputs.ports else None
                )
            )
            for alias in self.input_aliases
            if alias != "store"
        }

        return wg

    # ================================================================== #
    #  Input alias resolution                                              #
    # ================================================================== #

    def _resolve_input_alias(
        self,
        wg: WorkflowGroup,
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
                # Build a list of internal nodes and what value their port
                # named 'alias' actually holds — helps the user see the mismatch.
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
                        f"of the parameter (e.g. MyNode({alias}={value!r}) "
                        f"hardcoded rather than MyNode({alias}={alias}))."
                    )
                else:
                    reason = (
                        f"No internal node has an input port named '{alias}'. "
                        f"The factory body does not pass '{alias}' to any "
                        f"internal node constructor."
                    )

                logging.warning(
                    "group_node '%s': input alias '%s' = %r was passed by "
                    "the caller but could not be bound to any internal port.\n"
                    "  Reason  : %s\n"
                    "  Effect  : the passed value %r will be ignored and the "
                    "factory default (if any) will be used instead.\n"
                    "  Fix     : ensure the factory body forwards the parameter, "
                    "e.g.:\n"
                    "              inner_wf.MyNode = MyNode(%s=%s, ...)\n"
                    "            instead of:\n"
                    "              inner_wf.MyNode = MyNode(%s=%r, ...)",
                    self.group_name,
                    alias,
                    value,
                    reason,
                    value,
                    alias,
                    alias,
                    alias,
                    value,
                )

    def _find_port_by_value(
        self,
        wg_or_wrapper,
        value: Any,
    ) -> Optional[Port]:
        graph = getattr(wg_or_wrapper, "_graph", None)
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
                    # Priority 1: factory function default — this is the value
                    # the user declared on @group_node, e.g. model='GRACE-FS-OAM'.
                    # It must take precedence over the child node's own default
                    # (e.g. GRACE.inputs["model"].default = 'GRACE-1L-MP-r6')
                    # because the factory declaration is the user-facing API.
                    fn_default = fn_defaults[alias]
                    port._value = fn_default
                    port.default = fn_default
                    port._has_explicit_default = True
                    port.ready = True

                elif port._has_explicit_default and port.default is not None:
                    # Priority 2: child node's own default — no factory default
                    # was declared, so the child port's default is the best value.
                    port._value = port.default
                    port.ready = True

                else:
                    # No default anywhere — port is genuinely required.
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
            f"Return value must be a Node or Port, " f"got {type(retval).__name__}"
        )

    def _find_wired_port(
        self,
        wg: WorkflowGroup,
        source: Union[Port, Node],
    ) -> Optional[Port]:
        source_label = source.node.label if isinstance(source, Port) else source.label
        for edge in wg._graph.edges:
            if getattr(edge, "source", None) == source_label:
                target_node = wg._graph.nodes.get(getattr(edge, "target", None))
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


class _GraphWrapper:
    """Minimal wrapper to give _find_port_by_value a ._graph attribute."""

    def __init__(self, graph):
        self._graph = graph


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
