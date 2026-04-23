"""
groups.py
─────────
Workflow-level group abstractions.

All structural graph logic (edge inspection, subgraph extraction,
grouping, ungrouping) lives in graph.py.  This module provides:

    NodeGroup               Thin metadata proxy over a Graph group
    WorkflowGroup           Self-contained workflow fragment
    WorkflowGroupFactory    Callable factory produced by @group_node
    group_node              Decorator: function → WorkflowGroupFactory
"""

from __future__ import annotations

import copy as _copy
import inspect
import logging
from functools import wraps
from typing import Any, Optional, Union

from .node import Node, Port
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
        # If the alias already exists and we're not assigning a Port,
        # treat it as a value assignment to the underlying port.
        # This makes GroupPortRegistry behave like PortCollection for inputs.
        if self._kind == "inputs" and alias in self._aliases:
            if not isinstance(port, Port):
                # Value assignment: set value on the resolved port
                self._aliases[alias].value = port
                return

        # ── Port assignment (alias creation/reassignment) ────────────────
        self._validate(alias, port)

        # If the owning group is a NodeGroup wrapping a GroupNode,
        # resolve the child port to the GroupNode boundary port so that
        # downstream wiring produces correct top-level edges.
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
        """
        Return the alias names in this registry.
        
        Makes GroupPortRegistry compatible with PortCollection behavior
        for methods like IterToDataFrame that call node.outputs.keys().
        """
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

    The underlying ``GroupNode`` is produced by
    :meth:`~graph.Graph.group_nodes` and lives in ``wf._graph``.
    ``NodeGroup`` wraps it and adds:

    * Named port aliases via :class:`GroupPortRegistry`
      (``wf.prep.inputs.raw = ...``)
    * Pythonic inspection API
      (``internal_edges``, ``outgoing_edges``, ``__iter__``, etc.)
    * ``copy()`` → :class:`WorkflowGroup` for reuse in other workflows

    All structural queries delegate to the wrapped ``GroupNode`` and its
    subgraph — no duplicate logic.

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
        self._group_node = group_node  # the GroupNode in the graph
        self._graph = graph  # top-level workflow graph
        self.inputs = GroupPortRegistry("inputs", self)
        self.outputs = GroupPortRegistry("outputs", self)

    # ── Membership ────────────────────────────────────────────────────── #

    @property
    def node_labels(self) -> list[str]:
        """Labels of nodes inside this group (subgraph-internal labels)."""
        return list(self._group_node.subgraph.nodes.keys())

    # ── Edge inspection — delegated to top-level graph ────────────────── #

    def _edge_endpoints(self, edge) -> tuple[str, str]:
        src = getattr(edge, "source", getattr(edge, "src", None))
        tgt = getattr(edge, "target", getattr(edge, "tgt", None))
        return src, tgt

    @property
    def internal_edges(self) -> list:
        """
        Edges where both endpoints are inside this group.

        Reads from the GroupNode's subgraph edge list — the authoritative
        source after Graph.group_nodes() moved them there.
        """
        return list(self._group_node.subgraph.edges)

    @property
    def incoming_edges(self) -> list:
        """
        Top-level edges that enter the GroupNode from outside.
        These are edges in the parent graph whose target is this group.
        """
        return [
            e for e in self._graph.edges if getattr(e, "target", None) == self.label
        ]

    @property
    def outgoing_edges(self) -> list:
        """
        Top-level edges that leave the GroupNode to outside nodes.
        These are edges in the parent graph whose source is this group.
        """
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
        """
        Full declared interface: named aliases + auto-exposed boundary ports.

        Returns
        -------
        dict with keys 'inputs' and 'outputs', each mapping
        port_name → (internal_node_label, internal_port_label).
        """
        # Named aliases declared by the user
        named_inputs = {a: (p.node.label, p.label) for a, p in self.inputs}
        named_outputs = {a: (p.node.label, p.label) for a, p in self.outputs}

        # Auto-exposed boundary ports from Graph.group_nodes()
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

    # ── Port access — forward to GroupNode ports ──────────────────────── #

    def get_input_port(self, name: str):
        """Return the GroupNode input port named *name*."""
        return self._group_node.inputs.ports.get(name)

    def get_output_port(self, name: str):
        """Return the GroupNode output port named *name*."""
        return self._group_node.outputs.ports.get(name)

    # Add this method to resolve an alias port to the GroupNode boundary port
    def _resolve_to_boundary_port(
        self,
        kind: str,  # "inputs" or "outputs"
        port: Port,
    ) -> Port:
        """
        Given a child node port, return the corresponding GroupNode
        boundary port.

        When the user writes::

            wf.grp.outputs.my_alias = wf.child.outputs.port_name

        the alias should ultimately point at the GroupNode's boundary
        output port (so that downstream wiring via
        ``wf.grp.outputs.my_alias`` produces a correct top-level edge),
        not at the child's port directly.

        If the GroupNode boundary port cannot be found (e.g. the group
        was just created and the alias is being set for the first time
        before group_nodes() ran), the original child port is returned
        unchanged.
        """
        if self._group_node is None:
            return port

        child_node_label = port.node.label
        child_port_label = port.label

        if kind == "outputs":
            # Search _output_boundaries
            for gport, bp in getattr(
                self._group_node, "_output_boundaries", {}
            ).items():
                if (
                    bp.internal_node_label == child_node_label
                    and bp.internal_port_name == child_port_label
                ):
                    return self._group_node.outputs.ports[gport]
            # Search _exposed_output_map
            for gport, (nl, pl) in getattr(
                self._group_node, "_exposed_output_map", {}
            ).items():
                if nl == child_node_label and pl == child_port_label:
                    return self._group_node.outputs.ports[gport]

        else:  # inputs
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

        # Not found — return the child port unchanged
        return port

    # ── Subgraph extraction ───────────────────────────────────────────── #

    def as_subgraph(self):
        """
        Return the GroupNode's internal subgraph directly.
        No copy — live reference.
        """
        return self._group_node.subgraph

    # ── copy → WorkflowGroup ─────────────────────────────────────────── #

    def copy(self, name: Optional[str] = None) -> "WorkflowGroup":
        """
        Deep-copy this group into a standalone WorkflowGroup.

        Copies the GroupNode's subgraph nodes and internal edges.
        Re-binds named port aliases to the copied ports.
        """
        import copy as _copy
        from .graph import Graph

        wg_name = name or self.label
        new_graph = Graph(label=wg_name)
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

        wg = WorkflowGroup(
            name=wg_name,
            graph=new_graph,
            node_map=node_map,
        )

        # Re-bind named aliases to copied ports
        for alias, original_port in self.inputs:
            node_lbl = original_port.node.label
            port_lbl = original_port.label
            if node_lbl in node_map and port_lbl in node_map[node_lbl].inputs.ports:
                wg.inputs._aliases[alias] = node_map[node_lbl].inputs.ports[port_lbl]
            else:
                logging.warning(
                    "copy: could not rebind input alias '%s' → %s/%s",
                    alias,
                    node_lbl,
                    port_lbl,
                )

        for alias, original_port in self.outputs:
            node_lbl = original_port.node.label
            port_lbl = original_port.label
            if node_lbl in node_map and port_lbl in node_map[node_lbl].outputs.ports:
                wg.outputs._aliases[alias] = node_map[node_lbl].outputs.ports[port_lbl]
            else:
                logging.warning(
                    "copy: could not rebind output alias '%s' → %s/%s",
                    alias,
                    node_lbl,
                    port_lbl,
                )

        # Also copy auto-exposed boundary port aliases from GroupNode
        # so the WorkflowGroup has a complete interface
        for gport, bp in getattr(self._group_node, "_input_boundaries", {}).items():
            if bp.internal_node_label in node_map:
                port = node_map[bp.internal_node_label].inputs.ports.get(
                    bp.internal_port_name
                )
                if port and gport not in wg.inputs._aliases:
                    wg.inputs._aliases[gport] = port

        for gport, (nl, pl) in getattr(
            self._group_node, "_exposed_input_map", {}
        ).items():
            if nl in node_map:
                port = node_map[nl].inputs.ports.get(pl)
                if port and gport not in wg.inputs._aliases:
                    wg.inputs._aliases[gport] = port

        for gport, bp in getattr(self._group_node, "_output_boundaries", {}).items():
            if bp.internal_node_label in node_map:
                port = node_map[bp.internal_node_label].outputs.ports.get(
                    bp.internal_port_name
                )
                if port and gport not in wg.outputs._aliases:
                    wg.outputs._aliases[gport] = port

        for gport, (nl, pl) in getattr(
            self._group_node, "_exposed_output_map", {}
        ).items():
            if nl in node_map:
                port = node_map[nl].outputs.ports.get(pl)
                if port and gport not in wg.outputs._aliases:
                    wg.outputs._aliases[gport] = port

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
        """``wf.load in wf.grp``  or  ``'load' in wf.grp``."""
        label = item if isinstance(item, str) else item.label
        return label in self._group_node.subgraph.nodes

    def __iter__(self):
        """Iterate over the child Node objects."""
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
#  WorkflowGroup                                                                #
# =========================================================================== #


class WorkflowGroup:
    """
    A self-contained workflow fragment produced by NodeGroup.copy()
    or WorkflowGroupFactory.

    Does NOT inherit from Workflow — it is a plain container that
    Workflow.__setattr__ detects and embeds via _embed_workflow_group.

    Attributes
    ----------
    name : str
        Human-readable name (used as namespace prefix on embedding).
    label : str
        Alias for name; required by GroupPortRegistry.
    _graph : Graph
        Internal graph containing the copied nodes and edges.
    node_labels : list[str]
        Node labels in this group (required by GroupPortRegistry.validate).
    inputs : GroupPortRegistry
        Boundary input port aliases.
    outputs : GroupPortRegistry
        Boundary output port aliases.
    _embedding_node : WeakReference[Node] | None
        Weak reference to the GroupNode when embedded in a Workflow.
    """

    def __init__(self, name: str, graph, node_map: dict[str, Node]):
        object.__setattr__(self, "name", name)
        object.__setattr__(self, "label", name)
        object.__setattr__(self, "_graph", graph)
        object.__setattr__(self, "node_labels", list(node_map.keys()))
        object.__setattr__(self, "inputs", GroupPortRegistry("inputs", self))
        object.__setattr__(self, "outputs", GroupPortRegistry("outputs", self))
        object.__setattr__(self, "_node_map", node_map)
        from weakref import ref
        object.__setattr__(self, "_embedding_node_ref", None)

    @property
    def interface(self) -> dict:
        """Declared boundary interface."""
        return {
            "inputs": {a: (p.node.label, p.label) for a, p in self.inputs},
            "outputs": {a: (p.node.label, p.label) for a, p in self.outputs},
        }

    @property
    def embedding_node(self) -> Optional[Node]:
        """
        Return the GroupNode when this WorkflowGroup is embedded in a Workflow.
        
        Returns None if the WorkflowGroup is not embedded.
        """
        ref = object.__getattribute__(self, "_embedding_node_ref")
        if ref is not None:
            return ref()
        return None

    def run(self, db=None):
        """
        Execute the WorkflowGroup by running its embedding GroupNode.
        
        This method makes WorkflowGroup compatible with Node objects for use
        with IterToDataFrame and other utilities that call node.run().
        
        Parameters
        ----------
        db : optional
            Database connection for storing/restoring node outputs.
        
        Note
        ----
        If the WorkflowGroup is not embedded in a Workflow, this will
        raise a RuntimeError. You must first embed it: wf.my_group = group_factory(...)
        """
        node = self.embedding_node
        if node is None:
            raise RuntimeError(
                f"WorkflowGroup '{self.name}' is not embedded in a Workflow. "
                f"Assign it to a workflow attribute first: "
                f"wf.{self.name} = {self.name}_factory(...)"
            )
        return node.run(db=db)

    def __repr__(self) -> str:
        return (
            f"WorkflowGroup('{self.name}', "
            f"nodes={self.node_labels}, "
            f"inputs={list(self.inputs._aliases)}, "
            f"outputs={list(self.outputs._aliases)})"
        )


# =========================================================================== #
#  _SentinelPort                                                                #
# =========================================================================== #


class _SentinelPort:
    """
    Placeholder for undeclared inputs inside a @group_node function body.

    Used ONLY for alias discovery.  After WorkflowGroupFactory.__call__
    finishes alias discovery, _clear_sentinels() replaces every sentinel
    with the best available default so execution never sees one.
    """

    is_sentinel: bool = True

    def __init__(self, alias: str):
        self.alias = alias
        self.label = alias
        self.node: Optional[Node] = None

    def __repr__(self) -> str:
        return f"_SentinelPort('{self.alias}')"


def _is_sentinel(value: Any) -> bool:
    """Return True when *value* is a _SentinelPort placeholder."""
    return getattr(value, "is_sentinel", False) is True


# =========================================================================== #
#  WorkflowGroupFactory                                                         #
# =========================================================================== #


class WorkflowGroupFactory:
    """
    Callable factory produced by @group_node.

    Each call returns a fresh, independent WorkflowGroup.
    Input aliases may optionally be pre-wired at call time.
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
        # Always initialised so __call__ can rely on it existing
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
        4. _record_scalar_inputs() records ports that received scalar values
        directly (no sentinel was used).
        5. WorkflowGroup assembled; aliases bound; group returned.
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
        # When a caller passes a scalar (str, int, float…) instead of a
        # sentinel, _clear_sentinels never sees those ports.
        # Scan internal ports to find them by value identity/equality.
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
            wg.outputs._aliases[alias] = self._resolve_port(retval)

        # ── Step 7: bind input aliases ─────────────────────────────────────
        for alias in self.input_aliases:
            raw = effective[alias]
            port = self._resolve_input_alias(wg, alias, raw)
            if port is not None:
                wg.inputs._aliases[alias] = port

        logging.info(
            "WorkflowGroupFactory '%s' instantiated: inputs=%s outputs=%s",
            self.group_name,
            list(wg.inputs._aliases),
            list(wg.outputs._aliases),
        )
        return wg


    def _resolve_input_alias(
        self,
        wg: WorkflowGroup,
        alias: str,
        raw: Any,
    ) -> Optional[Port]:
        """
        Resolve an input alias to the internal port that receives its value.

        Three cases
        -----------
        1. raw is _SentinelPort  → port was recorded by _clear_sentinels
        2. raw is Port or Node   → port found via edge traversal
        3. raw is a scalar       → port found via _sentinel_port_map
                                (recorded by _record_scalar_input_ports)
                                or by value scan
        """
        if _is_sentinel(raw):
            # Case 1: sentinel placeholder — recorded during _clear_sentinels
            return self._sentinel_port_map.get(alias)

        if isinstance(raw, Port) or isinstance(raw, Node):
            # Case 2: Port/Node reference — find via edge traversal
            return self._find_wired_port(wg, raw)

        # Case 3: scalar value — find port that received this value
        # First check _sentinel_port_map (populated by _record_scalar_input_ports)
        port = self._sentinel_port_map.get(alias)
        if port is not None:
            return port

        # Fallback: scan all internal ports for a matching value
        return self._find_port_by_value(wg, raw)

    def _record_scalar_input_ports(
        self,
        local_wf,
        input_values: dict[str, Any],
    ) -> None:
        """
        For input aliases that were passed as scalar values (not sentinels),
        find the internal port that received the value and record it in
        ``self._sentinel_port_map`` so alias binding can locate it.

        Strategy: for each scalar alias value, scan all internal input ports
        and match by value equality.  To avoid false matches when multiple
        ports share the same default value, we prefer ports whose name
        matches the alias name.
        """
        for alias, value in input_values.items():
            # Skip Port/Node references — handled by _find_wired_port
            if isinstance(value, Port) or isinstance(value, Node):
                continue
            # Skip if already recorded (e.g. was a sentinel that got a default)
            if alias in self._sentinel_port_map:
                continue

            # Search internal ports for the one that holds this value
            matched: Optional[Port] = None

            # Priority 1: port whose label matches the alias exactly
            for node in local_wf._graph.nodes.values():
                port = node.inputs.ports.get(alias)
                if port is not None and port._value == value:
                    matched = port
                    break

            # Priority 2: any port whose value matches
            if matched is None:
                matched = self._find_port_by_value(
                    # Use a minimal WorkflowGroup-like object for the scan
                    _GraphWrapper(local_wf._graph),
                    value,
                )

            if matched is not None:
                self._sentinel_port_map[alias] = matched
            else:
                logging.warning(
                    "Could not find internal port for scalar input alias "
                    "'%s' = %r in group '%s'",
                    alias,
                    value,
                    self.group_name,
                )

    def _find_port_by_value(
        self,
        wg_or_wrapper,
        value: Any,
    ) -> Optional[Port]:
        """
        Scan all internal input ports and return the first one whose
        ``_value`` equals *value*.
        """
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
        """
        Replace every _SentinelPort in the internal workflow's input ports
        with the best available default value.

        Priority
        --------
        a. Port's own declared default  (``port._has_explicit_default``)
        b. Default from @group_node function signature parameter
        c. NotData / ready=False        (genuinely required — no default)
        """
        self._sentinel_port_map = {}  # reset on each call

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

                # Record before clearing
                self._sentinel_port_map[alias] = port

                if port._has_explicit_default and port.default is not None:
                    # a. Port's own default
                    port._value = port.default
                    port.ready = True

                elif alias in fn_defaults:
                    # b. Function-signature default
                    fn_default = fn_defaults[alias]
                    port._value = fn_default
                    port.default = fn_default
                    port._has_explicit_default = True
                    port.ready = True

                else:
                    # c. Genuinely required — no default anywhere
                    port._value = NotData
                    port.ready = False

    # ================================================================== #
    #  Private helpers                                                     #
    # ================================================================== #

    def _extract_workflow(self, return_values: list) -> Any:
        """Recover the internal Workflow instance from return values."""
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
        """Resolve a function return value to a single output Port."""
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
        """Find the internal port wired from an external source."""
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

    Required vs optional boundary inputs
    -------------------------------------
    Parameters **without** a default are *required boundary inputs* and
    must be supplied (via alias or namespaced node) before ``wf.run()``.
    Parameters **with** a default are optional — omitting them uses the
    declared default.

    Parameters
    ----------
    *output_aliases : str
        Names for the output boundary ports.
    name : str, optional
        Override the factory's group name (defaults to function name).

    Examples
    --------
    ::

        @group_node("mean_value")
        def preprocessing(file_path="data.csv"):   # default → optional
            wf = Workflow("preprocessing")
            wf.load = LoadNode(path=file_path)
            wf.sqrt = SqrtNode(data=wf.load.outputs.data)
            wf.mean = MeanNode(data=wf.sqrt.outputs.result)
            return wf.mean

        wf2.prep  = preprocessing()                # uses default
        wf2.model = ModelNode(data=wf2.prep.outputs.mean_value)
        wf2.run()

        @group_node("mean_value")
        def preprocessing(file_path):              # no default → required
            ...

        wf3.prep = preprocessing()
        wf3.prep.inputs.file_path.value = "data.csv"   # must set before run
        wf3.run()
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
