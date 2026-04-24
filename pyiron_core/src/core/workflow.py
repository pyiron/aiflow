"""
workflow.py
───────────
Proxy-free workflow implementation using direct node references and
edge management.

Public API
----------
    Workflow        DAG-based workflow container with automatic edge
                    inference, group support, and multiple execution
                    backends.

Node assignment
---------------
    wf.my_node  = SomeNode(...)         registers node, infers edges
    wf.my_group = [node_a, node_b]      registers a NodeGroup (metadata)
    wf.my_group = wf.other.grp.copy()  embeds a WorkflowGroup

Group interface
---------------
    wf.grp.inputs.alias  = wf.child.inputs.port
    wf.grp.outputs.alias = wf.child.outputs.port
    del wf.grp                          removes annotation, preserves nodes

Execution
---------
    wf.run()                            basic topological execution
    wf.run(verbose=True)                with progress output
    wf.run(executor=..., verbose=True)  parallel via GraphExecutor
    wf.run(global_store=True)           hash-based output caching
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional, Union

from .graph import Graph, Edge
from .node import Node, Port
from .groups import (
    NodeGroup,
    WorkflowGroup,
    _is_sentinel,
)
from .ports import NotData


class Workflow:
    """
    DAG-based workflow with automatic edge inference and group support.

    Nodes are registered by simple attribute assignment::

        wf = Workflow("my_workflow")
        wf.add = AddNode(a=3.0, b=4.0)
        wf.mul = MulNode(x=wf.add.outputs.result, y=2.0)
        result = wf.run()

    Groups are registered the same way using a list::

        wf.prep = [wf.load, wf.clean, wf.encode]
        wf.prep.inputs.raw   = wf.load.inputs.path
        wf.prep.outputs.data = wf.encode.outputs.result

    Parameters
    ----------
    name : str
        Human-readable workflow identifier.
    """

    _PROTECTED: frozenset[str] = frozenset(
        [
            "name",
            "run",
            "pull",
            "copy",
            "groups",
            "get_node_groups",
            "add_node",
            "remove_node",
        ]
    )

    def __init__(self, name: str):
        # ── Bootstrap: all attributes __setattr__ reads must exist
        #    before any normal assignment runs, including self.name = name
        super().__setattr__("_graph", Graph(label=name))
        super().__setattr__("_groups", {})
        super().__setattr__("_protected_names", set(self._PROTECTED))

        self.name = name

    # ================================================================== #
    #  Attribute assignment dispatch                                       #
    # ================================================================== #

    def __setattr__(self, label: str, value: object) -> None:
        """
        Dispatch rules (checked in order)
        ----------------------------------
        1. Private names (start with ``_``)  → super().__setattr__
        2. Protected names                   → super().__setattr__
        3. WorkflowGroup instance            → _embed_workflow_group()
        4. list whose items are all Node     → _add_group()
        5. Node instance                     → _add_node()
        6. Everything else                   → super().__setattr__
        """
        if label.startswith("_") or label in self._protected_names:
            super().__setattr__(label, value)
            return

        if isinstance(value, WorkflowGroup):
            self._embed_workflow_group(label, value)
            return

        if isinstance(value, list):
            # Validate then delegate; store the returned NodeGroup
            node_group = self._validate_and_add_group(label, value)
            super().__setattr__(label, node_group)
            return

        if isinstance(value, Node):
            if label in self._graph.nodes:
                raise ValueError(
                    f"Node '{label}' already exists in workflow '{self.name}'."
                )
            self._add_node(label, value)
            return

        super().__setattr__(label, value)

    def __delattr__(self, label: str) -> None:
        """``del wf.grp`` removes group annotation; nodes/edges untouched."""
        if label in self._groups:
            self._remove_group(label)
        else:
            super().__delattr__(label)

    # ================================================================== #
    #  Node management                                                     #
    # ================================================================== #

    def _add_node(self, label: str, node: Node) -> None:
        """
        Register *node* in the workflow graph and create edges from its
        input port values.
        """
        label = self._unique_label(label)

        node.label = label
        node._workflow = self
        self._graph.add_node(node)
        super().__setattr__(label, node)

        for port_label, port in node.inputs.ports.items():
            value = port.value

            if port.type == "Node" and isinstance(value, str):
                if value in self._graph.nodes:
                    value = self._graph.get_node(value)
                    port.value = value
                else:
                    raise ValueError(
                        f"Node '{value}' referenced by "
                        f"'{node.label}.{port_label}' not found in "
                        f"workflow '{self.name}'."
                    )

            if isinstance(value, Port):
                self._add_port_edge(value, label, port_label)
            elif isinstance(value, Node):
                self._add_node_edge(value, node, port_label)
            elif isinstance(value, WorkflowGroup):
                # WorkflowGroup is embedded as a GroupNode in the graph
                # Only create an edge if the port type is Node (for node references)
                # Don't create an edge if this is a "Node" type parameter that will
                # be manually executed (like IterToDataFrame.node parameter)
                if port.type == Node or (isinstance(port.type, type) and issubclass(port.type, Node)):
                    # Store the WorkflowGroup reference, don't create an edge
                    # The node will be manually executed by the consumer
                    pass
                else:
                    # For data flow, create an edge from the embedded GroupNode
                    embedding_node = value.embedding_node
                    if embedding_node is not None:
                        self._add_node_edge(embedding_node, node, port_label)

    def _unique_label(self, label: str) -> str:
        """Return a collision-free label, appending a counter if needed."""
        if label not in self._graph.nodes:
            return label
        parts = label.rsplit("_", 1)
        if len(parts) == 2 and parts[1].isdigit():
            base, counter = parts[0], int(parts[1])
        else:
            base, counter = label, 1
        candidate = f"{base}_{counter}"
        while candidate in self._graph.nodes:
            counter += 1
            candidate = f"{base}_{counter}"
        return candidate

    def _add_port_edge(
        self,
        source_port: Port,
        target_label: str,
        target_handle: str,
    ) -> None:
        edge = Edge(
            source=source_port.node.label,
            sourceHandle=source_port.label,
            target=target_label,
            targetHandle=target_handle,
        )
        self._graph.add_edge(edge)
        logging.info(
            "%s/%s → %s/%s",
            source_port.node.label,
            source_port.label,
            target_label,
            target_handle,
        )

    def _add_node_edge(
        self,
        source_node: Node,
        target_node: Node,
        target_handle: str,
    ) -> None:
        if self._is_node_typed_port(target_node, target_handle):
            source_handle = "self"
        elif len(source_node.outputs) == 1:
            source_handle = list(source_node.outputs.values())[0].label
        else:
            available = ", ".join(source_node.outputs.ports)
            raise ValueError(
                f"Node '{source_node.label}' has "
                f"{len(source_node.outputs)} output ports ({available}). "
                f"Specify the port explicitly: "
                f"{source_node.label}.outputs.<port_name>"
            )
        self._graph.add_edge(
            Edge(
                source=source_node.label,
                sourceHandle=source_handle,
                target=target_node.label,
                targetHandle=target_handle,
            )
        )
        logging.info(
            "%s/%s → %s/%s",
            source_node.label,
            source_handle,
            target_node.label,
            target_handle,
        )

    def _is_node_typed_port(self, node: Node, input_label: str) -> bool:
        port = node.inputs.ports.get(input_label)
        if port is None:
            raise ValueError(f"Input port '{input_label}' not found on '{node.label}'.")
        if isinstance(port.type, str):
            return port.type == "Node"
        if isinstance(port.type, type) and issubclass(port.type, Node):
            return True
        return False

    # ================================================================== #
    #  Group management                                                    #
    # ================================================================== #

    def _validate_and_add_group(self, label: str, items: list) -> "NodeGroup":
        """
        Validate *items*, call Graph.group_nodes(), wrap result in NodeGroup.

        Returns
        -------
        NodeGroup
            Workflow-level proxy over the created GroupNode.
        """
        if not items:
            raise ValueError(f"Cannot create group '{label}' from an empty list.")
        non_nodes = [
            (i, type(v).__name__)
            for i, v in enumerate(items)
            if not isinstance(v, Node)
        ]
        if non_nodes:
            detail = ", ".join(f"index {i}: {t}" for i, t in non_nodes)
            raise TypeError(
                f"All group members must be Node instances. "
                f"Non-node items — {detail}"
            )

        # Delegate all structural work to Graph.group_nodes()
        gn = self._graph.group_nodes(
            node_names=[item.label for item in items],
            group_name=label,
        )

        # Wrap in NodeGroup for the workflow-level API
        node_group = NodeGroup(label=label, group_node=gn, graph=self._graph)
        self._groups[label] = node_group

        logging.info(
            "Group '%s' created via Graph.group_nodes(): members=%s",
            label,
            [item.label for item in items],
        )
        return node_group

    def _add_group(self, label: str, nodes: list) -> None:
        """Create a NodeGroup annotation and register it."""
        group = NodeGroup(label=label, nodes=nodes, graph=self._graph)
        self._groups[label] = group
        super().__setattr__(label, group)
        logging.info(
            "Group '%s' created: members=%s",
            label,
            [n.label for n in nodes],
        )

    def _remove_group(self, label: str) -> None:
        """
        Remove group annotation.

        Calls Graph.ungroup_node() to restore children to the top level,
        then removes the NodeGroup from the registry.
        """
        if label not in self._groups:
            raise KeyError(f"No group '{label}' in workflow '{self.name}'.")

        # Ungroup in the graph — restores nodes/edges to top level
        restored = self._graph.ungroup_node(label)

        # Restore child nodes as workflow attributes
        for child_label in restored:
            node = self._graph.nodes.get(child_label)
            if node is not None:
                super().__setattr__(child_label, node)

        del self._groups[label]
        try:
            super().__delattr__(label)
        except AttributeError:
            pass

        logging.info(
            "Group '%s' removed from '%s': restored nodes=%s",
            label,
            self.name,
            restored,
        )

    def _embed_workflow_group(self, label: str, wg: WorkflowGroup) -> None:
        """
        Embed a WorkflowGroup into this workflow via Graph.group_nodes().

        Steps
        -----
        1. Register WorkflowGroup nodes with namespaced labels.
        2. Register internal edges.
        3. Call Graph.group_nodes() — handles parent refs, BoundaryPort
        metadata, subgraph placement, cross-group edge rewiring,
        and auto-exposed port creation.
        4. Ensure GroupNode has ALL WorkflowGroup output aliases as boundary
        ports, in alias-declaration order.
        5. Ensure GroupNode has ALL WorkflowGroup input aliases as boundary
        ports, in alias-declaration order.
        6. Bind WorkflowGroup aliases → GroupNode boundary ports.
        7. Propagate any pre-set alias values into GroupNode boundary ports.
        8. Rewire stale Port references in downstream nodes.
        """
        from .graph import BoundaryPort

        # ── 1. Register nodes with namespaced labels ───────────────────────
        original_to_graph_label: dict[str, str] = {}

        for original_label, node in wg._graph.nodes.items():
            node._workflow = self
            for port in node.inputs.ports.values():
                port.node = node
            for port in node.outputs.ports.values():
                port.node = node

            desired    = f"{label}__{original_label}"
            node.label = desired
            self._graph.add_node(node)
            # Record the actual label assigned (add_node may suffix on collision)
            original_to_graph_label[original_label] = node.label

        # ── 2. Register internal edges ─────────────────────────────────────
        for edge in wg._graph.edges:
            src_ns = original_to_graph_label.get(edge.source)
            tgt_ns = original_to_graph_label.get(edge.target)
            if src_ns is None or tgt_ns is None:
                logging.warning(
                    "Skipping internal edge %s→%s: not in node map",
                    edge.source, edge.target,
                )
                continue
            try:
                self._graph.add_edge(Edge(
                    source=src_ns,
                    sourceHandle=edge.sourceHandle,
                    target=tgt_ns,
                    targetHandle=edge.targetHandle,
                ))
            except ValueError as exc:
                logging.warning("Could not add internal edge: %s", exc)

        # ── 3. Delegate to Graph.group_nodes() ────────────────────────────
        node_labels_in_graph = list(original_to_graph_label.values())

        self._graph.group_nodes(
            node_names=node_labels_in_graph,
            group_name=label,
        )

        # Always retrieve the GroupNode from the graph after group_nodes().
        # Never use the return value — the stored object is authoritative.
        group_node = self._graph.nodes[label]

        # Register GroupNode and namespaced children as workflow attributes
        super().__setattr__(label, wg)
        
        # Set weak reference to GroupNode in WorkflowGroup so it can delegate run()
        from weakref import ref
        object.__setattr__(wg, "_embedding_node_ref", ref(group_node))
        
        for ns_label in node_labels_in_graph:
            if ns_label in group_node.subgraph.nodes:
                super().__setattr__(
                    ns_label, group_node.subgraph.nodes[ns_label]
                )

        # ── Shared helper: ensure + reorder boundary ports ─────────────────

        def _ensure_boundary_ports(
            aliases_iter: list,
            group_collection,        # group_node.inputs or group_node.outputs
            boundary_map_name: str,  # '_input_boundaries' or '_output_boundaries'
            exposed_map_name: str,   # '_exposed_input_map'  or '_exposed_output_map'
            is_input: bool,
        ) -> None:
            """
            For each (alias, port) pair in *aliases_iter*:

            1. Check whether the GroupNode already has a boundary port that
            maps to (port.node.label, port.label).
            2. If not, add the port to *group_collection* and register it in
            both boundary maps so that Graph._sync_exposed_* and
            Graph.ungroup_node() work correctly.
            3. After processing all aliases, reorder *group_collection.ports*
            so that alias-declared ports come first (in declaration order)
            followed by any auto-exposed extras added by group_nodes().

            Parameters
            ----------
            aliases_iter : list of (alias, Port)
                Ordered alias pairs from wg.inputs or wg.outputs.
            group_collection : PortCollection
                group_node.inputs or group_node.outputs.
            boundary_map_name : str
                Name of the BoundaryPort dict attribute on group_node.
            exposed_map_name : str
                Name of the exposed-map dict attribute on group_node.
            is_input : bool
                True for input boundary ports, False for output.
            """
            # Build a lookup of already-present ports:
            # (internal_node_label, internal_port_label) → gport_name
            existing: dict[tuple[str, str], str] = {}
            for gport, bp in getattr(
                group_node, boundary_map_name, {}
            ).items():
                existing[
                    (bp.internal_node_label, bp.internal_port_name)
                ] = gport
            for gport, (nl, pl) in getattr(
                group_node, exposed_map_name, {}
            ).items():
                existing[(nl, pl)] = gport

            # Process aliases in declaration order, recording the gport name
            # for each so we can reorder at the end.
            desired_order: list[str] = []

            for alias, port in aliases_iter:
                key = (port.node.label, port.label)

                if key in existing:
                    # Port already present from group_nodes() — just record it
                    desired_order.append(existing[key])
                    continue

                # Port missing — choose a collision-free name
                gport_name = alias
                if gport_name in group_collection.ports:
                    gport_name = f"{port.node.label}__{port.label}"
                counter = 2
                base = gport_name
                while gport_name in group_collection.ports:
                    gport_name = f"{base}_{counter}"
                    counter += 1

                # Locate the child node and port in the subgraph
                child_node = group_node.subgraph.nodes.get(port.node.label)
                if child_node is None:
                    logging.warning(
                        "Cannot add %s port for alias '%s': "
                        "child node '%s' not in subgraph of '%s'",
                        "input" if is_input else "output",
                        alias, port.node.label, label,
                    )
                    continue

                child_ports = (
                    child_node.inputs if is_input else child_node.outputs
                )
                child_port = child_ports.ports.get(port.label)
                if child_port is None:
                    logging.warning(
                        "Cannot add %s port for alias '%s': "
                        "port '%s' not on child node '%s'",
                        "input" if is_input else "output",
                        alias, port.label, port.node.label,
                    )
                    continue

                # Add port to the GroupNode with matching metadata
                group_collection.add(
                    gport_name,
                    port_type=child_port.type,
                    default=child_port.default,
                    value=child_port._value,
                    has_explicit_default=child_port._has_explicit_default,
                )
                group_collection.ports[gport_name].ready = child_port.ready

                # Register in exposed map
                if not hasattr(group_node, exposed_map_name):
                    setattr(group_node, exposed_map_name, {})
                getattr(group_node, exposed_map_name)[gport_name] = (
                    port.node.label, port.label
                )

                # Register in boundary map
                if not hasattr(group_node, boundary_map_name):
                    setattr(group_node, boundary_map_name, {})
                getattr(group_node, boundary_map_name)[gport_name] = BoundaryPort(
                    group_port_name=gport_name,
                    internal_node_label=port.node.label,
                    internal_port_name=port.label,
                    is_input=is_input,
                )

                existing[key] = gport_name
                desired_order.append(gport_name)

                logging.info(
                    "Added missing %s boundary port '%s' → %s/%s on '%s'",
                    "input" if is_input else "output",
                    gport_name, port.node.label, port.label, label,
                )

            # Reorder: alias-declared ports first (in declaration order),
            # then any auto-exposed extras that have no alias.
            extras = [
                name for name in group_collection.ports
                if name not in desired_order
            ]
            final_order = desired_order + extras
            group_collection.ports = {
                name: group_collection.ports[name]
                for name in final_order
                if name in group_collection.ports
            }

        # ── 4. Ensure + reorder output boundary ports ──────────────────────
        _ensure_boundary_ports(
            aliases_iter=list(wg.outputs),
            group_collection=group_node.outputs,
            boundary_map_name="_output_boundaries",
            exposed_map_name="_exposed_output_map",
            is_input=False,
        )

        # ── 5. Ensure + reorder input boundary ports ───────────────────────
        _ensure_boundary_ports(
            aliases_iter=list(wg.inputs),
            group_collection=group_node.inputs,
            boundary_map_name="_input_boundaries",
            exposed_map_name="_exposed_input_map",
            is_input=True,
        )

        # ── 6. Bind WorkflowGroup aliases → GroupNode boundary ports ───────
        for alias, port in list(wg.outputs):
            gport_name = self._find_group_output_port(
                group_node, port.node.label, port.label
            )
            if gport_name is not None:
                wg.outputs._aliases[alias] = group_node.outputs.ports[gport_name]
            else:
                logging.warning(
                    "No boundary port for output alias '%s' → %s/%s on '%s'",
                    alias, port.node.label, port.label, label,
                )

        for alias, port in list(wg.inputs):
            gport_name = self._find_group_input_port(
                group_node, port.node.label, port.label
            )
            if gport_name is not None:
                wg.inputs._aliases[alias] = group_node.inputs.ports[gport_name]
            else:
                logging.warning(
                    "No boundary port for input alias '%s' → %s/%s on '%s'",
                    alias, port.node.label, port.label, label,
                )

        # ── 7. Propagate pre-set alias values → GroupNode boundary ports ───
        for alias, port in list(wg.inputs):
            if (
                port._value is not NotData
                and port._value is not None
                and not _is_sentinel(port._value)
                and port.ready
            ):
                gport_name = self._find_group_input_port(
                    group_node, port.node.label, port.label
                )
                if gport_name:
                    gport = group_node.inputs.ports.get(gport_name)
                    if gport is not None:
                        gport._value = port._value
                        gport.ready  = True

        # ── 8. Rewire stale Port references in downstream nodes ────────────
        self._rewire_stale_port_references(group_node)

        logging.info(
            "WorkflowGroup '%s' embedded via Graph.group_nodes(): children=%s",
            label, node_labels_in_graph,
        )

    @staticmethod
    def _find_group_input_port(
        group_node,
        child_node_label: str,
        child_port_label: str,
    ) -> Optional[str]:
        """
        Return the GroupNode input boundary port name that maps to
        (child_node_label, child_port_label), or None.

        Searches _input_boundaries (cross-group wired ports) first,
        then _exposed_input_map (unconnected exposed ports).
        """
        for gport, bp in getattr(
            group_node, "_input_boundaries", {}
        ).items():
            if (
                bp.internal_node_label == child_node_label
                and bp.internal_port_name == child_port_label
            ):
                return gport
        for gport, (nl, pl) in getattr(
            group_node, "_exposed_input_map", {}
        ).items():
            if nl == child_node_label and pl == child_port_label:
                return gport
        return None

    @staticmethod
    def _find_group_output_port(
        group_node,
        child_node_label: str,
        child_port_label: str,
    ) -> Optional[str]:
        """
        Return the GroupNode output boundary port name that maps to
        (child_node_label, child_port_label), or None.

        Searches _output_boundaries (cross-group wired ports) first,
        then _exposed_output_map (last-child auto-exposed ports).
        """
        for gport, bp in getattr(
            group_node, "_output_boundaries", {}
        ).items():
            if (
                bp.internal_node_label == child_node_label
                and bp.internal_port_name == child_port_label
            ):
                return gport
        for gport, (nl, pl) in getattr(
            group_node, "_exposed_output_map", {}
        ).items():
            if nl == child_node_label and pl == child_port_label:
                return gport
        return None

    def _rewire_stale_port_references(self, group_node) -> None:
        """
        After Graph.group_nodes() moves children into the subgraph, any
        downstream node whose input port ._value holds a Port reference
        to a child node must be updated to reference the GroupNode's
        boundary output port instead.

        Searches both _output_boundaries and _exposed_output_map since
        group_nodes() places ports into one or the other depending on
        whether the port had a cross-group edge or was auto-exposed.
        """
        group_label = group_node.label

        # Build lookup: (child_node_label, child_port_label) → gport_name
        child_to_boundary: dict[tuple[str, str], str] = {}

        for gport, bp in getattr(
            group_node, "_output_boundaries", {}
        ).items():
            child_to_boundary[
                (bp.internal_node_label, bp.internal_port_name)
            ] = gport

        for gport, (nl, pl) in getattr(
            group_node, "_exposed_output_map", {}
        ).items():
            child_to_boundary[(nl, pl)] = gport

        if not child_to_boundary:
            return

        for node in self._graph.nodes.values():
            if node is group_node:
                continue
            for port in node.inputs.ports.values():
                val = port._value
                if not isinstance(val, Port):
                    continue
                key = (val.node.label, val.label)
                boundary_port_name = child_to_boundary.get(key)
                if boundary_port_name is not None:
                    port._value = group_node.outputs.ports[boundary_port_name]
                    port.ready  = True
                    logging.debug(
                        "Rewired %s.%s: %s/%s → %s/%s",
                        node.label, port.label,
                        val.node.label, val.label,
                        group_label, boundary_port_name,
                    )

    # ================================================================== #
    #  Group introspection                                                 #
    # ================================================================== #

    @property
    def groups(self) -> dict[str, NodeGroup]:
        """Read-only copy of the group registry."""
        return dict(self._groups)

    def get_node_groups(
        self,
        node: Union[str, Node],
    ) -> list[NodeGroup]:
        """Return every NodeGroup containing *node*."""
        label = node if isinstance(node, str) else node.label
        return [g for g in self._groups.values() if label in g]

    # ================================================================== #
    #  Execution                                                           #
    # ================================================================== #

    def run(
        self,
        db=None,
        executor=None,
        store_path: Optional[Union[str, Path]] = None,
        global_store: Optional[bool] = None,
        verbose: bool = False,
    ):
        """
        Execute the workflow.

        Backends
        --------
        Basic     Sequential topological execution (backward-compatible).
        Enhanced  Activated by executor / store_path / global_store / verbose.
        """
        executor_node = None

        # Auto-detect executor node
        if executor is None and hasattr(self, "executor"):
            candidate = getattr(self, "executor")
            if isinstance(candidate, Node) and len(candidate.outputs) > 0:
                executor_node = candidate
                if verbose:
                    print(f"Using executor node: {executor_node.label} … ", end="")
                try:
                    for _, port in executor_node.inputs.ports.items():
                        if not port.ready and port.default is not None:
                            port._value = port.default
                            port.ready = True
                    executor_node.run(db=db)
                    executor = list(executor_node.outputs.values())[0].value
                    if verbose:
                        print("✓")
                except Exception as exc:
                    if verbose:
                        print(f"✗ ({exc})")
                    executor = None

        needs_enhanced = (
            executor is not None
            or store_path is not None
            or global_store is not None
            or verbose
        )
        if needs_enhanced:
            from .executor import GraphExecutor

            exclude = [executor_node] if executor_node else []
            gx = GraphExecutor(self._graph, exclude_nodes=exclude)
            return gx.run(
                db=db,
                executor=executor,
                store_path=store_path,
                global_store=global_store,
                verbose=verbose,
            )

        if executor_node is not None:
            tmp = self._graph.copy()
            tmp.nodes.pop(executor_node.label, None)
            return tmp.run()

        return self._graph.run()

    # ================================================================== #
    #  Utility                                                             #
    # ================================================================== #

    def pull(self):
        """Pull-based execution from the sink node(s)."""
        return self._graph.pull()

    def copy(self) -> "Workflow":
        """Return an independent deep copy of the workflow."""
        new_wf = Workflow(self.name)
        new_wf._graph = self._graph.copy()
        for label, node in new_wf._graph.nodes.items():
            super(Workflow, new_wf).__setattr__(label, node)
            node._workflow = new_wf
        return new_wf

    # ================================================================== #
    #  Dunder helpers                                                      #
    # ================================================================== #

    def __repr__(self) -> str:
        return (
            f"Workflow('{self.name}', "
            f"nodes={len(self._graph.nodes)}, "
            f"edges={len(self._graph.edges)}, "
            f"groups={len(self._groups)})"
        )

    def __contains__(self, item: Union[str, Node]) -> bool:
        label = item if isinstance(item, str) else getattr(item, "label", None)
        return label in self._graph.nodes

    def __len__(self) -> int:
        return len(self._graph.nodes)

    def __iter__(self):
        return iter(self._graph.nodes)
