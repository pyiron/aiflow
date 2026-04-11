"""
workflow.py
───────────
Proxy-free workflow implementation using direct node references and
edge management.

Public API
----------
    Workflow        DAG-based workflow container with automatic edge inference,
                    group support, and multiple execution backends.

Node assignment
---------------
    wf.my_node  = SomeNode(...)         registers node, infers edges
    wf.my_group = [node_a, node_b]      registers a NodeGroup (metadata only)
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
from .node  import Node, Port
from .groups import NodeGroup, WorkflowGroup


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

    # Names that are never treated as node / group assignments.
    # Checked BEFORE _graph or _groups exist, so must be a class-level
    # frozenset — never an instance attribute lookup.
    _PROTECTED: frozenset[str] = frozenset([
        "name",
        "run",
        "pull",
        "copy",
        "groups",
        "get_node_groups",
        "add_node",
        "remove_node",
    ])

    def __init__(self, name: str):
        # ----------------------------------------------------------------
        # CRITICAL ORDER: bootstrap all attributes that __setattr__ reads
        # BEFORE any normal assignment (including self.name = name).
        #
        # Every line here must use super().__setattr__ directly so that
        # our overridden __setattr__ is never invoked during bootstrap.
        # ----------------------------------------------------------------

        # 1. Internal graph — must exist before _add_node is ever called
        super().__setattr__("_graph", Graph(label=name))

        # 2. Group registry — must exist before _add_group is ever called
        super().__setattr__("_groups", {})

        # 3. Per-instance protected-name set (allows subclass extension)
        #    Seeded from the class-level frozenset.
        super().__setattr__("_protected_names", set(self._PROTECTED))

        # 4. Now safe to use normal assignment — __setattr__ can read
        #    _protected_names and will route 'name' through super().
        self.name = name

    # ================================================================== #
    #  Attribute assignment dispatch                                       #
    # ================================================================== #

    def __setattr__(self, label: str, value: object) -> None:
        """
        Intercept attribute assignment and dispatch to the correct handler.

        Dispatch rules (checked in order)
        ----------------------------------
        1. Private names (start with ``_``)  → super().__setattr__
        2. Protected names                   → super().__setattr__
        3. WorkflowGroup instance            → _embed_workflow_group()
        4. list whose items are all Node     → _add_group()
        5. Node instance                     → _add_node()
        6. Everything else                   → super().__setattr__

        Notes
        -----
        ``_protected_names`` is read here on every call, so it must be
        initialised via ``super().__setattr__`` in ``__init__`` before
        any normal assignment runs.
        """
        # Rules 1 & 2 — bypass dispatch for private / protected names
        if label.startswith("_") or label in self._protected_names:
            super().__setattr__(label, value)
            return

        # Rule 3 — embed a copied WorkflowGroup
        if isinstance(value, WorkflowGroup):
            self._embed_workflow_group(label, value)
            return

        # Rule 4 — list of nodes → NodeGroup
        if isinstance(value, list):
            self._validate_and_add_group(label, value)
            return

        # Rule 5 — single Node → register in graph
        if isinstance(value, Node):
            if label in self._graph.nodes:
                raise ValueError(
                    f"Node '{label}' already exists in workflow "
                    f"'{self.name}'. Use a different attribute name or "
                    f"remove the existing node first."
                )
            self._add_node(label, value)
            return

        # Rule 6 — everything else (str, int, custom objects, …)
        super().__setattr__(label, value)

    def __delattr__(self, label: str) -> None:
        """
        ``del wf.grp`` removes the group annotation without touching
        the underlying nodes or edges.

        Standard ``AttributeError`` is raised for non-group attributes.
        """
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

        Duplicate label handling
        ------------------------
        If *label* already exists a numeric suffix is appended:
        ``"compute"`` → ``"compute_1"`` → ``"compute_2"`` …

        Edge inference
        --------------
        For each input port whose value is a ``Port`` or ``Node`` object
        a directed ``Edge`` is created automatically:

        * ``Port`` value  → edge from that specific output port.
        * ``Node`` value  → edge from the node's sole output port
          (raises if the source has more than one output and no port
          was specified explicitly).
        * ``str``  value on a ``"Node"``-typed port → resolved to a
          ``Node`` by label lookup in the current graph.
        """
        label = self._unique_label(label)

        node.label     = label
        node._workflow = self
        self._graph.add_node(node)
        super().__setattr__(label, node)

        for port_label, port in node.inputs.ports.items():
            value = port.value

            # Resolve string reference → Node for Node-typed ports
            if port.type == "Node" and isinstance(value, str):
                if value in self._graph.nodes:
                    value      = self._graph.get_node(value)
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

    def _unique_label(self, label: str) -> str:
        """
        Return *label* unchanged when free; append a counter otherwise.

        ``"x"`` → ``"x_1"`` → ``"x_2"`` …
        ``"x_1"`` (if taken) → ``"x_2"`` …
        """
        if label not in self._graph.nodes:
            return label

        parts = label.rsplit("_", 1)
        if len(parts) == 2 and parts[1].isdigit():
            base, counter = parts[0], int(parts[1])
        else:
            base, counter = label, 1

        candidate = f"{base}_{counter}"
        while candidate in self._graph.nodes:
            counter  += 1
            candidate = f"{base}_{counter}"
        return candidate

    def _add_port_edge(
        self,
        source_port: Port,
        target_label: str,
        target_handle: str,
    ) -> None:
        """Create a graph edge from *source_port* to *target_label*/*target_handle*."""
        edge = Edge(
            source=source_port.node.label,
            sourceHandle=source_port.label,
            target=target_label,
            targetHandle=target_handle,
        )
        self._graph.add_edge(edge)
        logging.info(
            "%s/%s → %s/%s",
            source_port.node.label, source_port.label,
            target_label, target_handle,
        )

    def _add_node_edge(
        self,
        source_node: Node,
        target_node: Node,
        target_handle: str,
    ) -> None:
        """
        Create an edge from *source_node* to *target_node*.*target_handle*.

        Uses the special ``"self"`` source handle when the target port is
        typed as ``Node``; otherwise requires the source to have exactly
        one output port.
        """
        if self._is_node_typed_port(target_node, target_handle):
            source_handle = "self"
        elif len(source_node.outputs) == 1:
            source_handle = list(source_node.outputs.values())[0].label
        else:
            available = ", ".join(source_node.outputs.ports)
            raise ValueError(
                f"Node '{source_node.label}' has "
                f"{len(source_node.outputs)} output ports ({available}). "
                f"Specify the port explicitly:  "
                f"{source_node.label}.outputs.<port_name>"
            )

        self._graph.add_edge(Edge(
            source=source_node.label,
            sourceHandle=source_handle,
            target=target_node.label,
            targetHandle=target_handle,
        ))
        logging.info(
            "%s/%s → %s/%s",
            source_node.label, source_handle,
            target_node.label, target_handle,
        )

    def _is_node_typed_port(self, node: Node, input_label: str) -> bool:
        """
        Return ``True`` when *input_label* on *node* expects a Node object.

        Accepts the string annotation ``"Node"`` and actual ``Node``
        subclasses.

        Raises
        ------
        ValueError
            If *input_label* does not exist on *node*.
        """
        port = node.inputs.ports.get(input_label)
        if port is None:
            raise ValueError(
                f"Input port '{input_label}' not found on node '{node.label}'."
            )
        if isinstance(port.type, str):
            return port.type == "Node"
        if isinstance(port.type, type) and issubclass(port.type, Node):
            return True
        return False

    # ================================================================== #
    #  Group management                                                    #
    # ================================================================== #

    def _validate_and_add_group(self, label: str, items: list) -> None:
        """Validate *items* then delegate to :meth:`_add_group`."""
        if not items:
            raise ValueError(
                f"Cannot create group '{label}' from an empty list."
            )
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
        self._add_group(label, items)

    def _add_group(self, label: str, nodes: list) -> None:
        """
        Create a :class:`~nodes.groups.NodeGroup` and register it.

        Parameters
        ----------
        label : str
            Attribute name, e.g. ``'preprocessing'``.
        nodes : list[Node]
            Node instances already registered in this workflow.

        Raises
        ------
        ValueError
            If any node is not yet registered in the workflow graph.
        """
        group = NodeGroup(label=label, nodes=nodes, graph=self._graph)
        self._groups[label] = group
        super().__setattr__(label, group)
        logging.info(
            "Group '%s' created: members=%s",
            label, [n.label for n in nodes],
        )

    def _remove_group(self, label: str) -> None:
        """
        Remove the group annotation identified by *label*.

        Nodes and edges are never affected.

        Raises
        ------
        KeyError
            If no group named *label* exists.
        """
        if label not in self._groups:
            raise KeyError(
                f"No group '{label}' in workflow '{self.name}'."
            )
        del self._groups[label]
        try:
            super().__delattr__(label)
        except AttributeError:
            pass
        logging.info(
            "Group '%s' removed from '%s' (nodes/edges preserved).",
            label, self.name,
        )

    def _embed_workflow_group(self, label: str, wg: WorkflowGroup) -> None:
        """
        Merge a WorkflowGroup into this workflow.

        All internal node labels are namespaced as ``{label}__{node}``
        to avoid collisions.  Internal edges are recreated with namespaced
        labels.  The WorkflowGroup's port alias targets are updated to point
        at the namespaced copies so ``wf.prep.outputs.features`` continues
        to resolve correctly after embedding.

        Parameters
        ----------
        label : str
            Attribute name, e.g. ``'prep'``.
        wg : WorkflowGroup
            Produced by NodeGroup.copy() or WorkflowGroupFactory.
        """
        # ── 1. Build namespace map ─────────────────────────────────────────
        #       internal_label  →  namespaced_label
        node_remap: dict[str, str] = {
            internal: f"{label}__{internal}"
            for internal in wg._graph.nodes
        }

        logging.debug(
            "_embed_workflow_group '%s': node_remap=%s", label, node_remap
        )

        # ── 2. Register nodes under namespaced labels ──────────────────────
        for internal_label, node in wg._graph.nodes.items():
            ns_label = node_remap[internal_label]
            node.label     = ns_label
            node._workflow = self

            # Fix port back-references to use the updated node label
            for port in node.inputs.ports.values():
                port.node = node
            for port in node.outputs.ports.values():
                port.node = node

            self._graph.add_node(node)
            super().__setattr__(ns_label, node)

        # ── 3. Recreate internal edges with namespaced labels ──────────────
        for edge in wg._graph.edges:
            src = getattr(edge, "source", None)
            tgt = getattr(edge, "target", None)
            if src not in node_remap:
                logging.warning(
                    "Edge source '%s' not in node_remap %s — skipping",
                    src, list(node_remap),
                )
                continue
            if tgt not in node_remap:
                logging.warning(
                    "Edge target '%s' not in node_remap %s — skipping",
                    tgt, list(node_remap),
                )
                continue
            self._graph.add_edge(Edge(
                source=node_remap[src],
                sourceHandle=edge.sourceHandle,
                target=node_remap[tgt],
                targetHandle=edge.targetHandle,
            ))

        # ── 4. Update WorkflowGroup port aliases → namespaced ports ───────
        #       wg.inputs/outputs still hold aliases pointing at ports whose
        #       port.node.label is now the namespaced label (set in step 2).
        #       We look up by the CURRENT port.node.label (already namespaced)
        #       in self._graph.nodes.

        for alias, port in list(wg.inputs):
            current_node_label = port.node.label   # already namespaced from step 2
            if current_node_label not in self._graph.nodes:
                raise KeyError(
                    f"While embedding group '{label}': "
                    f"input alias '{alias}' references node "
                    f"'{current_node_label}' which is not in the workflow graph. "
                    f"Workflow nodes: {list(self._graph.nodes)}"
                )
            ns_node = self._graph.nodes[current_node_label]
            if port.label not in ns_node.inputs.ports:
                raise KeyError(
                    f"While embedding group '{label}': "
                    f"input alias '{alias}' references port '{port.label}' "
                    f"which does not exist on node '{current_node_label}'. "
                    f"Available ports: {list(ns_node.inputs.ports)}"
                )
            wg.inputs._aliases[alias] = ns_node.inputs.ports[port.label]

        for alias, port in list(wg.outputs):
            current_node_label = port.node.label   # already namespaced from step 2
            if current_node_label not in self._graph.nodes:
                raise KeyError(
                    f"While embedding group '{label}': "
                    f"output alias '{alias}' references node "
                    f"'{current_node_label}' which is not in the workflow graph. "
                    f"Workflow nodes: {list(self._graph.nodes)}"
                )
            ns_node = self._graph.nodes[current_node_label]
            if port.label not in ns_node.outputs.ports:
                raise KeyError(
                    f"While embedding group '{label}': "
                    f"output alias '{alias}' references port '{port.label}' "
                    f"which does not exist on node '{current_node_label}'. "
                    f"Available ports: {list(ns_node.outputs.ports)}"
                )
            wg.outputs._aliases[alias] = ns_node.outputs.ports[port.label]

        # ── 5. Store WorkflowGroup as attribute ────────────────────────────
        super().__setattr__(label, wg)
        logging.info(
            "WorkflowGroup '%s' embedded as '%s': nodes=%s",
            wg.name, label, list(node_remap.values()),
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
        """
        Return every group containing *node*.

        Parameters
        ----------
        node : str or Node

        Returns
        -------
        list[NodeGroup]
            Empty when the node belongs to no group.
        """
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

        Execution backends
        ------------------
        Basic (default)
            Sequential topological execution.
            Returns the last node's output value (backward-compatible).

        GraphExecutor (enhanced)
            Activated when any of ``executor``, ``store_path``,
            ``global_store``, or ``verbose`` are supplied.
            Returns ``dict[node_label, output]``.

        Executor node auto-detection
            If a ``Node`` attribute named ``executor`` exists and no
            explicit *executor* is passed, that node is run first to
            produce the executor object and is then excluded from the
            main graph execution.

        Parameters
        ----------
        db : optional
            Database connection forwarded to node storage helpers.
        executor : concurrent.futures.Executor, optional
            Parallel executor (e.g. ``ThreadPoolExecutor``).
        store_path : Path or str, optional
            Storage root for cached node outputs.
        global_store : bool, optional
            Override individual node store flags when ``True``.
        verbose : bool
            Print per-node progress and summary statistics.

        Returns
        -------
        Any
            Last node's output (basic) or ``dict`` (enhanced).
        """
        executor_node = None

        # ── Auto-detect executor node ──────────────────────────────────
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
                            port.ready  = True
                    executor_node.run(db=db)
                    executor = list(executor_node.outputs.values())[0].value
                    if verbose:
                        print("✓")
                except Exception as exc:
                    if verbose:
                        print(f"✗ ({exc})")
                    executor = None

        # ── Enhanced execution ─────────────────────────────────────────
        needs_enhanced = (
            executor   is not None
            or store_path   is not None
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

        # ── Basic execution ────────────────────────────────────────────
        if executor_node is not None:
            tmp = self._graph.copy()
            tmp.nodes.pop(executor_node.label, None)
            return tmp.run()

        return self._graph.run()

    # ================================================================== #
    #  Utility                                                             #
    # ================================================================== #

    def pull(self):
        """Trigger pull-based execution from the sink node(s)."""
        return self._graph.pull()

    def copy(self) -> "Workflow":
        """
        Return an independent deep copy of the workflow.

        Group annotations are not copied; they reference node objects
        by label and must be re-declared against the new instances if
        required.

        Returns
        -------
        Workflow
        """
        new_wf        = Workflow(self.name)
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
        """``'node_label' in wf``  or  ``node_instance in wf``."""
        label = item if isinstance(item, str) else getattr(item, "label", None)
        return label in self._graph.nodes

    def __len__(self) -> int:
        """Number of registered nodes."""
        return len(self._graph.nodes)

    def __iter__(self):
        """Iterate over registered node labels."""
        return iter(self._graph.nodes)