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
    wf.my_group = wf.other.grp.copy()  embeds a WorkflowGroup directly
                                        (WorkflowGroup IS a GroupNode)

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

    WorkflowGroup instances (produced by @group_node factories) are also
    registered by attribute assignment.  Because WorkflowGroup is a
    subclass of GroupNode (which is a subclass of Node), no special-casing
    is needed — they are handled by the same ``isinstance(value, Node)``
    branch as any other node::

        @group_node("out")
        def my_group(x=1.0):
            inner = Workflow("my_group")
            inner.add = AddNode(a=x, b=2.0)
            return inner.add

        wf.grp   = my_group(x=3.0)          # WorkflowGroup → registered as Node
        wf.other = OtherNode(data=wf.grp)   # edge inferred automatically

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
            "db",
            "storage_path",
        ]
    )

    def __init__(self, name: str, db=None, storage_path=None):
        super().__setattr__("_graph", Graph(label=name, db=db, storage_path=storage_path))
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
        3. list whose items are all Node     → _add_group()
        4. Node instance (incl. WorkflowGroup, GroupNode) → _add_node()
        5. Everything else                   → super().__setattr__

        Note: WorkflowGroup is a subclass of GroupNode which is a subclass
        of Node, so rule 4 handles it without any special-casing.
        """
        if label.startswith("_") or label in self._protected_names:
            super().__setattr__(label, value)
            return

        if isinstance(value, list):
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
        label      = self._unique_label(label)
        node.label = label
        node._workflow = self

        if isinstance(node, WorkflowGroup):
            # WorkflowGroup is a fully self-contained GroupNode.
            # Its subgraph, boundary metadata, and ports are already built
            # by WorkflowGroupFactory.  We register it directly — bypassing
            # Graph.add_node's label-collision rename — and fix up child
            # parent references to use the (possibly suffixed) label.
            self._graph.nodes[label] = node
            node._graph = self._graph
            for child in node.subgraph.nodes.values():
                child.parent = label
                # child._workflow = None         
                # child._graph = node.subgraph  
        else:
            self._graph.add_node(node)

        super().__setattr__(label, node)

        for port_label, port in node.inputs.ports.items():
            value = port.value

            if port.type == "Node" and isinstance(value, str):
                if value in self._graph.nodes:
                    value      = self._graph.nodes[value]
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
                if value.label in self._graph.nodes:
                    self._add_node_edge(value, node, port_label)
                else:
                    logging.warning(
                        "_add_node: port '%s.%s' references node '%s' "
                        "which is not yet in the graph — skipping edge.",
                        label, port_label, value.label,
                    )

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
            counter  += 1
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
        """
        Create an edge from *source_node* to *target_node*.*target_handle*.

        If the target port is Node-typed, the "self" handle is used so that
        the downstream node receives the source node object itself.
        Otherwise the source node's single output port is used (raises if
        the source has multiple outputs and none is specified).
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
            raise ValueError(
                f"Input port '{input_label}' not found on '{node.label}'."
            )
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

        gn = self._graph.group_nodes(
            node_names=[item.label for item in items],
            group_name=label,
        )

        node_group = NodeGroup(label=label, group_node=gn, graph=self._graph)
        self._groups[label] = node_group

        logging.info(
            "Group '%s' created via Graph.group_nodes(): members=%s",
            label,
            [item.label for item in items],
        )
        return node_group

    def _remove_group(self, label: str) -> None:
        """
        Remove group annotation.

        Calls Graph.ungroup_node() to restore children to the top level,
        then removes the NodeGroup from the registry.
        """
        if label not in self._groups:
            raise KeyError(f"No group '{label}' in workflow '{self.name}'.")

        restored = self._graph.ungroup_node(label)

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

    # ================================================================== #
    #  Group introspection                                                 #
    # ================================================================== #

    @property
    def groups(self) -> dict[str, NodeGroup]:
        """Read-only copy of the group registry."""
        return dict(self._groups)

    @property
    def db(self):
        """Get the database connection."""
        return self._graph._db

    @db.setter
    def db(self, value):
        """Set the database connection."""
        self._graph._db = value

    @property
    def storage_path(self):
        """Get the storage path for HDF5 files."""
        return self._graph._storage_path

    @storage_path.setter
    def storage_path(self, value):
        """Set the storage path for HDF5 files."""
        self._graph._storage_path = value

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

        Parameters
        ----------
        db : optional
            Database connection for node storage and retrieval.
            If None, uses the database passed to __init__ (if any).
        executor : optional
            Execution backend (e.g., MPIExecutor for parallel execution).
        store_path : str or Path, optional
            Storage path for HDF5 files.
            If None, uses storage_path from __init__ or global default.
        global_store : bool, optional
            Enable global storage mode.
        verbose : bool
            Print detailed execution information.

        Backends
        --------
        Basic     Sequential topological execution (backward-compatible).
        Enhanced  Activated by executor / store_path / global_store / verbose.
        """
        # Use instance database if not provided
        if db is None:
            db = self._graph._db

        executor_node = None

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
        new_wf = Workflow(
            self.name,
            db=self._graph._db,
            storage_path=self._graph._storage_path
        )
        new_wf._graph = self._graph.copy()
        # Preserve _db and _storage_path on the copied graph
        new_wf._graph._db = self._graph._db
        new_wf._graph._storage_path = self._graph._storage_path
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