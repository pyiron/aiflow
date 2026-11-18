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
    wf.my_group = [node_a, node_b]      groups nodes into a GroupNode
    wf.my_group = wf.other.grp.copy()  embeds a copied GroupNode

Group interface
---------------
    wf.grp.input_aliases.alias  = wf.child.inputs.port
    wf.grp.output_aliases.alias = wf.child.outputs.port
    del wf.grp                          ungroups, restores child nodes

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

from .graph import Edge, Graph
from .node import GroupNode, Node, Port, _is_plain_node_type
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
            "description",
            "run",
            "pull",
            "copy",
            "groups",
            "get_node_groups",
            "add_node",
            "remove_node",
            "db",
            "storage_path",
            "storage_enabled",
        ]
    )

    # Set with super().__setattr__ in __init__, past the dispatch in __setattr__;
    # declared so that type checkers know them.
    _graph: Graph
    _groups: dict[str, GroupNode]
    _protected_names: set[str]

    def __init__(self, name: str, db=None, storage_path=None):
        super().__setattr__(
            "_graph", Graph(label=name, db=db, storage_path=storage_path)
        )
        super().__setattr__("_groups", {})
        super().__setattr__("_protected_names", set(self._PROTECTED))
        self.name = name

    @property
    def description(self) -> str:
        return self._graph.description

    @description.setter
    def description(self, value: str) -> None:
        self._graph.description = value

    @property
    def storage_enabled(self) -> bool:
        """Whether run results of this workflow are written to the database.

        The switch itself lives on the graph as ``_recording_enabled``, which is
        what the executor consults.  Exposing it here is what lets a generated
        workflow file carry it: ``wf.storage_enabled = False`` in the source is
        an ordinary attribute assignment, and the loader simply execs the file.
        """
        return self._graph._recording_enabled is not False

    @storage_enabled.setter
    def storage_enabled(self, value: bool) -> None:
        self._graph._recording_enabled = bool(value)

    # ================================================================== #
    #  Attribute assignment dispatch                                       #
    # ================================================================== #

    def __setattr__(self, label: str, value: object) -> None:
        """
        Dispatch rules (checked in order)
        ----------------------------------
        1. Private names (start with ``_``)  → super().__setattr__
        2. Protected names                   → super().__setattr__
        3. list whose items are all Node     → _validate_and_add_group()
        4. Node instance (incl. GroupNode)   → _add_node()
        5. Everything else                   → super().__setattr__

        GroupNode is a subclass of Node, so rule 4 handles factory groups
        as well as plain nodes; rule 3 handles list-based group creation.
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

    def _add_node(self, label: str, node: Node) -> None:
        label = self._unique_label(label)
        node.label = label
        node._workflow = self

        if isinstance(node, GroupNode):
            self._graph.nodes[label] = node
            node._graph = self._graph
            for child in node.subgraph.nodes.values():
                child.parent = label
            self._groups[label] = node  # factory-created groups visible in wf.groups
        else:
            self._graph.add_node(node)

        super().__setattr__(label, node)

        # Determine which ports to inspect for edge inference.
        # For GroupNodes: use the group-surface input ports (boundary ports).
        # For plain nodes: use all input ports as before.
        ports_to_check = node.inputs.ports

        for port_label, port in ports_to_check.items():
            value = port._value

            if port.type == "Node" and isinstance(value, str):
                if value in self._graph.nodes:
                    value = self._graph.nodes[value]
                    port.value = value
                else:
                    raise ValueError(
                        f"Node '{value}' referenced by "
                        f"'{node.label}.{port_label}' not found in "
                        f"workflow '{self.name}'."
                    )

            if isinstance(value, Port):
                self._add_port_edge(value, label, port_label)
                # Clear the Port-object reference now that the edge exists.
                # The actual value will be wired at execution time.
                port._value = NotData
                port._connected = True
            elif isinstance(value, Node):
                if value.label in self._graph.nodes:
                    self._add_node_edge(value, node, port_label)
                    port._value = NotData
                    port._connected = True
                else:
                    logging.warning(
                        "_add_node: port '%s.%s' references node '%s' "
                        "which is not yet in the graph — skipping edge.",
                        label,
                        port_label,
                        value.label,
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
            raise ValueError(f"Input port '{input_label}' not found on '{node.label}'.")
        if isinstance(port.type, str):
            return port.type == "Node"
        if _is_plain_node_type(port.type):
            return True
        return False

    # ================================================================== #
    #  Group management                                                    #
    # ================================================================== #

    def _validate_and_add_group(self, label: str, items: list) -> "GroupNode":
        """
        Validate *items*, call Graph.group_nodes(), register the GroupNode.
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
                f"All group members must be Node instances. Non-node items — {detail}"
            )

        gn = self._graph.group_nodes(
            node_names=[item.label for item in items],
            group_name=label,
        )
        gn._graph = self._graph  # ensure incoming/outgoing edge inspection works
        self._groups[label] = gn

        logging.info(
            "Group '%s' created via Graph.group_nodes(): members=%s",
            label,
            [item.label for item in items],
        )
        return gn

    def _remove_group(self, label: str) -> None:
        """
        Dissolve a group.

        Calls Graph.ungroup_node() to restore children to the top level,
        then removes the GroupNode from the registry.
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
    def groups(self) -> dict[str, "GroupNode"]:
        """Read-only copy of the group registry (both list- and factory-created)."""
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
        node: str | Node,
    ) -> list["GroupNode"]:
        """Return every GroupNode group containing *node*."""
        label = node if isinstance(node, str) else node.label
        return [g for g in self._groups.values() if label in g]

    # ================================================================== #
    #  Execution                                                           #
    # ================================================================== #

    def run(
        self,
        db=None,
        executor=None,
        store_path: str | Path | None = None,
        global_store: bool | None = None,
        verbose: bool = False,
        wait: bool = True,
        retry: bool = False,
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
        wait : bool
            ``False`` submits cluster work and returns instead of blocking
            until the queue is done: the submitted node is left ``Submitted``,
            the nodes needing its result are skipped, and the jobs are listed
            in ``wf.last_submissions``.  Collect them later by running the
            workflow again, or from the Database panel.  This is what makes a
            parametric study a ``for`` loop rather than a serial queue of one.
            Individual executors can ask for the same with
            ``SlurmExecutor(non_modal=True)``.
        retry : bool
            ``True`` submits a node again whose last queue job died.  Without
            it such a node raises (or, in a non-modal run, is reported as)
            :class:`~aiflow.core.remote_cache.QueueJobFailed` and nothing is
            submitted: an out-of-memory job re-run unchanged only wastes the
            same hours again.  Read ``wf.<node>.job_report()`` first; if the
            cause was a resource limit, raise it on the executor node — those
            inputs are not part of the node hash, so the retry still lands on
            the same cache key.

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
            from .remote_cache import publish_non_modal, publish_retry

            exclude = [executor_node] if executor_node else []
            gx = GraphExecutor(self._graph, exclude_nodes=exclude)
            with publish_non_modal(wait), publish_retry(retry):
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
            result = tmp.run(wait=wait, retry=retry)
            # The copy ran, so the copy is what knows what went to the queue.
            self._graph._last_submissions = tmp.last_submissions
            self._graph._last_job_failures = tmp.last_job_failures
            return result

        return self._graph.run(wait=wait, retry=retry)

    @property
    def last_submissions(self) -> list:
        """The queue jobs the last run walked away from — see ``run(wait=False)``."""
        return self._graph.last_submissions

    @property
    def last_job_failures(self) -> list:
        """The queue jobs the last run found dead — see ``run(retry=...)``.

        Empty after an ordinary run.  Each entry is a
        :class:`~aiflow.core.remote_cache.QueueJobFailed`; ``failure.details()`` prints
        the full post-mortem, including the tail of what the job wrote.
        """
        return self._graph.last_job_failures

    # ================================================================== #
    #  Utility                                                             #
    # ================================================================== #

    def pull(self):
        """Pull-based execution from the sink node(s)."""
        return self._graph.pull()

    def copy(self) -> "Workflow":
        """Return an independent deep copy of the workflow."""
        new_wf = Workflow(
            self.name, db=self._graph._db, storage_path=self._graph._storage_path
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
    #  Pickle / deepcopy                                                   #
    # ================================================================== #

    def __getstate__(self) -> dict:
        # A registered node is both an attribute and an entry of _graph.nodes
        # (and a group also one of _groups).  Pickled as separate references
        # they would come back as separate objects, so that ``wf.a`` is no
        # longer the node the graph runs.  Only the graph carries the nodes;
        # the other references are rebound to its nodes in __setstate__.
        state = dict(self.__dict__)
        nodes = self._graph.nodes

        def _in_graph(value) -> bool:
            return isinstance(value, Node) and nodes.get(value.label) is value

        node_attrs = {k: v.label for k, v in state.items() if _in_graph(v)}
        for attr in node_attrs:
            del state[attr]
        state["_groups"] = {k: v for k, v in self._groups.items() if not _in_graph(v)}
        state["_node_attrs"] = node_attrs
        state["_group_labels"] = [k for k, v in self._groups.items() if _in_graph(v)]
        return state

    def __setstate__(self, state: dict) -> None:
        state = dict(state)
        node_attrs = state.pop("_node_attrs", {})
        group_labels = state.pop("_group_labels", [])
        self.__dict__.update(state)
        nodes = self._graph.nodes
        for attr, label in node_attrs.items():
            node = nodes.get(label)
            if node is not None:
                self.__dict__[attr] = node
                node._workflow = self
        for label in group_labels:
            if label in nodes:
                self._groups[label] = nodes[label]

    # ================================================================== #
    #  Persistence                                                         #
    # ================================================================== #

    def save(self, path=None, format: str = "code"):
        """Save this workflow to *path*.

        Parameters
        ----------
        path :
            Directory or file path. When a directory is given the filename
            is ``<name>.py`` (format="code") or ``<name>.json``
            (format="json"). Defaults to the current working directory.
        format : {"code", "json"}
            "code" (default) writes a human-readable ``.py`` source file.
            "json" writes the full graph state as a JSON file.

        Returns
        -------
        pathlib.Path
            The path of the written file.
        """
        from pathlib import Path

        p = Path(path) if path is not None else Path(".")
        if format == "code":
            if p.is_dir() or not p.suffix:
                p = p / f"{self._graph.label}.py"
            return self._graph.save_as_code(p)
        elif format == "json":
            if p.is_dir() or not p.suffix:
                p = p / f"{self._graph.label}.json"
            self._graph.save(str(p))
            return p
        else:
            raise ValueError(f"Unknown format {format!r}. Use 'code' or 'json'.")

    @classmethod
    def load(cls, path, format: str | None = None, **kwargs) -> "Workflow":
        """Load a workflow from a ``.py`` or ``.json`` file.

        Parameters
        ----------
        path :
            Path to the file. The format is inferred from the extension
            unless *format* is given explicitly.
        format : {"code", "json"} or None
            When None (default) the extension of *path* determines the
            format: ``.py`` → "code", ``.json`` → "json".
        **kwargs :
            Forwarded to ``Graph.load`` / ``Graph.load_from_code``
            (e.g. ``force_module_reload``, ``db``).

        Returns
        -------
        Workflow
        """
        from pathlib import Path

        from .graph import Graph

        p = Path(path)
        if format is None:
            format = "code" if p.suffix == ".py" else "json"

        if format == "code":
            graph = Graph.load_from_code(p, **kwargs)
        else:
            graph = Graph.load(str(p), **kwargs)

        wf = cls(graph.label)
        wf._graph = graph
        # Re-bind node instance attributes so `wf.<label>` works.
        # (_add_node sets them via super().__setattr__; loading bypasses that.)
        for label, node in graph.nodes.items():
            object.__setattr__(wf, label, node)
        return wf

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

    def __contains__(self, item: str | Node) -> bool:
        label = item if isinstance(item, str) else getattr(item, "label", None)
        return label in self._graph.nodes

    def __len__(self) -> int:
        return len(self._graph.nodes)

    def __iter__(self):
        return iter(self._graph.nodes)
