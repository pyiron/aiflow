# BSD 3-Clause License
#
# Copyright (c) 2025, Jörg Neugebauer
# All rights reserved.

"""
Graph container and grouping logic for the graph system.
"""

from .node import (
    Node,
    GroupNode,
    NodeStatus,
    Port,
    get_node_from_path,
    NotData,
    _is_plain_node_type,
    _serialise_port,
)
from .ports import PortList, get_port_list, is_port_list_port
from types import SimpleNamespace
from .edge import Edge
from .graph_utils import expand_node, collapse_node
from typing import Union, Any
from dataclasses import dataclass, field
import contextlib
import json
import logging
import warnings
from ._html import html_table

# Re-exported: GraphCancelled lives in cancellation.py so that run_external()
# can raise it without importing the graph machinery.  Everything already
# imports it from here.
from .cancellation import GraphCancelled, publish_cancel
from .remote_cache import (
    NodeSubmitted,
    QueueJobFailed,
    collect_executors,
    publish_non_modal,
    publish_retry,
    publish_run_node,
)


# ---------------------------------------------------------------------------
# BoundaryPort: explicit metadata for GroupNode boundary ports.
# Replaces the fragile "node__port" string-splitting convention.
# ---------------------------------------------------------------------------


def _restore_port_lists(node: "Node", nstate: dict) -> None:
    """Re-apply a node's saved ``portlists`` state.

    Must run *before* the ``"inputs"`` loop in ``Graph.__setstate__`` so the
    dynamic children already exist — otherwise they fall through to the
    untyped ``inputs.add(name, None, None, value)`` fallback and lose their
    item type and requiredness.
    """
    for parent, pl_state in (nstate.get("portlists") or {}).items():
        port_list = PortList.from_dict(pl_state)
        if parent not in node.inputs.ports:
            node.inputs.add(
                parent,
                port_type=PortList,
                default=port_list.copy(),
                has_explicit_default=True,
            )
        port = node.inputs.ports[parent]
        owner = (
            getattr(node, "_exposed_input_map", {}).get(parent)
            if isinstance(node, GroupNode)
            else None
        )

        if isinstance(port._value, PortList):
            # Drop the children the freshly constructed node declared before
            # installing the saved labels.  set_port_list diffs against the
            # *current* declaration, so assigning port_list first would leave
            # every superseded child behind.  Guarded on _value because the
            # fallback declaration in `default` is shared by the whole class.
            stale = list(port._value.labels)
            node.inputs.set_port_list(parent, [])
            if owner is not None:
                for label in stale:
                    node._drop_boundary_port(label)

        port.type = PortList
        port._value = port_list
        port.ready = True
        port._has_explicit_default = True

        inner = node.subgraph.nodes.get(owner[0]) if owner is not None else None
        if inner is None:
            node.inputs.set_port_list(parent, list(port_list.labels))
            continue

        # A group's surface list is a mirror, so the ports have to be created
        # on the inner node — which the factory rebuilt with its own declared
        # labels — and only then reflected outwards, where each picks up a
        # BoundaryPort.
        inner.inputs.set_port_list(owner[1], list(port_list.labels))
        node._sync_port_list_boundary(parent)


@dataclass
class BoundaryPort:
    """
    Represents a port on a GroupNode boundary.

    Attributes
    ----------
    group_port_name : str
        The name of the port as exposed on the GroupNode itself
        (e.g. ``"num_steps"`` or ``"Linspace__num_steps"``).
    internal_node_label : str
        The label of the node *inside* the group that this boundary
        port connects to.
    internal_port_name : str
        The name of the port on ``internal_node_label`` that this
        boundary port connects to.
    is_input : bool
        ``True`` if this is an input boundary (external → internal),
        ``False`` if it is an output boundary (internal → external).
    """

    group_port_name: str
    internal_node_label: str
    internal_port_name: str
    is_input: bool

    def encode(self) -> str:
        """Return a stable string encoding that does **not** use ``__``."""
        return f"{self.internal_node_label}:{self.internal_port_name}"

    @classmethod
    def decode(
        cls,
        group_port_name: str,
        encoded: str,
        is_input: bool,
    ) -> "BoundaryPort":
        """Re-create a :class:`BoundaryPort` from :meth:`encode` output."""
        node_label, port_name = encoded.split(":", 1)
        return cls(group_port_name, node_label, port_name, is_input)

    def to_dict(self) -> dict:
        """Return a JSON-serialisable dictionary."""
        return {
            "group_port_name": self.group_port_name,
            "internal_node": self.internal_node_label,
            "internal_port": self.internal_port_name,
            "is_input": self.is_input,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "BoundaryPort":
        """Re-create a :class:`BoundaryPort` from :meth:`to_dict` output."""
        return cls(
            group_port_name=d["group_port_name"],
            internal_node_label=d["internal_node"],
            internal_port_name=d["internal_port"],
            is_input=d["is_input"],
        )


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _should_expose_port(port: Port) -> bool:
    """
    Decide whether a child input port should be exposed on the GroupNode
    boundary as an unconnected, user-facing input port.

    A port is exposed when **both** of the following hold:

    1. **Not connected** — the port has no incoming edge
       (``port._connected is False``).
    2. **Needs a value** — at least one of:

       a. The port has no explicit default (``port._has_explicit_default``
          is ``False``).  Such ports are never ready until the user
          supplies a value; hiding them inside the group would make the
          group impossible to run.
       b. The port has an explicit default *and* its current value
          differs from that default.  This covers the common case of a
          user having pre-set a port to a non-default value before
          grouping — the pre-set value should remain visible and
          editable on the group surface.

    Parameters
    ----------
    port:
        An input :class:`Port` belonging to a child node that is about
        to become part of a :class:`GroupNode`.

    Returns
    -------
    bool
        ``True`` if the port should be exposed on the group boundary.
    """
    # Rule 1: skip connected ports — they are wired inside the group.
    if port._connected:
        return False

    # Rule 2a: no explicit default → port will never be ready on its own.
    if not port._has_explicit_default:
        return True

    # Rule 2b: default exists but value has been changed by the user.
    # Use != rather than `is not` to handle mutable defaults correctly.
    # Fall back to identity comparison for types that do not support ==
    # (e.g. numpy arrays).
    try:
        return port._value != port.default
    except Exception:
        return port._value is not port.default


# ---------------------------------------------------------------------------
# EdgeCollection
# ---------------------------------------------------------------------------


class EdgeCollection:
    """
    Lightweight wrapper around a Python list that stores :class:`Edge`
    objects.

    Provides the full list interface (``len``, iteration, indexing, item
    assignment, deletion, etc.) while also implementing a custom HTML
    representation for Jupyter notebooks and other rich-display
    environments.  The ``_repr_html_`` method renders the contained edges
    as an HTML table, allowing users to view edge metadata
    (``source``, ``sourceHandle``, ``target``, ``targetHandle``) in a
    tabular format.

    This class is used internally by :class:`Graph` to manage edges and is
    deliberately kept minimal to avoid exposing list internals directly.
    """

    def __init__(self):
        self._list = []

    def __len__(self):
        return len(self._list)

    def __iter__(self):
        return iter(self._list)

    def __getitem__(self, index):
        return self._list[index]

    def __setitem__(self, index, value):
        self._list[index] = value

    def __delitem__(self, index):
        del self._list[index]

    def _repr_html_(self):
        return html_table([e.asdict() for e in self._list])

    def append(self, edge: Edge):
        self._list.append(edge)

    def extend(self, edges):
        self._list.extend(edges)

    def remove(self, edge: Edge):
        self._list.remove(edge)

    def pop(self, index=-1):
        return self._list.pop(index)

    def clear(self):
        self._list.clear()

    def __contains__(self, item):
        return item in self._list

    def copy(self):
        new = EdgeCollection()
        new._list = self._list.copy()
        return new


# ---------------------------------------------------------------------------
# NodesDict
# ---------------------------------------------------------------------------


class NodesDict(dict):
    """
    Dictionary subclass that displays nodes as an HTML table.

    .. note::
        Under the *single-residency* model adopted in this implementation,
        every node lives in **exactly one** location: either the top-level
        ``Graph.nodes`` dictionary *or* inside a ``GroupNode.subgraph.nodes``
        dictionary — never both simultaneously.

        The previous ``__getitem__`` override that searched inside subgraphs
        as a fallback has been **removed**; it was a symptom of the old
        dual-residency design and masked lookup bugs.  Code that needs to
        reach into a subgraph should do so explicitly via
        ``group_node.subgraph.nodes[key]``.
    """

    def _repr_html_(self):
        rows = []
        for node in self.values():
            parent_label = None
            if hasattr(node, "parent") and node.parent is not None:
                if isinstance(node.parent, str):
                    parent_label = node.parent
                else:
                    parent_label = getattr(node.parent, "label", None)
            rows.append({"label": node.label, "parent": parent_label})
        return html_table(rows, columns=["label", "parent"])

    # __contains__ and __getitem__ are intentionally the plain dict
    # implementations.  No subgraph fallback is provided.

    def copy(self):
        """Return a shallow copy of the :class:`NodesDict`."""
        new = NodesDict()
        for k, v in self.items():
            new[k] = v
        return new


# ---------------------------------------------------------------------------
# Graph
# ---------------------------------------------------------------------------


class Graph:
    """Container for nodes and edges with grouping capabilities."""

    def __init__(self, label="", force_module_reload=None, db=None, storage_path=None):
        self.label = label
        self.description: str = ""
        self.nodes = NodesDict()  # label -> Node
        self.edges = EdgeCollection()  # list of Edge objects

        # Module reload configuration:
        # - None : use environment variable (backward compatibility)
        # - True : always reload modules when loading nodes
        # - False: never reload modules (use cached imports)
        self.force_module_reload = force_module_reload

        # Database connection for hash-based node storage
        # Automatically passed to nodes during execution
        self._db = db

        # Storage path for HDF5 files (optional, independent from db)
        # Priority when resolving store path:
        # 1. Database's storage_path (if db has it)
        # 2. Graph's storage_path (if set)
        # 3. Global DATA_STORAGE (fallback)
        self._storage_path = storage_path

        # Optional ``callback(label, status)`` invoked on every node state
        # transition during a run.  Installed for the duration of a run by
        # run()/pull()/pull_node(); the GUI uses it to light up the canvas
        # live.  Never persisted — see __getstate__.
        self._status_cb = None

        # Optional ``threading.Event`` a caller can set to stop the run at the
        # next node boundary.  Installed for the duration of a run alongside
        # _status_cb; see _cancellation().  Never persisted either.
        self._cancel = None

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def edges_df(self):
        """Return edges as a :class:`pandas.DataFrame`."""
        try:
            import pandas as pd

            return pd.DataFrame([e.asdict() for e in self.edges])
        except ImportError:
            raise ImportError("pandas is required for edges_df")

    @property
    def nodes_df(self):
        """Return nodes as a :class:`pandas.DataFrame`."""
        try:
            import pandas as pd

            rows = []
            for node in self.nodes.values():
                parent_label = None
                if hasattr(node, "parent") and node.parent is not None:
                    if isinstance(node.parent, str):
                        parent_label = node.parent
                    else:
                        parent_label = getattr(node.parent, "label", None)
                rows.append({"label": node.label, "parent": parent_label})
            return pd.DataFrame(rows)
        except ImportError:
            raise ImportError("pandas is required for nodes_df")

    # ------------------------------------------------------------------
    # Node management
    # ------------------------------------------------------------------

    def add_node(self, node: Node):
        """Add a node to the graph.

        Assigns a unique label if the provided label is already taken by a
        *different* node object.
        """
        if not isinstance(node, Node):
            raise ValueError(f"add_node: node must be of type Node but is {type(node)}")
        original_name = node.label
        counter = 1
        while node.label in self.nodes and self.nodes[node.label] is not node:
            node.label = f"{original_name}_{counter}"
            counter += 1
        self.nodes[node.label] = node
        node._graph = self

    # ------------------------------------------------------------------
    # Edge management
    # ------------------------------------------------------------------

    def add_edge(self, edge: Edge):
        """Add an edge to the graph.

        Validation of node and port existence is only enforced once the
        graph already contains at least one edge (so that GUI-level
        consistency checkers can add a single malformed edge to an empty
        graph and then report the problem themselves).

        If *both* the source and target nodes are missing a
        :class:`ValueError` is raised regardless.
        """
        # Raise immediately when both endpoints are unknown.
        if edge.source not in self.nodes and edge.target not in self.nodes:
            raise ValueError(
                f"Both source node '{edge.source}' and target node "
                f"'{edge.target}' not found"
            )

        # Enforce port validation only when the graph already has edges.
        if len(self.edges) > 0:
            if edge.source in self.nodes:
                src_node = self.nodes[edge.source]
                if (
                    src_node.outputs.ports
                    and edge.sourceHandle not in src_node.outputs
                    and edge.sourceHandle != "self"
                ):
                    raise ValueError(
                        f"Source handle '{edge.sourceHandle}' not in "
                        f"outputs of '{edge.source}'"
                    )
            if edge.target in self.nodes:
                tgt_node = self.nodes[edge.target]
                if tgt_node.inputs.ports and edge.targetHandle not in tgt_node.inputs:
                    raise ValueError(
                        f"Target handle '{edge.targetHandle}' not in "
                        f"inputs of '{edge.target}'"
                    )

        # A PortList declaration is a hidden bookkeeping port — it carries the
        # child labels, not a value — so it can never be an edge target.
        # Checked outside the block above because it must hold for the first
        # edge in a graph too.
        if edge.target in self.nodes:
            tgt_node = self.nodes[edge.target]
            tgt_port = tgt_node.inputs.ports.get(edge.targetHandle)
            if tgt_port is not None and is_port_list_port(tgt_port):
                port_list = get_port_list(tgt_port)
                raise ValueError(
                    f"Cannot connect to '{edge.target}.{edge.targetHandle}': it "
                    f"is a PortList declaration.  Connect one of its dynamic "
                    f"ports instead ({port_list.labels})."
                )

        # Duplicate-edge detection.
        for existing in self.edges:
            if (
                existing.source == edge.source
                and existing.sourceHandle == edge.sourceHandle
                and existing.target == edge.target
                and existing.targetHandle == edge.targetHandle
            ):
                raise ValueError(
                    f"Edge from {edge.source}.{edge.sourceHandle} to "
                    f"{edge.target}.{edge.targetHandle} already exists"
                )

        self.edges.append(edge)

        # Synchronise the target input port with the source output port so
        # that the GUI's ``is_connected`` logic works correctly.
        src_node = self.nodes.get(edge.source)
        tgt_node = self.nodes.get(edge.target)
        if src_node and tgt_node:
            tgt_port = tgt_node.inputs.ports.get(edge.targetHandle)
            if edge.sourceHandle == "self":
                if tgt_port:
                    tgt_port._value = src_node
                    tgt_port.ready = True
                    tgt_port._connected = True
                    tgt_port.connections = [
                        SimpleNamespace(owner=src_node, label=edge.sourceHandle)
                    ]
            else:
                src_port = src_node.outputs.ports.get(edge.sourceHandle)
                if src_port and tgt_port:
                    tgt_port._value = src_port
                    tgt_port.ready = True
                    tgt_port._connected = True
                    tgt_port.connections = [
                        SimpleNamespace(owner=src_node, label=edge.sourceHandle)
                    ]

    # ------------------------------------------------------------------
    # Grouping helpers
    # ------------------------------------------------------------------

    def _should_expose_port(self, port: Port) -> bool:
        """Thin wrapper around the module-level :func:`_should_expose_port`
        so that subclasses or tests can override the logic without patching
        the module."""
        return _should_expose_port(port)

    def _make_group_port_name(
        self,
        preferred_name: str,
        fallback_name: str,
        existing_names: set,
    ) -> str:
        """
        Choose a collision-free port name for a new GroupNode boundary port.

        The strategy is:

        1. Try *preferred_name* (the child port's own label, e.g.
           ``"num_steps"``).
        2. If that collides, try *fallback_name*
           (``"{node_label}__{port_label}"``, e.g.
           ``"Linspace__num_steps"``).
        3. If that also collides, append an incrementing integer suffix to
           *fallback_name* until a free name is found
           (e.g. ``"Linspace__num_steps_2"``).

        Parameters
        ----------
        preferred_name:
            The child port's own label.
        fallback_name:
            ``"{child_node.label}__{child_port.label}"``.
        existing_names:
            The set of group port names already allocated.  **Mutated** by
            this method — the chosen name is added before returning so the
            caller does not need to track it separately.

        Returns
        -------
        str
            A collision-free port name.
        """
        for candidate in (preferred_name, fallback_name):
            if candidate not in existing_names:
                existing_names.add(candidate)
                return candidate
        # Both preferred and fallback collide — append integer suffix.
        counter = 2
        while True:
            candidate = f"{fallback_name}_{counter}"
            if candidate not in existing_names:
                existing_names.add(candidate)
                return candidate
            counter += 1

    # ------------------------------------------------------------------
    # Grouping
    # ------------------------------------------------------------------

    def group_nodes(
        self,
        node_names: list,
        group_name: str = None,
        expose_all_inputs: bool = False,
    ) -> "GroupNode":
        """Group selected nodes into a new :class:`GroupNode`.

        Port-naming rules
        -----------------
        * **Input boundary ports** (both cross-group edges and exposed
          unconnected ports) use the child port's own label as the group
          port name when that label is not already taken on the group.
          If it collides, ``"{child_node.label}__{child_port.label}"`` is
          tried next, and finally an integer suffix is appended.
        * **Output boundary ports** follow the same scheme using the
          internal *source* port label.
        * **Exposed output ports** — the output ports of the
          topologically last child node that are not already wired by a
          cross-group edge are always exposed, even if they have no
          external connections yet.  This lets the user connect
          downstream nodes to the group immediately after grouping.

        Design invariants
        -----------------
        * **Single residency** — each child node is *removed* from the
          top-level ``self.nodes`` dictionary and placed exclusively
          inside ``GroupNode.subgraph.nodes``.
        * **Single edge store** — internal edges are moved to
          ``GroupNode.subgraph.edges``; all other edges remain in
          ``self.edges``.
        * **Explicit boundary metadata** — group boundary ports are
          described by :class:`BoundaryPort` dataclass instances stored
          in ``group_node._input_boundaries`` and
          ``group_node._output_boundaries``.
        * **Deduplication of boundary ports** — if multiple external
          edges originate from the same internal node/port, only one
          boundary output port is created.

        Parameters
        ----------
        node_names:
            Labels of the top-level nodes to include in the group.
        group_name:
            Label for the new :class:`GroupNode`.  Auto-generated if
            ``None``.
        expose_all_inputs:
            When ``False`` (default) only child input ports that need a
            value are exposed — ports with no explicit default, or whose
            value has been changed from the default.  When ``True`` every
            unconnected child input port is exposed, including those still
            at their default value.

        Returns
        -------
        GroupNode
            The newly created group node (already registered in
            ``self.nodes``).
        """
        # ----------------------------------------------------------
        # 0. Pre-collapse any expanded GroupNodes in the selection
        # ----------------------------------------------------------
        for name in list(node_names):
            node = self.nodes.get(name)
            if isinstance(node, GroupNode) and getattr(node, "expanded", False):
                self.collapse(name)

        # ----------------------------------------------------------
        # 1. Normalise and validate the node list  (existing code)
        # ----------------------------------------------------------
        node_names = list(dict.fromkeys(node_names))

        names_set = set(node_names)
        for name in list(node_names):
            node = self.nodes.get(name)
            if isinstance(node, GroupNode):
                names_set -= set(node.subgraph.nodes.keys())
        node_names = [n for n in node_names if n in names_set]

        # Every requested node must exist at the top level.
        for name in node_names:
            if not dict.__contains__(self.nodes, name):
                raise ValueError(f"Node '{name}' not found in top-level graph")

        # Determine and validate the group label.
        if group_name is None:
            group_name = f"group_{'_'.join(sorted(node_names))}"
        if dict.__contains__(self.nodes, group_name):
            raise ValueError(f"Group name '{group_name}' already exists in graph")

        # ----------------------------------------------------------
        # 2. Build the subgraph — remove children from top-level
        # ----------------------------------------------------------
        subgraph = Graph(force_module_reload=self.force_module_reload, db=self._db)
        for name in node_names:
            # Pop from the top-level dict (single residency).
            node = self.nodes.pop(name)
            # Parent is stored as a string label — always consistent.
            node.parent = group_name
            node._graph = subgraph
            # Insert directly to avoid label-collision renaming.
            subgraph.nodes[name] = node

        names_set = set(node_names)  # refresh after filtering

        # ----------------------------------------------------------
        # 3. Classify all current top-level edges
        # ----------------------------------------------------------
        remaining_edges = EdgeCollection()
        internal_edges: list[Edge] = []  # both endpoints inside group
        boundary_edges: list[Edge] = []  # exactly one endpoint inside

        for edge in self.edges:
            src_in = edge.source in names_set
            tgt_in = edge.target in names_set
            if src_in and tgt_in:
                internal_edges.append(edge)
            elif src_in or tgt_in:
                boundary_edges.append(edge)
            else:
                remaining_edges.append(edge)

        # Internal edges belong to the subgraph.
        for edge in internal_edges:
            subgraph.edges.append(edge)

        # ----------------------------------------------------------
        # 4. Create the GroupNode with explicit boundary metadata
        # ----------------------------------------------------------
        group_node = GroupNode(group_name, subgraph)
        group_node._input_boundaries: dict[str, BoundaryPort] = {}
        group_node._output_boundaries: dict[str, BoundaryPort] = {}
        group_node._exposed_input_map: dict[str, tuple] = {}
        group_node._exposed_output_map: dict[str, tuple] = {}

        # Running sets of already-allocated group port names.
        # _make_group_port_name mutates these as names are claimed.
        allocated_input_names: set[str] = set()
        allocated_output_names: set[str] = set()

        # ----------------------------------------------------------
        # 5. Rewire boundary edges (cross-group connections)
        # ----------------------------------------------------------
        # Maps (internal_node_label, internal_port_name) → group_port_name
        # to deduplicate multiple external edges sharing one internal port.
        output_port_map: dict[tuple, str] = {}
        input_port_map: dict[tuple, str] = {}

        # Maps (source_node, source_handle, target_handle) → group_port_name
        # to detect when the same external source fans out to multiple internal
        # ports with the same name — those should share ONE boundary port, with
        # the additional child ports registered in _extra_exposed_input_map.
        source_to_gport: dict[tuple, str] = {}

        # Track which internal ports are already wired via cross-group
        # edges so that steps 6a and 6b do not double-expose them.
        wired_internal_inputs: set[tuple] = set()
        wired_internal_outputs: set[tuple] = set()

        rewired_edges: list[Edge] = []

        for edge in boundary_edges:
            src_in = edge.source in names_set
            if src_in:
                # Output boundary: internal node → external node
                key = (edge.source, edge.sourceHandle)
                if key not in output_port_map:
                    preferred = edge.sourceHandle
                    fallback = f"{edge.source}__{edge.sourceHandle}"
                    gport = self._make_group_port_name(
                        preferred, fallback, allocated_output_names
                    )
                    output_port_map[key] = gport
                    bp = BoundaryPort(
                        gport,
                        edge.source,
                        edge.sourceHandle,
                        is_input=False,
                    )
                    group_node._output_boundaries[gport] = bp
                    group_node.outputs.add(gport)
                    wired_internal_outputs.add(key)
                gport = output_port_map[key]
                rewired_edges.append(
                    Edge(
                        group_name,
                        gport,
                        edge.target,
                        edge.targetHandle,
                    )
                )
            else:
                # Input boundary: external node → internal node
                key = (edge.target, edge.targetHandle)

                # Check if the same external source already owns a boundary
                # port whose preferred name matches this edge's target port name.
                # If so, merge: register the extra child in _extra_exposed_input_map
                # rather than creating a redundant boundary port.
                source_key = (edge.source, edge.sourceHandle, edge.targetHandle)
                if source_key in source_to_gport:
                    existing_gport = source_to_gport[source_key]
                    group_node._extra_exposed_input_map.setdefault(
                        existing_gport, []
                    ).append((edge.target, edge.targetHandle))
                    wired_internal_inputs.add(key)
                    # The rewired edge (source → group.existing_gport) was
                    # already appended for the first occurrence — skip it.
                    continue

                if key not in input_port_map:
                    preferred = edge.targetHandle
                    fallback = f"{edge.target}__{edge.targetHandle}"
                    gport = self._make_group_port_name(
                        preferred, fallback, allocated_input_names
                    )
                    input_port_map[key] = gport
                    source_to_gport[source_key] = gport
                    bp = BoundaryPort(
                        gport,
                        edge.target,
                        edge.targetHandle,
                        is_input=True,
                    )
                    group_node._input_boundaries[gport] = bp
                    _child_node = subgraph.nodes.get(edge.target)
                    _child_port = (
                        _child_node.inputs.ports.get(edge.targetHandle)
                        if _child_node is not None
                        else None
                    )
                    if _child_port is not None:
                        group_node.inputs.add(
                            gport,
                            port_type=_child_port.type,
                            default=_child_port.default,
                            value=_child_port._value,
                            has_explicit_default=_child_port._has_explicit_default,
                        )
                    else:
                        group_node.inputs.add(gport)
                    wired_internal_inputs.add(key)
                gport = input_port_map[key]
                rewired_edges.append(
                    Edge(
                        edge.source,
                        edge.sourceHandle,
                        group_name,
                        gport,
                    )
                )

        # ----------------------------------------------------------
        # 6a. Expose unconnected child input ports that need values
        # ----------------------------------------------------------
        for child_name, child_node in subgraph.nodes.items():
            for port_name, port in child_node.inputs.ports.items():
                # Skip ports already wired via a cross-group edge.
                if (child_name, port_name) in wired_internal_inputs:
                    continue
                if expose_all_inputs:
                    if port._connected:
                        continue
                elif not self._should_expose_port(port):
                    continue

                preferred = port_name
                fallback = f"{child_name}__{port_name}"
                gport = self._make_group_port_name(
                    preferred, fallback, allocated_input_names
                )

                # Copy port metadata so the group port mirrors the child.
                group_node.inputs.add(
                    gport,
                    port_type=port.type,
                    default=port.default,
                    value=port._value,
                    has_explicit_default=port._has_explicit_default,
                )
                group_node.inputs.ports[gport].ready = port.ready

                bp = BoundaryPort(gport, child_name, port_name, is_input=True)
                group_node._input_boundaries[gport] = bp
                group_node._exposed_input_map[gport] = (child_name, port_name)

        # ----------------------------------------------------------
        # 6b. Expose output ports of the topologically last child node
        # ----------------------------------------------------------
        # Determine topological order within the subgraph to identify
        # the terminal (sink) node reliably.
        try:
            subgraph_order = subgraph.topological_sort()
            last_child = subgraph_order[-1] if subgraph_order else None
        except ValueError:
            # Cyclic subgraph — fall back to insertion order.
            last_child = list(subgraph.nodes.values())[-1] if subgraph.nodes else None

        if last_child is not None:
            for port_name, port in last_child.outputs.ports.items():
                # Skip the implicit "self" port and already-wired ports.
                if port_name == "self":
                    continue
                key = (last_child.label, port_name)
                if key in wired_internal_outputs:
                    continue

                preferred = port_name
                fallback = f"{last_child.label}__{port_name}"
                gport = self._make_group_port_name(
                    preferred, fallback, allocated_output_names
                )

                # Copy port metadata so the group port mirrors the child.
                group_node.outputs.add(
                    gport,
                    port_type=port.type,
                    default=port.default,
                    value=port._value,
                    has_explicit_default=port._has_explicit_default,
                )
                group_node.outputs.ports[gport].ready = port.ready

                bp = BoundaryPort(
                    gport,
                    last_child.label,
                    port_name,
                    is_input=False,
                )
                group_node._output_boundaries[gport] = bp
                group_node._exposed_output_map[gport] = (last_child.label, port_name)

        # ----------------------------------------------------------
        # 7. Rebuild self.edges cleanly (no duplicates possible)
        # ----------------------------------------------------------
        self.edges = remaining_edges
        for edge in rewired_edges:
            self.edges.append(edge)

        # ----------------------------------------------------------
        # 8. Register the GroupNode in the top-level graph
        # ----------------------------------------------------------
        self.nodes[group_name] = group_node
        group_node._graph = self
        group_node.parent = None

        return group_node

    # ------------------------------------------------------------------
    # Exposed-port forwarding
    # ------------------------------------------------------------------

    @staticmethod
    def _sync_exposed_inputs(group_node: "GroupNode") -> None:
        """
        Forward the current value of each exposed group input port to the
        corresponding child node input port inside the subgraph.

        Called immediately before the subgraph is executed so that any
        value the user set on the group surface is visible to child nodes
        at runtime.

        Parameters
        ----------
        group_node:
            The :class:`GroupNode` whose exposed inputs should be synced.
        """

        def _forward_port_value(group_port, child_node, child_port_name):
            """Copy group surface value + source hash into one child port."""
            child_port = child_node.inputs.ports.get(child_port_name)
            if child_port is None:
                return
            child_port._value = group_port._value
            child_port.ready = group_port.ready
            _src_hash = None
            _src_node = None
            if (
                group_port.connected
                and hasattr(group_port, "connections")
                and group_port.connections
            ):
                try:
                    import aiflow.database as _pyd

                    conn = group_port.connections[0]
                    _src_hash = _pyd.get_hash(conn.owner) + "@" + conn.label
                    _src_node = conn.owner
                except Exception:
                    pass
            elif getattr(group_port, "_source_hash", None):
                _src_hash = group_port._source_hash
                _src_node = getattr(group_port, "_source_node", None)
            if _src_hash:
                child_port._source_hash = _src_hash
            if _src_node is not None:
                child_port._source_node = _src_node

        exposed_map = getattr(group_node, "_exposed_input_map", {})
        for gport_name, (child_label, child_port_name) in exposed_map.items():
            group_port = group_node.inputs.ports.get(gport_name)
            if group_port is None:
                continue
            child_node = group_node.subgraph.nodes.get(child_label)
            if child_node is None:
                continue
            if is_port_list_port(group_port):
                # A declaration carries labels, not a value.  Forwarding it
                # would make both sides share one labels list, so the next
                # add/remove on either side would silently corrupt the other.
                continue
            # Only forward when the group port holds a usable value.
            if group_port.ready or group_port._has_explicit_default:
                _forward_port_value(group_port, child_node, child_port_name)

        # Also flush extra child ports that share the same alias
        # (populated when the same @group_node parameter feeds multiple children).
        extra_map = getattr(group_node, "_extra_exposed_input_map", {})
        for gport_name, extras in extra_map.items():
            group_port = group_node.inputs.ports.get(gport_name)
            if group_port is None:
                continue
            if is_port_list_port(group_port):
                continue
            if not (group_port.ready or group_port._has_explicit_default):
                continue
            for child_label, child_port_name in extras:
                child_node = group_node.subgraph.nodes.get(child_label)
                if child_node is None:
                    continue
                _forward_port_value(group_port, child_node, child_port_name)

    @staticmethod
    def _sync_exposed_outputs(group_node: "GroupNode") -> None:
        """
        Copy the current value of each exposed child output port back to
        the corresponding group output port after the subgraph has been
        executed.

        This ensures that downstream nodes connected to the group's
        exposed output ports see up-to-date values after every run.

        Parameters
        ----------
        group_node:
            The :class:`GroupNode` whose exposed outputs should be synced.
        """
        exposed_map = getattr(group_node, "_exposed_output_map", {})
        for gport_name, (child_label, child_port_name) in exposed_map.items():
            group_port = group_node.outputs.ports.get(gport_name)
            if group_port is None:
                continue
            child_node = group_node.subgraph.nodes.get(child_label)
            if child_node is None:
                continue
            child_port = child_node.outputs.ports.get(child_port_name)
            if child_port is None:
                continue
            group_port._value = child_port._value
            group_port.ready = child_port.ready

    # ------------------------------------------------------------------
    # Legacy repair
    # ------------------------------------------------------------------

    def _ensure_single_residency(self) -> None:
        """
        Repair a graph that was loaded by the *old* dual-residency code.

        The old ``__setstate__`` inserted every child node into the
        top-level ``self.nodes`` dict in addition to its parent's
        subgraph.  This method detects that situation and removes the
        duplicate top-level entries, restoring the single-residency
        invariant that the new grouping code requires.

        It also ensures that every :class:`GroupNode` in the graph has
        the ``_input_boundaries`` and ``_output_boundaries`` attributes
        expected by :meth:`ungroup_node`; if they are absent it calls
        :meth:`migrate_group_node` automatically.

        This method is idempotent: calling it on an already-clean graph
        is safe.
        """
        # Remove children that leaked into the top-level dict (old dual-residency
        # bug).  Only remove a top-level entry when it is the *same object* as
        # the subgraph child — a label match alone is not sufficient because a
        # top-level GroupNode may have an internal child with the same name (e.g.
        # a GroupNode named "formation_energies" whose subgraph contains a node
        # also named "formation_energies").
        for node in list(self.nodes.values()):
            if not isinstance(node, GroupNode):
                continue
            for child_label, child_node in node.subgraph.nodes.items():
                top_node = dict.get(self.nodes, child_label)
                if top_node is child_node:
                    dict.__delitem__(self.nodes, child_label)

        # Ensure boundary metadata exists on every GroupNode.
        for node in self.nodes.values():
            if isinstance(node, GroupNode):
                if not hasattr(node, "_input_boundaries") or not hasattr(
                    node, "_output_boundaries"
                ):
                    try:
                        self.migrate_group_node(node.label)
                    except ValueError:
                        # Migration failed (non-standard handles); attach
                        # empty dicts so downstream code does not crash.
                        if not hasattr(node, "_input_boundaries"):
                            node._input_boundaries = {}
                        if not hasattr(node, "_output_boundaries"):
                            node._output_boundaries = {}
                # Ensure the newer maps exist even on already-migrated nodes
                # that were saved before these attributes were introduced.
                if not hasattr(node, "_exposed_input_map"):
                    node._exposed_input_map = {}
                if not hasattr(node, "_exposed_output_map"):
                    node._exposed_output_map = {}

    def migrate_group_node(self, group_name: str) -> None:
        """
        Migrate a :class:`GroupNode` created by the *legacy* code
        (which used ``"node__port"`` port names) to the new
        :class:`BoundaryPort` metadata system.

        Call this method before calling :meth:`ungroup_node` on groups
        that were created or loaded from files produced by an older
        version of this library.

        This method is also called automatically by
        :meth:`_ensure_single_residency` when a ``GroupNode`` is found
        to be missing its boundary metadata.

        .. note::
            This migration only handles edges that cross the group
            boundary.  Exposed unconnected ports (added by the new
            :meth:`group_nodes` logic) will not be present in legacy
            files and therefore cannot be migrated automatically.
            Re-grouping the nodes will recreate them correctly.

        Parameters
        ----------
        group_name:
            Label of the legacy :class:`GroupNode` to upgrade.

        Raises
        ------
        ValueError
            If ``group_name`` is not a :class:`GroupNode`, or if a
            boundary handle does not conform to the ``"node__port"``
            format expected from the old code.
        """
        if not dict.__contains__(self.nodes, group_name):
            raise ValueError(f"Group node '{group_name}' not found")
        group_node = dict.__getitem__(self.nodes, group_name)
        if not isinstance(group_node, GroupNode):
            raise ValueError(f"'{group_name}' is not a GroupNode")

        # Already migrated — nothing to do.
        if hasattr(group_node, "_input_boundaries") and hasattr(
            group_node, "_output_boundaries"
        ):
            return

        input_boundaries: dict[str, BoundaryPort] = {}
        output_boundaries: dict[str, BoundaryPort] = {}

        for edge in self.edges:
            if edge.source == group_name:
                handle = edge.sourceHandle
                if "__" not in handle:
                    raise ValueError(
                        f"Cannot migrate '{group_name}': output handle "
                        f"'{handle}' does not follow the 'node__port' "
                        "format produced by the old grouping code."
                    )
                internal_node, internal_port = handle.split("__", 1)
                output_boundaries[handle] = BoundaryPort(
                    handle, internal_node, internal_port, is_input=False
                )
            elif edge.target == group_name:
                handle = edge.targetHandle
                if "__" not in handle:
                    raise ValueError(
                        f"Cannot migrate '{group_name}': input handle "
                        f"'{handle}' does not follow the 'node__port' "
                        "format produced by the old grouping code."
                    )
                internal_node, internal_port = handle.split("__", 1)
                input_boundaries[handle] = BoundaryPort(
                    handle, internal_node, internal_port, is_input=True
                )

        group_node._input_boundaries = input_boundaries
        group_node._output_boundaries = output_boundaries
        group_node._exposed_input_map = {}
        group_node._exposed_output_map = {}

    # ------------------------------------------------------------------
    # Ungrouping
    # ------------------------------------------------------------------

    def ungroup_node(self, group_name: str) -> list:
        """
        Ungroup a :class:`GroupNode`, restoring its children to the
        top-level graph.

        This method transparently handles graphs that were loaded from
        files produced by the *old* dual-residency code: it calls
        :meth:`_ensure_single_residency` before doing anything else,
        which removes any duplicate top-level entries and ensures
        boundary metadata is present.

        Design invariants (after migration)
        ------------------------------------
        * Uses :class:`BoundaryPort` metadata for rewiring — no string
          splitting on ``__``.
        * Does **not** require the group to be collapsed first.
        * Each child node ends up exclusively in the top-level graph
          (single residency is preserved).
        * The edge list is rebuilt atomically — no partial states.
        * Exposed unconnected input ports have their group-surface values
          flushed back to the child ports before the group is dissolved.
        * Exposed output ports have their child values synced back to the
          group ports before dissolution so no computed data is lost.

        Parameters
        ----------
        group_name:
            Label of the :class:`GroupNode` to dissolve.

        Returns
        -------
        list[str]
            Labels of the nodes that were restored to the top-level graph.

        Raises
        ------
        ValueError
            If ``group_name`` does not refer to a :class:`GroupNode`, or
            if the group's boundary metadata is missing or corrupt after
            migration.
        """
        # ----------------------------------------------------------
        # 0. Transparently repair legacy dual-residency state
        # ----------------------------------------------------------
        self._ensure_single_residency()

        # ----------------------------------------------------------
        # 1. Validate
        # ----------------------------------------------------------
        if not dict.__contains__(self.nodes, group_name):
            raise ValueError(f"Group node '{group_name}' not found in top-level graph")
        group_node = dict.__getitem__(self.nodes, group_name)
        if not isinstance(group_node, GroupNode):
            raise ValueError(f"Node '{group_name}' is not a GroupNode")

        if not hasattr(group_node, "_input_boundaries") or not hasattr(
            group_node, "_output_boundaries"
        ):
            raise ValueError(
                f"GroupNode '{group_name}' is missing boundary metadata "
                "even after attempted migration. "
                "Inspect the group's edges manually."
            )

        # ----------------------------------------------------------
        # 2. Flush exposed values before dissolving the group
        # ----------------------------------------------------------
        # Input: forward any user-set group-surface values to child ports
        #        so they are not lost when the group node is removed.
        # Output: sync computed child output values back to group ports
        #         so any downstream state is preserved.
        self._sync_exposed_inputs(group_node)
        self._sync_exposed_outputs(group_node)

        # ----------------------------------------------------------
        # 3. Partition current top-level edges
        # ----------------------------------------------------------
        edges_to_group: list[Edge] = []
        unrelated_edges: list[Edge] = []

        for edge in self.edges:
            if edge.source == group_name or edge.target == group_name:
                edges_to_group.append(edge)
            else:
                unrelated_edges.append(edge)

        # ----------------------------------------------------------
        # 4. Rewire edges that referenced the GroupNode
        # ----------------------------------------------------------
        rewired: list[Edge] = []
        for edge in edges_to_group:
            if edge.source == group_name:
                # ── "self" output edges ────────────────────────────────
                # A "self" sourceHandle means the GroupNode itself was
                # passed as a Node object to a downstream node.
                # After ungrouping the downstream port should reference
                # the topologically-last child node directly.
                if edge.sourceHandle == "self":
                    # Identify the sink node of the subgraph (last in
                    # topological order) — that is the node the
                    # downstream consumer was actually interested in.
                    try:
                        subgraph_order = group_node.subgraph.topological_sort()
                        sink_node = subgraph_order[-1] if subgraph_order else None
                    except ValueError:
                        nodes_list = list(group_node.subgraph.nodes.values())
                        sink_node = nodes_list[-1] if nodes_list else None

                    if sink_node is not None:
                        rewired.append(
                            Edge(
                                sink_node.label,
                                "self",
                                edge.target,
                                edge.targetHandle,
                            )
                        )
                    # else: no child nodes — drop the edge silently
                    continue

                bp = group_node._output_boundaries.get(edge.sourceHandle)
                if bp is None:
                    raise ValueError(
                        f"No output boundary metadata for port "
                        f"'{edge.sourceHandle}' on group '{group_name}'. "
                        "The group's boundary metadata may be incomplete."
                    )
                rewired.append(
                    Edge(
                        bp.internal_node_label,
                        bp.internal_port_name,
                        edge.target,
                        edge.targetHandle,
                    )
                )
            else:  # edge.target == group_name
                bp = group_node._input_boundaries.get(edge.targetHandle)
                if bp is None:
                    # Reserved ports (executor, store, debug) may have been
                    # added to the GroupNode after grouping via toggle_reserved_port.
                    # They have no inner boundary target, so there is nowhere to
                    # rewire the edge on ungroup — drop it silently.
                    from .node import RESERVED_PORTS as _RESERVED

                    if edge.targetHandle in _RESERVED:
                        continue
                    raise ValueError(
                        f"No input boundary metadata for port "
                        f"'{edge.targetHandle}' on group '{group_name}'. "
                        "The group's boundary metadata may be incomplete."
                    )
                rewired.append(
                    Edge(
                        edge.source,
                        edge.sourceHandle,
                        bp.internal_node_label,
                        bp.internal_port_name,
                    )
                )
                # Also wire to extra child ports sharing the same alias
                # (same @group_node parameter forwarded to multiple children).
                for extra_child_label, extra_child_port_name in getattr(
                    group_node, "_extra_exposed_input_map", {}
                ).get(edge.targetHandle, []):
                    rewired.append(
                        Edge(
                            edge.source,
                            edge.sourceHandle,
                            extra_child_label,
                            extra_child_port_name,
                        )
                    )

        # ----------------------------------------------------------
        # 5. Restore child nodes to top-level (single residency
        #    guaranteed by _ensure_single_residency — no collision)
        # ----------------------------------------------------------
        restored_labels: list[str] = []
        for label, child_node in group_node.subgraph.nodes.items():
            child_node.parent = None
            child_node._graph = self
            self.nodes[label] = child_node
            restored_labels.append(label)

        # ----------------------------------------------------------
        # 5b. Fix up target port values for rewired "self" edges
        # ----------------------------------------------------------
        for edge in rewired:
            if edge.sourceHandle == "self":
                src_node = self.nodes.get(edge.source)
                tgt_node = self.nodes.get(edge.target)
                if src_node is not None and tgt_node is not None:
                    tgt_port = tgt_node.inputs.ports.get(edge.targetHandle)
                    if tgt_port is not None:
                        tgt_port._value = src_node
                        tgt_port.ready = True
                        tgt_port._connected = True
                        tgt_port.connections = [
                            SimpleNamespace(owner=src_node, label=edge.sourceHandle)
                        ]

        # ----------------------------------------------------------
        # 6. Restore internal edges from the subgraph
        # ----------------------------------------------------------
        internal_edges = list(group_node.subgraph.edges)

        # ----------------------------------------------------------
        # 7. Rebuild self.edges atomically
        # ----------------------------------------------------------
        new_edges = EdgeCollection()
        for e in unrelated_edges:
            new_edges.append(e)
        for e in rewired:
            new_edges.append(e)
        for e in internal_edges:
            new_edges.append(e)
        self.edges = new_edges

        # ----------------------------------------------------------
        # 8. Remove the GroupNode
        # ----------------------------------------------------------
        del self.nodes[group_name]

        return restored_labels

    # ------------------------------------------------------------------
    # Edge / Node deletion
    # ------------------------------------------------------------------

    def delete_edge(
        self,
        source: str,
        sourceHandle: str,
        target: str,
        targetHandle: str,
    ):
        """Delete a specific edge and clean up any now-unused group ports
        — both the port object and its :class:`BoundaryPort` metadata
        entry."""
        for i, edge in enumerate(self.edges):
            if (
                edge.source == source
                and edge.sourceHandle == sourceHandle
                and edge.target == target
                and edge.targetHandle == targetHandle
            ):
                removed = self.edges.pop(i)

                # GroupNode ports define the group's interface and must NOT be
                # removed just because the last downstream/upstream edge was
                # disconnected.  Port removal only happens when the GroupNode
                # itself is deleted (delete_node) or explicitly ungrouped.

                # Reset the target input port to its default value.
                tgt_node = self.nodes.get(removed.target)
                if tgt_node and removed.targetHandle in tgt_node.inputs.ports:
                    tgt_port = tgt_node.inputs.ports[removed.targetHandle]
                    tgt_port.reset()
                    if tgt_port._has_explicit_default:
                        tgt_port.ready = True
                    tgt_port._connected = False

                return

        raise ValueError(
            f"Edge from {source}.{sourceHandle} to {target}.{targetHandle} not found"
        )

    def delete_node(self, node_name: str):
        """Delete a node and all its connected edges.

        * Nodes that belong to a :class:`GroupNode` cannot be deleted
          individually (ungroup first).
        * Deleting a :class:`GroupNode` also removes all its child nodes
          and any edges referencing them.
        """
        if node_name not in self.nodes:
            raise ValueError(f"Node '{node_name}' not found")
        node = self.nodes[node_name]

        # Prevent individual deletion of grouped children.
        if hasattr(node, "parent") and isinstance(node.parent, GroupNode):
            raise ValueError(
                f"Node '{node_name}' is part of a group and cannot be "
                "deleted individually"
            )

        if isinstance(node, GroupNode):
            child_labels = list(node.subgraph.nodes.keys())
            labels_to_remove = set(child_labels) | {node_name}

            # Remove all edges that touch the group or its children.
            surviving = EdgeCollection()
            for e in self.edges:
                if (
                    e.source not in labels_to_remove
                    and e.target not in labels_to_remove
                ):
                    surviving.append(e)
            self.edges = surviving

            # Remove children from the top-level dict (guard for safety).
            for child_label in child_labels:
                if dict.__contains__(self.nodes, child_label):
                    del self.nodes[child_label]

            del self.nodes[node_name]
            return

        # Regular node: delete connected edges first, then the node.
        to_delete = [
            e for e in self.edges if e.source == node_name or e.target == node_name
        ]
        for e in to_delete:
            self.delete_edge(e.source, e.sourceHandle, e.target, e.targetHandle)
        del self.nodes[node_name]

    def delete_port(self, node_name: str, port_name: str, is_input: bool):
        """Delete a port from a node and all edges that use it."""
        if node_name not in self.nodes:
            raise ValueError(f"Node '{node_name}' not found")
        node = self.nodes[node_name]
        edges_to_remove = []
        if is_input:
            if port_name not in node.inputs.ports:
                raise ValueError(
                    f"Input port '{port_name}' not found on node '{node_name}'"
                )
            for edge in self.edges:
                if edge.target == node_name and edge.targetHandle == port_name:
                    edges_to_remove.append(edge)
        else:
            if port_name not in node.outputs.ports:
                raise ValueError(
                    f"Output port '{port_name}' not found on node '{node_name}'"
                )
            for edge in self.edges:
                if edge.source == node_name and edge.sourceHandle == port_name:
                    edges_to_remove.append(edge)
        for edge in edges_to_remove:
            self.delete_edge(
                edge.source,
                edge.sourceHandle,
                edge.target,
                edge.targetHandle,
            )
        if is_input:
            del node.inputs.ports[port_name]
        else:
            del node.outputs.ports[port_name]

    # ------------------------------------------------------------------
    #  Dynamic (PortList) ports
    # ------------------------------------------------------------------

    def add_port_list_port(
        self, node_name: str, parent: str, label: str | None = None
    ) -> str:
        """Append a dynamic port to *parent* on *node_name*; return its label."""
        if node_name not in self.nodes:
            raise ValueError(f"Node '{node_name}' not found")
        node = self.nodes[node_name]
        owner = self._port_list_owner(node, parent)
        if owner is not None:
            # A group's surface PortList is a mirror of an inner node's, so the
            # port has to be created inside and reflected outwards; adding it
            # to the surface alone would give it no BoundaryPort and no effect
            # on execution.
            inner_node, inner_parent = owner
            if label is None:
                # Named after the surface declaration the user clicked, not the
                # inner port it happens to be wired to, and checked against both
                # collections so the mirrored name is free on either side.
                surface_list = get_port_list(node.inputs.ports[parent])
                label = surface_list.next_label(
                    node.inputs.reserved_names() | inner_node.inputs.reserved_names(),
                    parent,
                )
            added = inner_node.inputs.add_port_list_port(inner_parent, label)
            node._sync_port_list_boundary(parent)
            return added
        return node.inputs.add_port_list_port(parent, label)

    @staticmethod
    def _port_list_owner(node, parent: str):
        """The ``(node, port_name)`` a group's PortList surface port mirrors.

        ``None`` when *node* owns *parent* itself, which is the ordinary case.
        """
        if not isinstance(node, GroupNode):
            return None
        owner = getattr(node, "_exposed_input_map", {}).get(parent)
        if owner is None:
            return None
        inner_node = node.subgraph.nodes.get(owner[0])
        if inner_node is None or owner[1] not in inner_node.inputs.ports:
            return None
        return inner_node, owner[1]

    def remove_port_list_port(self, node_name: str, label: str) -> None:
        """Remove dynamic port *label*, its edges, and its PortList entry.

        Goes through :meth:`delete_port` so that edges are cleaned up; doing
        the two halves separately is how the port dict and the PortList label
        list drift apart.
        """
        if node_name not in self.nodes:
            raise ValueError(f"Node '{node_name}' not found")
        node = self.nodes[node_name]
        port = node.inputs.ports.get(label)
        if port is None:
            raise ValueError(f"Input port '{label}' not found on node '{node_name}'")
        parent = getattr(port, "_portlist_parent", None)
        if parent is None:
            raise ValueError(
                f"Input port '{node_name}.{label}' is not a dynamic PortList port"
            )
        owner = self._port_list_owner(node, parent)
        # Read before delete_port: the surface port and its boundary record are
        # what map the outer label back to the inner one.
        inner_label = getattr(node, "_exposed_input_map", {}).get(label, (None, label))[
            1
        ]
        self.delete_port(node_name, label, is_input=True)
        # delete_port already removed the Port; drop the label and re-order.
        port_list = get_port_list(node.inputs.ports[parent])
        if port_list is not None and label in port_list.labels:
            port_list.labels.remove(label)
        node.inputs._reorder_port_list(parent)
        if owner is not None:
            # Mirror onto the inner node, otherwise the group keeps forwarding
            # an input the surface no longer shows.
            inner_node, inner_parent = owner
            node._drop_boundary_port(label)
            inner_node.inputs.remove_port_list_port(inner_parent, inner_label)
            for edge in list(node.subgraph.edges):
                if edge.target == inner_node.label and edge.targetHandle == inner_label:
                    node.subgraph.edges.remove(edge)
            node._sync_port_list_boundary(parent)

    def rename_port(
        self, node_name: str, old: str, new: str, is_input: bool = True
    ) -> None:
        """Rename an input port, rewriting every edge that references it.

        A missed edge rewrite leaves a dangling handle, which makes the GUI's
        consistency check fail and stops the canvas updating — so edges in this
        graph *and* in any subgraph are rewritten here.
        """
        if not is_input:
            raise NotImplementedError("Only input ports can be renamed")
        if node_name not in self.nodes:
            raise ValueError(f"Node '{node_name}' not found")
        node = self.nodes[node_name]
        if old not in node.inputs.ports:
            raise ValueError(f"Input port '{old}' not found on node '{node_name}'")
        if new == old:
            return

        port = node.inputs.ports[old]
        parent = getattr(port, "_portlist_parent", None)
        owner = self._port_list_owner(node, parent) if parent else None
        if owner is not None:
            # Rename inside first: the surface port is rebuilt from the inner
            # labels, so renaming only the surface would be undone on the next
            # resync.
            inner_node, inner_parent = owner
            inner_old = node._exposed_input_map.get(old, (None, old))[1]
            inner_node.inputs.rename_port_list_port(inner_parent, inner_old, new)
            for edge in node.subgraph.edges:
                if edge.target == inner_node.label and edge.targetHandle == inner_old:
                    edge.targetHandle = new
            # The surface port is rebuilt from the inner one, which never saw
            # the value: a group's inputs are only forwarded inwards at run
            # time, so without carrying it across a rename would blank it.
            held_value = port._value
            held_ready = port.ready
            node._drop_boundary_port(old)
            node._sync_port_list_boundary(parent)
            renamed = node.inputs.ports.get(new)
            if renamed is not None and held_ready and not renamed.ready:
                renamed._value = held_value
                renamed.ready = True
        elif parent is not None:
            node.inputs.rename_port_list_port(parent, old, new)
        else:
            node.inputs._validate_new_port_name(new, node_name)
            renamed = node.inputs.ports.pop(old)
            renamed.label = new
            node.inputs.ports[new] = renamed

        for edge in self.edges:
            if edge.target == node_name and edge.targetHandle == old:
                edge.targetHandle = new

        # A group's surface port and its owning subgraph both record handles.
        for top_node in self.nodes.values():
            if not isinstance(top_node, GroupNode):
                continue
            for edge in top_node.subgraph.edges:
                if edge.target == node_name and edge.targetHandle == old:
                    edge.targetHandle = new
            for gport, (child_lbl, child_port) in list(
                getattr(top_node, "_exposed_input_map", {}).items()
            ):
                if child_lbl == node_name and child_port == old:
                    top_node._exposed_input_map[gport] = (child_lbl, new)
            for bp in getattr(top_node, "_input_boundaries", {}).values():
                if bp.internal_node_label == node_name and bp.internal_port_name == old:
                    bp.internal_port_name = new

    # Convenience aliases
    def remove_node(self, node_label: str):
        """Remove a node from the graph (alias for :meth:`delete_node`)."""
        self.delete_node(node_label)

    def remove_edge(self, edge: Edge):
        """Remove an edge from the graph (alias for :meth:`delete_edge`)."""
        self.delete_edge(
            edge.source,
            edge.sourceHandle,
            edge.target,
            edge.targetHandle,
        )

    # ------------------------------------------------------------------
    # Expand / Collapse
    # ------------------------------------------------------------------

    def expand(self, group_label: str):
        """Expand a :class:`GroupNode`."""
        expand_node(self, group_label)

    def collapse(self, group_label: str):
        """Collapse a :class:`GroupNode`."""
        collapse_node(self, group_label)

    # ------------------------------------------------------------------
    # Rename
    # ------------------------------------------------------------------

    def rename_node(self, old_label: str, new_label: str):
        """Rename a node in the graph.

        Updates the node's label, the internal nodes dictionary, all
        edges that reference the old label, all parent references, and —
        when the renamed node is a :class:`GroupNode` — the
        :class:`BoundaryPort` metadata, ``_exposed_input_map``, and
        ``_exposed_output_map`` that record internal node labels.
        """
        if old_label not in self.nodes:
            raise ValueError(f"Node '{old_label}' not found")
        if new_label in self.nodes:
            raise ValueError(f"Node '{new_label}' already exists")

        node = self.nodes.pop(old_label)
        node.label = new_label
        self.nodes[new_label] = node

        # Rewrite edge endpoints.
        for edge in self.edges:
            if edge.source == old_label:
                edge.source = new_label
            if edge.target == old_label:
                edge.target = new_label

        # Rewrite parent references stored as strings.
        for n in self.nodes.values():
            if hasattr(n, "parent") and isinstance(n.parent, str):
                if n.parent == old_label:
                    n.parent = new_label

        # If the renamed node is a GroupNode, update child parent refs.
        if isinstance(node, GroupNode):
            for child in node.subgraph.nodes.values():
                if isinstance(child.parent, str) and child.parent == old_label:
                    child.parent = new_label

        # If an *internal* node is being renamed (it lives inside a
        # GroupNode subgraph), update BoundaryPort metadata and the
        # exposed maps on the owning group.
        for top_node in self.nodes.values():
            if not isinstance(top_node, GroupNode):
                continue
            for bp in getattr(top_node, "_input_boundaries", {}).values():
                if bp.internal_node_label == old_label:
                    bp.internal_node_label = new_label
            for bp in getattr(top_node, "_output_boundaries", {}).values():
                if bp.internal_node_label == old_label:
                    bp.internal_node_label = new_label
            # Update _exposed_input_map tuples.
            for gport, (child_lbl, child_port) in list(
                getattr(top_node, "_exposed_input_map", {}).items()
            ):
                if child_lbl == old_label:
                    top_node._exposed_input_map[gport] = (new_label, child_port)
            # Update _exposed_output_map tuples.
            for gport, (child_lbl, child_port) in list(
                getattr(top_node, "_exposed_output_map", {}).items()
            ):
                if child_lbl == old_label:
                    top_node._exposed_output_map[gport] = (new_label, child_port)

    # ------------------------------------------------------------------
    # Copy
    # ------------------------------------------------------------------

    def copy(self):
        new_graph = Graph(force_module_reload=self.force_module_reload, db=self._db)
        new_graph.label = self.label
        new_graph.edges = self.edges.copy()
        new_graph.nodes = self.nodes.copy()
        return new_graph

    # ------------------------------------------------------------------
    # Input helpers
    # ------------------------------------------------------------------

    # ---------------------------------------------------------------------------
    # Helpers for bidirectional group ↔ child port synchronisation
    # ---------------------------------------------------------------------------

    def _find_exposed_group_port(
        self,
        child_label: str,
        child_port_name: str,
    ) -> tuple["GroupNode | None", "str | None"]:
        """
        Search the top-level graph for a :class:`GroupNode` that exposes
        ``child_label.child_port_name`` as one of its boundary input ports
        (i.e. an entry in ``_exposed_input_map``).

        Parameters
        ----------
        child_label:
            Label of the child node whose port was changed.
        child_port_name:
            Name of the input port on the child node.

        Returns
        -------
        (group_node, group_port_name)
            The matching :class:`GroupNode` and the name of the group-level
            port, or ``(None, None)`` if no match is found.
        """
        for node in self.nodes.values():
            if not isinstance(node, GroupNode):
                continue
            for gport, (clabel, cport) in getattr(
                node, "_exposed_input_map", {}
            ).items():
                if clabel == child_label and cport == child_port_name:
                    return node, gport
        return None, None

    def _find_exposed_child_port(
        self,
        group_label: str,
        group_port_name: str,
    ) -> tuple["Node | None", "str | None"]:
        """
        Given a group input port name, return the child node and port that
        the group port maps to via ``_exposed_input_map``.

        Parameters
        ----------
        group_label:
            Label of the :class:`GroupNode`.
        group_port_name:
            Name of the input port on the :class:`GroupNode`.

        Returns
        -------
        (child_node, child_port_name)
            The child :class:`Node` object and port name, or
            ``(None, None)`` if no mapping is found.
        """
        group_node = self.nodes.get(group_label)
        if not isinstance(group_node, GroupNode):
            return None, None
        mapping = getattr(group_node, "_exposed_input_map", {})
        entry = mapping.get(group_port_name)
        if entry is None:
            return None, None
        child_label, child_port_name = entry
        child_node = group_node.subgraph.nodes.get(child_label)
        return child_node, child_port_name

    def _find_parent_group_node(self, child_label: str) -> "GroupNode | None":
        """Return the GroupNode in self.nodes whose subgraph contains child_label."""
        for node in self.nodes.values():
            if isinstance(node, GroupNode) and child_label in node.subgraph.nodes:
                return node
        return None

    def _expose_child_port_to_group(
        self,
        group_node: "GroupNode",
        child_label: str,
        port_name: str,
        port: "Port",
    ) -> str:
        """Expose a previously-unexposed child input port to the parent GroupNode.

        Uses has_explicit_default=False so that when the port value equals the
        child's original default, the hash is unaffected (backward compat with
        cached results). The hash only changes when the value diverges from default.
        """
        preferred = port_name
        fallback = f"{child_label}__{port_name}"
        existing_names = set(group_node._input_boundaries.keys())
        gport = self._make_group_port_name(preferred, fallback, existing_names)

        group_node.inputs.add(
            gport,
            port_type=port.type,
            default=port.default,
            value=port._value,
            has_explicit_default=False,
        )
        group_node.inputs.ports[gport].ready = port.ready

        bp = BoundaryPort(gport, child_label, port_name, is_input=True)
        group_node._input_boundaries[gport] = bp
        group_node._exposed_input_map[gport] = (child_label, port_name)
        return gport

    # ---------------------------------------------------------------------------
    # Updated change_node_input
    # ---------------------------------------------------------------------------

    def change_node_input(
        self,
        node_label: str,
        input_port_label: Union[str, int],
        value: Union[str, int, float, "Node", "Port"],
    ) -> "Graph":
        """Set the specified input port of a node to *value* and keep any
        linked group / child port in sync.

        Synchronisation rules
        ---------------------
        * If the target node is a **regular child node** whose port is
        exposed on a parent :class:`GroupNode` (i.e. the port appears in
        ``_exposed_input_map``), the corresponding group port is updated
        to the same value.
        * If the target node is a :class:`GroupNode` and the port appears
        in ``_exposed_input_map``, the corresponding child port inside
        the subgraph is updated to the same value.

        Both directions use the same value assignment so that the two ports
        are always in the same state after this call returns.

        Parameters
        ----------
        node_label:
            Label of the node whose input should be changed.
        input_port_label:
            Name (str) or positional index (int) of the input port.
        value:
            New value to assign.

        Returns
        -------
        Graph
            Returns ``self`` for method chaining.
        """
        if node_label not in self.nodes:
            raise ValueError(f"Node '{node_label}' not found")
        node = self.nodes[node_label]

        # ----------------------------------------------------------
        # Resolve the port object
        # ----------------------------------------------------------
        if isinstance(input_port_label, int):
            ports_list = list(node.inputs.ports.values())
            try:
                port = ports_list[input_port_label]
            except IndexError:
                raise IndexError(
                    f"Input port index {input_port_label} out of range "
                    f"for node '{node_label}'"
                )
            port_name = port.label
        else:
            if input_port_label not in node.inputs:
                raise ValueError(
                    f"Input port '{input_port_label}' not found on node '{node_label}'"
                )
            port = node.inputs[input_port_label]
            port_name = input_port_label

        # ----------------------------------------------------------
        # Set the value on the primary port
        # ----------------------------------------------------------
        port.value = value

        # ----------------------------------------------------------
        # Direction 1 — child port changed → sync the group port
        # ----------------------------------------------------------
        # This applies when `node` is a regular (child) node that lives
        # inside a GroupNode's subgraph and the changed port is exposed
        # on the group surface.
        group_node, gport_name = self._find_exposed_group_port(node_label, port_name)
        if group_node is not None and gport_name is not None:
            gport = group_node.inputs.ports.get(gport_name)
            if gport is not None:
                gport._value = value
                gport.ready = port.ready

        # ----------------------------------------------------------
        # Auto-expose: child port changed but not yet on group surface
        # ----------------------------------------------------------
        # When a child node's free (unconnected) input is edited inside an
        # expanded group and the port was never exposed to the group surface,
        # expose it now so that the group hash reflects the new value.
        # has_explicit_default=False ensures the hash is unchanged when the
        # port is at its default value (backward compat with cached results).
        if group_node is None and not getattr(port, "_connected", False):
            parent_group = self._find_parent_group_node(node_label)
            if parent_group is not None:
                self._expose_child_port_to_group(
                    parent_group, node_label, port_name, port
                )

        # ----------------------------------------------------------
        # Direction 2 — group port changed → sync the child port
        # ----------------------------------------------------------
        # This applies when `node` is a GroupNode and the changed port
        # is wired to a child port via _exposed_input_map.
        if isinstance(node, GroupNode):
            child_node, child_port_name = self._find_exposed_child_port(
                node_label, port_name
            )
            if child_node is not None and child_port_name is not None:
                child_port = child_node.inputs.ports.get(child_port_name)
                if child_port is not None:
                    child_port._value = value
                    child_port.ready = port.ready

        return self

    # ------------------------------------------------------------------
    # Topological sort and execution
    # ------------------------------------------------------------------

    def topological_sort(self) -> list:
        """Topological sort using Kahn's algorithm.

        Raises
        ------
        ValueError
            If the graph cannot be ordered.  An edge whose source node is
            missing is reported as such rather than as a cycle: it blocks its
            target's in-degree from ever reaching zero, which looks exactly
            like a cycle to Kahn's algorithm but has a different cause and a
            different fix (the node was deleted or renamed, see
            :func:`~aiflow.core.graph_utils.collapse_node`).
        """
        from collections import deque

        in_degree = {name: 0 for name in self.nodes}
        dangling = set()
        for edge in self.edges:
            if edge.target in in_degree:
                in_degree[edge.target] += 1
                if edge.source not in in_degree:
                    dangling.add((edge.source, edge.target))

        queue = deque(sorted([n for n, d in in_degree.items() if d == 0]))
        ordered = []

        while queue:
            name = queue.popleft()
            ordered.append(self.nodes[name])
            for edge in self.edges:
                if edge.source == name and edge.target in in_degree:
                    in_degree[edge.target] -= 1
                    if in_degree[edge.target] == 0:
                        queue.append(edge.target)

        if len(ordered) != len(self.nodes):
            if dangling:
                missing = ", ".join(f"{src} → {tgt}" for src, tgt in sorted(dangling))
                raise ValueError(
                    "Cannot perform topological sort: edge(s) whose source "
                    f"node is not in the graph: {missing}"
                )
            raise ValueError("Graph contains cycles, cannot perform topological sort")
        return ordered

    def _is_node_reference_only(self, node: Node) -> bool:
        """
        Return True if this node is only referenced via 'self' edges —
        i.e. it is passed as a Node object to another node rather than
        producing data that flows through output ports.

        Such nodes are executed by their consumer (e.g. IterToDataFrame),
        not by the top-level graph run loop.
        """
        # Check if ALL outgoing edges from this node use sourceHandle="self"
        outgoing = [e for e in self.edges if e.source == node.label]
        if not outgoing:
            return False
        return all(e.sourceHandle == "self" for e in outgoing)

    def _collect_deps(self, node_name: str) -> set[str]:
        # Correct as-is: follows self-edges to include reference-only
        # nodes in the dependency set. They will be skipped by
        # _execute_nodes via _is_node_reference_only(), but their
        # own dependencies (e.g. GRACE) will still be executed.
        visited: set[str] = set()
        stack = [node_name]
        while stack:
            cur = stack.pop()
            if cur in visited:
                continue
            visited.add(cur)
            for edge in self.edges:
                if edge.target == cur and edge.source in self.nodes:
                    stack.append(edge.source)
        return visited

    def _collect_dependents(self, node_name: str) -> set[str]:
        """Labels of every node reachable *downstream* of ``node_name``.

        The mirror image of :meth:`_collect_deps`.  ``node_name`` itself is
        included, matching that method's convention.  Used by the GUI to
        invalidate stale run results: editing a node's input makes its own
        result and every result computed from it out of date, while nodes
        upstream of it are unaffected.
        """
        visited: set[str] = set()
        stack = [node_name]
        while stack:
            cur = stack.pop()
            if cur in visited:
                continue
            visited.add(cur)
            for edge in self.edges:
                if edge.source == cur and edge.target in self.nodes:
                    stack.append(edge.target)
        return visited

    # ------------------------------------------------------------------
    # Run status
    # ------------------------------------------------------------------

    def _set_status(self, node: Node, status: str) -> None:
        """Record ``status`` on ``node`` and notify the status callback."""
        node.last_run_status = status
        cb = getattr(self, "_status_cb", None)
        if cb is None:
            return
        try:
            cb(node.label, status)
        except Exception:
            # A reporting callback must never be able to break a run.
            logging.warning(
                "Node status callback failed for '%s'", node.label, exc_info=True
            )

    @contextlib.contextmanager
    def _status_reporting_subgraph_of(self, node: Node):
        """Lend this graph's run context to ``node``'s subgraph, if it has one.

        Two things are lent: the status callback and the cancel event.

        Children of an expanded GroupNode are drawn on the canvas in their own
        right, so each needs its own badge while the group runs.  The callback is
        pushed from here rather than read inside ``GroupNode.execute()`` because
        a node's ``_graph`` back-pointer goes stale after :meth:`copy` — the
        graph that is actually driving the run is the reliable source.

        The cancel event travels the same way for the same reason: without it a
        GroupNode would run its whole subgraph to completion after the user
        pressed Stop, which for a group holding a long chain is exactly the case
        stopping is meant to cover.

        Both are removed again on the way out so nothing stays attached to a
        subgraph that may later be copied or pickled.
        """
        subgraph = getattr(node, "subgraph", None)
        cb = getattr(self, "_status_cb", None)
        cancel = getattr(self, "_cancel", None)
        if subgraph is None or (cb is None and cancel is None):
            yield
            return
        subgraph._status_cb = cb
        subgraph._cancel = cancel
        try:
            yield
        finally:
            subgraph._status_cb = None
            subgraph._cancel = None

    def _resolve_port_value(self, port: "Port") -> Any:
        """
        Resolve the actual value from a port, dereferencing Port object
        references that were stored by add_edge() at construction time.

        At graph construction time add_edge() stores a Port object reference
        in the target input port's _value field so that the GUI can display
        connectivity. When _execute_nodes() wires ports before execution it
        must dereference these Port references to obtain the real computed
        value rather than the Port object itself (which would serialise to
        a string and cause AttributeError downstream).

        Parameters
        ----------
        port:
            The output Port whose value should be resolved.

        Returns
        -------
        Any
            The actual value, with all Port-object indirections removed.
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

    def _handle_node_storage(
        self,
        node: Node,
        db=None,
        before_execution: bool = True,
        verbose: bool = False,
        logger=None,
        precomputed_hash: str | None = None,
        is_terminal: bool = False,
    ) -> bool:
        """
        Handle hash-based storage for a node (both file and database).

        This method manages both restoration (before execution) and storage
        (after execution) of node outputs using two mechanisms:
        1. Database storage (when db parameter is provided)
        2. File-based storage (HDF5 files in aiflow.database.DATA_STORAGE)

        Parameters
        ----------
        node : Node
            The node to handle storage for
        db : optional
            Database connection for node storage
        before_execution : bool
            If True, attempt to restore from storage.
            If False, store outputs after execution.
        verbose : bool
            Print storage activity for debugging
        logger : optional
            A callback function for logging messages: logger(level, message)
            If None, uses print() for logging (backward compatible).
        is_terminal : bool
            Whether *node* has no consumer among the nodes being executed.
            Recorded on the row when storing; when restoring it decides whether
            a row with no stored output may stand in for running the node —
            only a terminal node may, since a node with consumers must actually
            produce values for them.  The default ``False`` is the safe one: a
            caller that does not know re-runs rather than skips.

        Returns
        -------
        bool
            True if restoration was successful (before_execution=True) or
            if storage was attempted (before_execution=False).
            False if restoration failed and execution should proceed.
        """

        def log(level, message):
            if logger is not None:
                logger(level, message)
            else:
                print(f"[Storage] {message}")

        has_store_port = "store" in node.inputs.ports
        store_value = (
            getattr(node.inputs.store, "value", False) if has_store_port else False
        )
        wants_storage = has_store_port and store_value

        if not wants_storage:
            return False

        # Only import when actually needed
        from aiflow import database

        log("info", f"Node: {node.label}")
        log("info", f"  Has 'store' input: {has_store_port}")
        log("info", f"  Store value: {store_value}")
        log("info", f"  Wants storage: {wants_storage}")

        # Get store path - priority order:
        # 1. Database's storage_path (if db has it)
        # 2. Graph's storage_path (if set)
        # 3. Global DATA_STORAGE (fallback)
        if db is not None and hasattr(db, "storage_path"):
            store_path = db.storage_path
            log("info", f"  Store path (from db): {store_path}")
        elif self._storage_path is not None:
            store_path = self._storage_path
            log("info", f"  Store path (from graph): {store_path}")
        else:
            # Fallback to global DATA_STORAGE
            if not hasattr(database, "DATA_STORAGE"):
                try:
                    from .config import paths

                    database.DATA_STORAGE = paths.DATA_STORAGE
                except (ImportError, AttributeError):
                    pass
            store_path = getattr(database, "DATA_STORAGE", None)
            log("info", f"  Store path (global): {store_path}")

        if before_execution:
            # ==================== RESTORE FROM STORAGE ====================
            log("info", "RESTORE mode (before execution)")

            # Try database first (if db is provided)
            if db is not None:
                log("info", f"Trying database restoration (db={db is not None})")
                try:
                    node_hash = database.get_hash(
                        node, debug=verbose, ext_logger=logger
                    )
                    log("info", f"Node hash({node.label}): {node_hash[:16]}...")

                    # Check if node exists in database
                    from .remote_cache import is_checkpoint_row

                    db_result = db.read(node_hash)
                    if is_checkpoint_row(db_result):
                        # A check-point row left by a run that blocked on an
                        # executor and never came back — either the submitted
                        # node itself or one of the upstream nodes stored with
                        # it.  Neither has outputs by design; treating them like
                        # the metadata-only case below would skip the node and
                        # hand NotData downstream.  Fall through to execution —
                        # which, with the same hash as the executorlib cache
                        # key, re-attaches to the queued job or reads the result
                        # the compute job already wrote.
                        log(
                            "info",
                            f"↻ Re-running node with an outstanding submission: {node.label}",
                        )
                        db_result = None

                    if db_result is not None:
                        log("info", f"DB restore returned: True")
                        if db_result.output_path is not None:
                            # db_result.output_path is the full HDF5 file path;
                            # restore_node_outputs expects the parent directory and
                            # recomputes the filename from the node hash itself.
                            import pathlib as _pl

                            _output_dir = _pl.Path(db_result.output_path).parent
                            restored = database.restore_node_outputs(
                                node, _output_dir, verbose=verbose
                            )
                            if restored:
                                log(
                                    "info",
                                    f"✓ ✓ Restored from DATABASE (via file): {node.label}",
                                )
                                return True
                        elif is_terminal:
                            if not wants_storage:
                                # Metadata-only entry for a node that does not
                                # want its output stored (e.g. a plot node
                                # returning an unpicklable Figure). Skip
                                # execution — there are no outputs to restore.
                                log(
                                    "info",
                                    f"✓ Skipping terminal node (metadata-only DB entry): {node.label}",
                                )
                                return True
                            # wants_storage=True but output_path is None: the
                            # HDF5 was never written (the auto-record predates
                            # store=True, or storage failed on the prior run).
                            # Fall through so the node runs and its result is
                            # persisted this time.
                            log(
                                "info",
                                f"↻ DB entry for '{node.label}' has no stored "
                                f"output but store=True — re-running to produce "
                                f"and persist the result",
                            )
                        else:
                            # The same row, but on a node that feeds others.
                            # Skipping here would hand them nothing: a node that
                            # does not run produces no outputs, and the consumer
                            # fails on None far from the cause.  Re-run instead.
                            log(
                                "info",
                                f"↻ DB entry for '{node.label}' has no stored "
                                f"output and this node feeds others — re-running",
                            )
                    else:
                        log("info", f"DB restore returned: False (node not found)")
                except Exception as e:
                    import traceback as _tb

                    log(
                        "error",
                        f"✗ DB restore FAILED for '{node.label}': {type(e).__name__}: {e}",
                    )
                    log("error", _tb.format_exc())

            # Try file-based storage
            if store_path is not None:
                log("info", "Trying file-based restoration")
                try:
                    node_hash = database.get_hash(node)
                    output_path = store_path / f"{node_hash}.hdf5"
                    log("info", f"Output path: {output_path}")
                    log("info", f"File exists: {output_path.exists()}")

                    if output_path.exists():
                        log("info", "Restoring from file...")
                        database.restore_node_outputs(node, store_path, verbose=True)
                        log("info", f"✓ ✓ Restored from FILE: {node.label}")
                        return True
                    else:
                        log("info", "File not found, will execute node")
                except Exception as e:
                    import traceback as _tb

                    log(
                        "error",
                        f"✗ File restore FAILED for '{node.label}': {type(e).__name__}: {e}",
                    )
                    log("error", _tb.format_exc())
            else:
                log("info", "No store_path available for file-based restoration")

            # No successful restoration, execution needed
            log("info", f"→ → EXECUTING: {node.label} (no stored outputs found)")
            return False

        else:
            # ==================== STORE AFTER EXECUTION ====================
            if not getattr(self, "_recording_enabled", True):
                log(
                    "info",
                    f"Recording to database disabled — skipping storage for: {node.label}",
                )
                return True

            log("info", "STORE mode (after execution)")

            # Store to database (if db is provided)
            # Note: This handles BOTH database storage AND file storage (when store_outputs=True)
            if db is not None:
                log("info", f"Trying database storage (db={db is not None})")
                try:
                    node_hash = database.store_node_in_database(
                        db,
                        node,
                        store_outputs=True,
                        store_input_nodes_recursively=True,
                        storage_path=store_path,
                        node_hash=precomputed_hash,
                        verbose=verbose,
                        verify_roundtrip=True,
                        is_terminal=is_terminal,
                    )
                    log(
                        "info",
                        f"✓ ✓ Stored to DATABASE: {node.label} (hash: {node_hash[:16]}...)",
                    )
                except Exception as e:
                    import traceback as _tb

                    log(
                        "error",
                        f"✗ DB store FAILED for '{node.label}': {type(e).__name__}: {e}",
                    )
                    log("error", _tb.format_exc())
            else:
                # No database - try file-only storage
                log("info", "No db connection provided, trying file-only storage")
                if store_path is not None:
                    log("info", "Trying file-based storage")
                    try:
                        node_hash = database.get_hash(node)
                        output_path = store_path / f"{node_hash}.hdf5"
                        log("info", f"Output path: {output_path}")
                        log("info", "Storing to file...")
                        database.store_node_outputs(node, store_path, verbose=True)
                        log(
                            "info",
                            f"✓ ✓ Stored to FILE: {node.label} (hash: {node_hash[:16]}...)",
                        )
                    except Exception as e:
                        import traceback as _tb

                        log(
                            "error",
                            f"✗ File store FAILED for '{node.label}': {type(e).__name__}: {e}",
                        )
                        log("error", _tb.format_exc())
                else:
                    log("info", "No store_path available, skipping storage entirely")

            return True

    def _can_restore_node(self, node: "Node") -> bool:
        """Return True if node has store=True and its output already exists in storage.

        This check is purely structural — it computes the node hash from the graph
        topology and literal input values without executing any upstream nodes.
        Used by _trim_to_needed to prune unnecessary upstream execution.
        """
        if "store" not in node.inputs.ports:
            return False
        if not getattr(node.inputs.ports.get("store"), "value", False):
            return False
        try:
            from aiflow import database

            node_hash = database.get_hash(node)

            # File-based check — mirrors priority order in _handle_node_storage
            if self._db is not None and hasattr(self._db, "storage_path"):
                if (self._db.storage_path / f"{node_hash}.hdf5").exists():
                    return True
            if self._storage_path is not None:
                if (self._storage_path / f"{node_hash}.hdf5").exists():
                    return True
            sp = getattr(database, "DATA_STORAGE", None)
            if sp is not None and (sp / f"{node_hash}.hdf5").exists():
                return True

            # DB-only check.  This must agree with the restore branch of
            # _handle_node_storage, or _trim_to_needed prunes the ancestors of
            # a node that then turns out to need running after all — and it
            # runs with stale inputs.
            if self._db is not None:
                result = self._db.read(node_hash)
                if result is not None:
                    from .remote_cache import is_checkpoint_row

                    if is_checkpoint_row(result):
                        # Written before the node finished: no outputs, and its
                        # upstream is exactly what re-running will need.
                        return False
                    if getattr(result, "output_path", None) is not None:
                        return True
                    # Metadata-only entry (output_path=None) counts as "done"
                    # only for a node nothing consumes — a plot or summary,
                    # which is what such rows were introduced for.  For a node
                    # with consumers it means the opposite: there is nothing to
                    # hand them, so it has to run.
                    return not any(e.source == node.label for e in self.edges)
        except Exception:
            pass  # conservative: keep the node if the check fails
        return False

    def _trim_to_needed(self, ordered_nodes: list) -> list:
        """Prune nodes whose outputs are not needed because all their downstream
        consumers can be restored from hash-based storage.

        Algorithm (backward traversal):
        1. Pre-screen: identify which nodes in the ordered list are restorable
           (stored output exists) using _can_restore_node.
        2. Seed 'needs_processing' with every leaf node (no successor within
           the subset).
        3. Walk in reverse topological order: if a node needs processing AND is
           NOT restorable, add all its predecessors within the subset to
           needs_processing.  Restorable nodes do NOT pull in their predecessors
           because their outputs are loaded from storage, not computed.
        4. Return the filtered list preserving topological order.
        """
        if not ordered_nodes:
            return ordered_nodes

        subset_labels = {n.label for n in ordered_nodes}

        restorable = {n.label for n in ordered_nodes if self._can_restore_node(n)}
        if not restorable:
            return ordered_nodes

        # Seed with the nodes whose output leaves this graph altogether: when
        # this is a group's subgraph, a child feeding a group output port has
        # no successor here but still has to run — see
        # GroupNode._output_source_labels.
        needs_processing: set[str] = {
            label
            for label in getattr(self, "_required_labels", ())
            if label in subset_labels
        }

        # Seed with leaf nodes (nodes with no successors inside the subset)
        for node in ordered_nodes:
            has_successor = any(
                e.target in subset_labels for e in self.edges if e.source == node.label
            )
            if not has_successor:
                needs_processing.add(node.label)

        # Backward pass
        for node in reversed(ordered_nodes):
            if node.label not in needs_processing:
                continue
            if node.label in restorable:
                # Will be restored — predecessors not needed for this node
                continue
            # Will execute — pull in all direct predecessors within the subset
            for edge in self.edges:
                if edge.target == node.label and edge.source in subset_labels:
                    needs_processing.add(edge.source)

        return [n for n in ordered_nodes if n.label in needs_processing]

    def _execute_nodes(
        self,
        node_subset: set[str] | None = None,
        force_execute: str | None = None,
        logger=None,
    ) -> Any:
        """
        Parameters
        ----------
        node_subset:
            Set of node labels to include. None means all nodes.
        force_execute:
            Node label that must always execute regardless of
            _is_node_reference_only(). None means standard behaviour.
        logger : optional
            A callback function for logging messages: logger(level, message)
            Passed to _handle_node_storage for GUI integration.
        """
        # Executors submitted to without waiting are released when the work
        # list is done — around the whole run, not per node, because several
        # nodes may share one.  See aiflow.core.remote_cache.collect_executors for why
        # letting go is required rather than merely tidy.
        self._last_submissions = []
        self._last_job_failures = []
        with collect_executors():
            return self._run_work_list(node_subset, force_execute, logger)

    @property
    def last_job_failures(self) -> list:
        """The queue jobs the last run found dead, in the order they were met.

        Empty unless a node's previous job left the queue without writing a
        result.  Each entry is a :class:`~aiflow.core.remote_cache.QueueJobFailed`
        carrying the post-mortem — what the scheduler said, where the job ran,
        and the tail of its output.  Only a non-modal run collects them;
        a modal run raises the first one, as it does any node failure.
        """
        return getattr(self, "_last_job_failures", [])

    @property
    def last_submissions(self) -> list:
        """The queue jobs the last run walked away from, in submission order.

        Empty after an ordinary run.  Each entry is a
        :class:`~aiflow.core.remote_cache.NodeSubmitted` carrying the node's label,
        its cache key, the job id and the labels that were skipped because they
        needed its output — enough for a caller to report what is now out in
        the queue and for the GUI to say so instead of rendering empty outputs.
        """
        return getattr(self, "_last_submissions", [])

    def _run_work_list(
        self,
        node_subset: set[str] | None = None,
        force_execute: str | None = None,
        logger=None,
    ) -> Any:
        """Execute the nodes themselves — see :meth:`_execute_nodes`."""
        ordered = self.topological_sort()
        if node_subset is not None:
            ordered = [n for n in ordered if n.label in node_subset]
        ordered = self._trim_to_needed(ordered)

        # Announce the whole work list up front so the GUI can show what is
        # about to run, not just what is running right now.
        for node in ordered:
            self._set_status(node, NodeStatus.QUEUED)

        out = None

        # Pre-compute which node labels have outgoing edges to other nodes in
        # this execution set.  Nodes NOT in this set are "terminal" sinks.
        _executed_labels = {n.label for n in ordered}
        _has_outgoing = {
            e.source
            for e in self.edges
            if e.source in _executed_labels and e.target in _executed_labels
        }

        # Labels waiting on a node that went to the queue without this run
        # waiting for it.  They are not failures and not cancellations: their
        # input simply is not here yet, so they stay NotRun and the run carries
        # on with whatever does not depend on them.
        _blocked: set[str] = set()

        for i, node in enumerate(ordered):
            if node.label in _blocked:
                continue
            # Stop requested?  Checked at the *top* of the loop, before any
            # work: a stop that arrives during the very first node still
            # cancels the rest, and no node is ever left showing Running with
            # nothing behind it.  The node executing when the event was set is
            # already finished by the time we get here — cancellation is
            # cooperative, since Python cannot interrupt a call in progress.
            # getattr, not attribute access: __setstate__ rebuilds a Graph
            # without going through __init__, so the field may be absent — the
            # same reason _set_status reads _status_cb this way.
            _cancel = getattr(self, "_cancel", None)
            if _cancel is not None and _cancel.is_set():
                for remaining in ordered[i:]:
                    self._set_status(remaining, NodeStatus.CANCELLED)
                raise GraphCancelled(node.label)

            # Reference-only nodes are passed as Node objects to their
            # consumers and must not be executed independently —
            # UNLESS this is the specific node being force-pulled
            # (i.e. it's acting as a standalone calculator).
            if node.label != force_execute and self._is_node_reference_only(node):
                # Not run here — its consumer executes it — so undo the Queued
                # marker rather than leaving it stuck on the canvas.
                self._set_status(node, NodeStatus.NOT_RUN)
                continue

            # Sync exposed inputs for GroupNodes before execution.
            if isinstance(node, GroupNode):
                self._sync_exposed_inputs(node)

            # Capture pre-execution hash for stable DB keys.  Some nodes (e.g.
            # RelaxStructuresDataFrame) accept mutable Node inputs and mutate them
            # during execution.  Without pinning, the post-execution hash (used
            # for storage) differs from the pre-execution hash (used for lookup on
            # the next run), causing a perpetual cache miss.
            # A node with an executor wired needs the same pinning for a second
            # reason: the pre-execution hash is the executorlib cache key and the
            # key of the check-point row written before the node blocks, so the
            # completion write has to land on that same row.
            _pre_exec_hash = None
            if (
                "store" in node.inputs
                and getattr(node.inputs.ports.get("store"), "value", False)
            ) or getattr(node.inputs.ports.get("executor"), "connected", False):
                try:
                    import aiflow.database as _pyd

                    _pre_exec_hash = _pyd.get_hash(node)
                except Exception:
                    pass
            # Published on the node so the submit site can reuse it instead of
            # re-deriving a hash that execution may since have invalidated.
            node._pre_exec_hash = _pre_exec_hash

            # ==================== ATTEMPT RESTORE FROM STORAGE ====================
            self._set_status(node, NodeStatus.RUNNING)
            restored_from_storage = self._handle_node_storage(
                node,
                db=self._db,
                before_execution=True,
                logger=logger,
                # Live graph structure, not the stored ``is_terminal`` column:
                # the same node may be a sink in one graph and feed others in
                # the next, and only the current run knows which.
                is_terminal=node.label not in _has_outgoing,
            )

            if restored_from_storage:
                self._set_status(node, NodeStatus.CACHED)
                # Node outputs were restored, skip execution but still propagate
                # NOTE: do NOT call _sync_exposed_outputs here — restore_node_outputs
                # already set the GroupNode's output ports directly from the file, and
                # calling _sync_exposed_outputs would overwrite them with empty values
                # from the un-executed inner nodes.

                # Post-restore propagation: push output values to downstream ports
                for edge in self.edges:
                    if edge.source != node.label:
                        continue
                    target_node = self.nodes.get(edge.target)
                    if target_node is None:
                        continue
                    target_port = target_node.inputs.ports.get(edge.targetHandle)
                    if target_port is None:
                        continue

                    if edge.sourceHandle == "self":
                        # self-edges always carry the source Node itself.
                        target_port.value = node
                        target_port.ready = True
                        continue

                    source_port = node.outputs.ports.get(edge.sourceHandle)
                    if source_port is not None:
                        target_port.set_value(source_port.value)

                # Continue to next node
                continue

            # # DEBUG — inspect all input port values before wiring.
            # print(f"\n=== Executing node: {node.label} ===")
            # print(f"  [before wiring]")
            # for port_label, port in node.inputs.ports.items():
            #     val = port._value
            #     print(
            #         f"  input '{port_label}': type={type(val).__name__!r}, "
            #         f"value={val!r}, ready={port.ready}, "
            #         f"connected={port._connected}"
            #     )
            #     if isinstance(val, Port):
            #         print(
            #             f"    → Port._value: type={type(val._value).__name__!r}, "
            #             f"value={val._value!r}"
            #         )

            # Pre-execution wiring: feed input ports from source output ports.
            for edge in self.edges:
                if edge.target != node.label:
                    continue
                src_node = self.nodes.get(edge.source)
                if src_node is None:
                    continue
                tgt_port = node.inputs.ports.get(edge.targetHandle)
                if tgt_port is None:
                    continue

                # Respect injected values from GroupNode._forward_inputs
                if getattr(tgt_port, "_injected", False):
                    continue

                if edge.sourceHandle == "self":
                    # self-edges always carry the source Node itself.
                    tgt_port.value = src_node
                    tgt_port.ready = True
                    continue
                else:
                    src_port = src_node.outputs.ports.get(edge.sourceHandle)
                    if src_port is not None:
                        resolved = self._resolve_port_value(src_port)
                        tgt_port.set_value(resolved)

                src_port = src_node.outputs.ports.get(edge.sourceHandle)
                if src_port is not None:
                    # Dereference Port object references stored by add_edge()
                    # to obtain the real computed value.
                    resolved = self._resolve_port_value(src_port)
                    # # DEBUG
                    # print(
                    #     f"  wiring {edge.source}.{edge.sourceHandle} → "
                    #     f"{node.label}.{edge.targetHandle}: "
                    #     f"type={type(resolved).__name__!r}, value={resolved!r}"
                    # )
                    tgt_port.set_value(resolved)

            # # DEBUG — inspect all input port values after wiring.
            # print(f"  [after wiring]")
            # for port_label, port in node.inputs.ports.items():
            #     val = port._value
            #     print(
            #         f"  input '{port_label}': type={type(val).__name__!r}, "
            #         f"value={val!r}, ready={port.ready}"
            #     )

            # Readiness check.
            for port_label, port in node.inputs.ports.items():
                if port.ready:
                    continue
                expected_type = getattr(port, "type", None)
                if _is_plain_node_type(expected_type):
                    continue
                if port._has_explicit_default:
                    continue
                self._set_status(node, NodeStatus.FAILED)
                raise ValueError(
                    f"Node '{node.label}' has unready input port '{port_label}'"
                )

            # Execute.
            try:
                with (
                    self._status_reporting_subgraph_of(node),
                    publish_run_node(self, node),
                ):
                    out = node.run(db=self._db)
            except GraphCancelled:
                # Either a GroupNode whose subgraph stopped part-way, or a node
                # that killed its own external process through
                # aiflow.core.cancellation.run_external().  Nothing failed, so mark it
                # Cancelled like the nodes that never started, do the same for
                # everything still behind it, and let it travel up to the caller.
                self._set_status(node, NodeStatus.CANCELLED)
                for remaining in ordered[i + 1 :]:
                    self._set_status(remaining, NodeStatus.CANCELLED)
                raise
            except NodeSubmitted as submission:
                # The node is in the queue and this run is not waiting for it.
                # Skip what needs its output, keep the independent branches
                # going, and return normally — a for loop submitting one
                # workflow per parameter must never have to catch anything.
                self._set_status(node, NodeStatus.SUBMITTED)
                blocked = self._collect_dependents(node.label) - {node.label}
                blocked &= _executed_labels
                _blocked |= blocked
                for label in blocked:
                    self._set_status(self.nodes[label], NodeStatus.NOT_RUN)
                submission.blocked = sorted(blocked)
                self._last_submissions.append(submission)

                message = submission.describe()
                if blocked:
                    message += "; waiting for it: " + ", ".join(
                        f"'{label}'" for label in submission.blocked
                    )
                logging.info(message)
                if logger is not None:
                    logger("info", message)
                # Deliberately no storage and no auto-record below: both would
                # overwrite the check-point row the submission just wrote, and
                # a row without the Submitted marker is one the next run reads
                # as "already ran, nothing to restore".
                continue
            except QueueJobFailed as failure:
                # The node's previous job died, so it was not submitted again.
                # A modal run treats that like any other failed node; a
                # non-modal run reports it the way it reports submissions —
                # the loop that submitted twenty parameters must be able to
                # hear that one of them came back dead without losing the
                # other nineteen.
                if not failure.non_modal:
                    self._set_status(node, NodeStatus.FAILED)
                    raise
                self._set_status(node, NodeStatus.FAILED)
                blocked = self._collect_dependents(node.label) - {node.label}
                blocked &= _executed_labels
                _blocked |= blocked
                for label in blocked:
                    self._set_status(self.nodes[label], NodeStatus.NOT_RUN)
                failure.blocked = sorted(blocked)
                self._last_job_failures.append(failure)

                message = failure.describe()
                if blocked:
                    message += "; also not run: " + ", ".join(
                        f"'{label}'" for label in failure.blocked
                    )
                logging.warning(message)
                if logger is not None:
                    logger("warning", message)
                # No storage here either, and for the same reason: the
                # check-point row must keep its Submitted marker until the node
                # is either collected or retried.
                continue
            except Exception:
                self._set_status(node, NodeStatus.FAILED)
                raise

            # ==================== STORE OUTPUTS AFTER EXECUTION ====================
            _is_terminal = node.label not in _has_outgoing
            try:
                self._handle_node_storage(
                    node,
                    db=self._db,
                    before_execution=False,
                    logger=logger,
                    precomputed_hash=_pre_exec_hash,
                    is_terminal=_is_terminal,
                )
            except Exception:
                # The node itself computed fine, but the result could not be
                # persisted — surface that as a failure rather than a green
                # node with nothing in the store.
                self._set_status(node, NodeStatus.FAILED)
                raise
            self._set_status(node, NodeStatus.SUCCESS)

            # Auto-record every executed node in the DB when a db is available.
            # Nodes with store=True are already handled by _handle_node_storage;
            # this covers all others (metadata-only row, no HDF5 output).
            _wants_storage = "store" in node.inputs and getattr(
                node.inputs.ports.get("store"), "value", False
            )
            if (
                self._db is not None
                and not _wants_storage
                and getattr(self, "_recording_enabled", True)
            ):
                try:
                    import aiflow.database as _pyd

                    _pyd.store_node_in_database(
                        self._db,
                        node,
                        store_outputs=False,
                        store_input_nodes_recursively=False,
                        node_hash=_pre_exec_hash,
                        is_terminal=_is_terminal,
                    )
                except Exception:
                    pass

            # # DEBUG — inspect all output port values after execution.
            # print(f"  [after execution]")
            # for port_label, port in node.outputs.ports.items():
            #     val = port._value
            #     print(
            #         f"  output '{port_label}': type={type(val).__name__!r}, "
            #         f"value={val!r}, ready={port.ready}"
            #     )

            # Sync exposed outputs for GroupNodes after execution.
            if isinstance(node, GroupNode):
                self._sync_exposed_outputs(node)

            # Post-execution propagation: push output values to downstream ports.
            for edge in self.edges:
                if edge.source != node.label:
                    continue
                target_node = self.nodes.get(edge.target)
                if target_node is None:
                    continue
                target_port = target_node.inputs.ports.get(edge.targetHandle)
                if target_port is None:
                    continue

                if edge.sourceHandle == "self":
                    # self-edges always carry the source Node itself.
                    target_port.value = node
                    target_port.ready = True
                    continue

                source_port = node.outputs.ports.get(edge.sourceHandle)
                if source_port is not None:
                    # Dereference Port object references stored by add_edge()
                    # to obtain the real computed value.
                    resolved = self._resolve_port_value(source_port)
                    # # DEBUG
                    # print(
                    #     f"  propagating {node.label}.{edge.sourceHandle} → "
                    #     f"{edge.target}.{edge.targetHandle}: "
                    #     f"type={type(resolved).__name__!r}, value={resolved!r}"
                    # )
                    target_port.set_value(resolved)

        return out

    @contextlib.contextmanager
    def _status_reporting(self, status_cb):
        """Install ``status_cb`` for the duration of a run.

        The previous value is restored on exit so a nested run (a GroupNode
        driving its subgraph) cannot leave a callable attached to a Graph that
        is later copied or serialised.  ``None`` leaves any inherited callback
        — e.g. one pushed in by ``GroupNode.execute()`` — untouched.
        """
        if status_cb is None:
            yield
            return
        previous = getattr(self, "_status_cb", None)
        self._status_cb = status_cb
        try:
            yield
        finally:
            self._status_cb = previous

    @contextlib.contextmanager
    def _cancellation(self, cancel):
        """Install ``cancel`` — a ``threading.Event`` — for the duration of a run.

        Mirrors :meth:`_status_reporting`: the previous value is restored on
        exit so a nested run cannot leave an event attached to a Graph that is
        later copied or serialised, and ``None`` leaves any inherited event
        alone rather than clearing it.

        The event is also published on the running thread — see
        :func:`~aiflow.core.cancellation.publish_cancel` — so that code *inside* a node
        can reach it.  That is what lets a node shelling out to LAMMPS or VASP
        kill its child process instead of running to completion: the check in
        :meth:`_execute_nodes` only ever fires between nodes.
        """
        if cancel is None:
            yield
            return
        previous = getattr(self, "_cancel", None)
        self._cancel = cancel
        try:
            with publish_cancel(cancel):
                yield
        finally:
            self._cancel = previous

    def run(
        self,
        status_cb=None,
        cancel=None,
        wait: bool | None = None,
        retry: bool = False,
    ) -> Any:
        """Execute all nodes in topological order.

        ``wait=False`` makes this run non-modal: a node handed to a cluster
        executor is submitted and left in the queue, the nodes downstream of it
        are skipped, and the run returns — see :attr:`last_submissions`.
        ``None`` (the default) inherits the enclosing run's setting, so a
        GroupNode driving its subgraph does not quietly turn a non-modal run
        back into a blocking one.

        ``retry=True`` allows this run to submit again over a queue job that
        died — see :class:`~aiflow.core.remote_cache.QueueJobFailed`, which is raised
        instead whenever it is False.  The dead job's working directory is kept
        beside the cache entry, so retrying never destroys the evidence of the
        attempt it replaces.
        """
        with (
            self._status_reporting(status_cb),
            self._cancellation(cancel),
            publish_non_modal(wait),
            publish_retry(retry),
        ):
            return self._execute_nodes(node_subset=None)

    def pull(self, status_cb=None, cancel=None) -> Any:
        """Execute the graph and return the output of the last node."""
        last_node = self.topological_sort()[-1]
        result = self.pull_node(last_node.label, status_cb=status_cb, cancel=cancel)
        if len(result) == 1:
            return list(result.values())[0]
        return tuple(result.values())

    def pull_node(
        self,
        node_name: str,
        force_execute: str | None = None,
        logger=None,
        status_cb=None,
        cancel=None,
        wait: bool | None = None,
        retry: bool = False,
    ) -> dict:
        """
        Execute only the nodes required to compute node_name.

        Parameters
        ----------
        node_name:
            Label of the target node whose outputs should be computed.
            If this node is reference-only (e.g. a GroupNode only ever
            wired into a consumer like IterToDataFrame via a "self" edge)
            and the caller did not already pass an explicit
            ``force_execute``, it is force-executed anyway — pulling a
            node explicitly means computing that node, not silently
            no-op'ing — and a warning is emitted via ``logger`` noting
            that only this one instance's body ran, not the full
            iteration. A caller that already knows what it's doing (e.g.
            :meth:`Node.pull`, which passes ``force_execute=self.label``)
            gets no warning — see ``force_execute`` below.
        force_execute:
            An explicit node label to always execute even if
            _is_node_reference_only() would normally skip it. Used when a
            node calls pull() on itself as a standalone calculator from
            inside another node's execution (e.g.
            MapCalculatorOnStructures). Passing this suppresses the
            reference-only warning for node_name, since the caller is
            presumed to already understand the node's role.
        logger : optional
            A callback function for logging messages: logger(level, message)
            Passed to _execute_nodes for GUI integration.
        status_cb : optional
            A callback function for run-status changes: status_cb(label, status)
            where status is a :class:`~aiflow.core.node.NodeStatus` value.  Installed
            for the duration of this call only.
        cancel : optional
            A ``threading.Event``.  Setting it stops the run at the next node
            boundary — the node currently executing finishes, everything still
            queued is marked ``Cancelled``, and :class:`GraphCancelled` is
            raised.  Installed for the duration of this call only.
        wait : optional
            ``False`` submits cluster work without waiting for it — see
            :meth:`run`.  The target's outputs are then empty and the
            submission is listed in :attr:`last_submissions`.
        retry : optional
            ``True`` submits again over a queue job that died — see
            :meth:`run`.

        Returns
        -------
        dict
            Mapping of output port label to computed value.

        Raises
        ------
        GraphCancelled
            If ``cancel`` was set before the run reached its last node.
        """
        if node_name not in self.nodes:
            raise ValueError(f"Node '{node_name}' not found")

        target = self.nodes[node_name]
        if force_execute is None and self._is_node_reference_only(target):
            if logger is not None:
                logger(
                    "warning",
                    f"'{node_name}' is only ever used as a template/iterator "
                    "body (e.g. via IterToDataFrame) — running it directly "
                    "executes just this one instance, not the full iteration.",
                )
            force_execute = node_name

        deps = self._collect_deps(node_name)
        with (
            self._status_reporting(status_cb),
            self._cancellation(cancel),
            publish_non_modal(wait),
            publish_retry(retry),
        ):
            self._execute_nodes(
                node_subset=deps, force_execute=force_execute, logger=logger
            )

        target = self.nodes[node_name]
        return {
            p.label: p.value for p in target.outputs.ports.values() if p.label != "self"
        }

    # ------------------------------------------------------------------
    # Validation
    # ------------------------------------------------------------------

    def validate(self):
        """Validate the graph structure.

        Under the single-residency model, nodes inside groups are
        **not** present at the top level, so validation searches inside
        subgraphs explicitly for edges whose endpoints are inside a
        group.
        """
        errors = []

        def _find_node(label):
            node = self.nodes.get(label)
            if node is not None:
                return node
            for n in self.nodes.values():
                if isinstance(n, GroupNode) and label in n.subgraph.nodes:
                    return n.subgraph.nodes[label]
            return None

        for edge in self.edges:
            src_node = _find_node(edge.source)
            if src_node is None:
                errors.append(f"Edge source node '{edge.source}' does not exist")
                continue
            tgt_node = _find_node(edge.target)
            if tgt_node is None:
                errors.append(f"Edge target node '{edge.target}' does not exist")
                continue
            if edge.sourceHandle != "self":
                if edge.sourceHandle not in src_node.outputs.ports:
                    errors.append(
                        f"Edge source handle '{edge.sourceHandle}' not "
                        f"found in outputs of node '{edge.source}'"
                    )
            if edge.targetHandle not in tgt_node.inputs.ports:
                errors.append(
                    f"Edge target handle '{edge.targetHandle}' not found "
                    f"in inputs of node '{edge.target}'"
                )
        return (len(errors) == 0, errors)

    # ------------------------------------------------------------------
    # Serialisation
    # ------------------------------------------------------------------

    def __getstate__(self) -> dict:
        nodes_state: dict = {}

        def _collect_nodes(graph: "Graph", parent_label):
            for node in graph.nodes.values():
                label = node.label
                node_state = {
                    "type": getattr(
                        node,
                        "_module_path",
                        f"{node.__class__.__module__}.{node.__class__.__name__}",
                    ),
                    "label": label,
                    "parent": parent_label,
                    "inputs": {
                        name: {"value": port.value}
                        for name, port in node.inputs.ports.items()
                        if not port.connected
                        and isinstance(
                            port.value,
                            (str, int, float, bool, type(None)),
                        )
                    },
                    "expanded": getattr(node, "expanded", None),
                }
                if hasattr(node, "state"):
                    node_state["state"] = node.state

                # PortList declarations are non-primitive, so the "inputs"
                # comprehension above skips them.  Record them separately, with
                # item_type and requiredness, so restore can recreate the child
                # ports properly typed instead of via the untyped fallback.
                port_lists = {
                    name: pl.to_dict()
                    for name, port in node.inputs.ports.items()
                    if (pl := get_port_list(port)) is not None
                }
                if port_lists:
                    node_state["portlists"] = port_lists

                if isinstance(node, GroupNode):
                    # Save boundary metadata
                    node_state["input_boundaries"] = {
                        gport: bp.to_dict()
                        for gport, bp in getattr(node, "_input_boundaries", {}).items()
                    }
                    node_state["output_boundaries"] = {
                        gport: bp.to_dict()
                        for gport, bp in getattr(node, "_output_boundaries", {}).items()
                    }
                    node_state["exposed_input_map"] = {
                        gport: list(tup)
                        for gport, tup in getattr(
                            node, "_exposed_input_map", {}
                        ).items()
                    }
                    node_state["exposed_output_map"] = {
                        gport: list(tup)
                        for gport, tup in getattr(
                            node, "_exposed_output_map", {}
                        ).items()
                    }

                    # Bug 2 fix: Save the actual GroupNode port objects
                    # (type hints, defaults, values) so they can be restored.
                    # Without this, loading produces a GroupNode with empty
                    # PortCollections and the type hints are lost.
                    node_state["group_input_ports"] = {
                        name: _serialise_port(port)
                        for name, port in node.inputs.ports.items()
                    }
                    node_state["group_output_ports"] = {
                        name: _serialise_port(port)
                        for name, port in node.outputs.ports.items()
                    }

                nodes_state[label] = node_state

                if isinstance(node, GroupNode):
                    _collect_nodes(node.subgraph, label)

        _collect_nodes(self, None)

        def _collect_edges(graph: "Graph") -> list:
            edges = [e.asdict() for e in graph.edges]
            for node in graph.nodes.values():
                if isinstance(node, GroupNode):
                    edges.extend(_collect_edges(node.subgraph))
            return edges

        all_edges = _collect_edges(self)

        seen: set[tuple] = set()
        unique_edges: list[dict] = []
        for e_dict in all_edges:
            key = tuple(sorted(e_dict.items()))
            if key not in seen:
                unique_edges.append(e_dict)
                seen.add(key)

        if not hasattr(self, "_db"):
            self._db = None

        state = {
            "label": self.label,
            "description": self.description,
            "force_module_reload": self.force_module_reload,
            "_db": None,  # self._db,
            "nodes": nodes_state,
            "edges": unique_edges,
        }
        # Only when a decision was actually made about it — see __setstate__.
        if hasattr(self, "_recording_enabled"):
            state["recording_enabled"] = bool(self._recording_enabled)
        return state

    def __setstate__(self, state: dict):
        self.label = state.get("label", "")
        self.description = state.get("description", "")
        self.force_module_reload = state.get("force_module_reload")
        # Restored only when the file recorded one.  Leaving the attribute
        # absent otherwise is the signal callers use to mean "this workflow
        # expresses no preference, apply the configured default"; setting it
        # unconditionally here would erase that distinction.
        if "recording_enabled" in state:
            self._recording_enabled = bool(state["recording_enabled"])
        # _db is not persisted; must be set explicitly after unpickling
        self._db = None
        self.nodes = NodesDict()
        self.edges = EdgeCollection()

        # Track how each GroupNode/WorkflowGroup was restored:
        #   new_format — "subgraph" key present; subgraph fully built by
        #                __setstate__; children already in temp_nodes.
        #   old_format — no "subgraph" key; children saved flat with "parent"
        #                field; Pass 2 must populate the subgraph.
        self_restored_new_format: set[str] = set()
        self_restored_old_format: set[str] = set()

        # ----------------------------------------------------------
        # Pass 1: instantiate all nodes
        # ----------------------------------------------------------
        temp_nodes: dict[str, Node] = {}

        for label, nstate in state["nodes"].items():
            node_type = nstate.get("type", "")

            # ── WorkflowGroup ──────────────────────────────────────────────
            if node_type.endswith(
                ("GroupNode", "WorkflowGroup")
            ):  # WorkflowGroup for legacy files
                node = object.__new__(GroupNode)
                node.__setstate__(nstate)
                node._parent_label = nstate.get("parent")
                node._graph = self
                temp_nodes[label] = node

                if "subgraph" in nstate:
                    # New format — subgraph fully built; register children
                    # in temp_nodes so Pass 5 edge routing can find them.
                    self_restored_new_format.add(label)
                    for child_label, child_node in node.subgraph.nodes.items():
                        child_node._parent_label = label
                        temp_nodes[child_label] = child_node
                else:
                    # Old format — subgraph empty shell; Pass 2 populates it.
                    self_restored_old_format.add(label)

            # ── Plain Node ─────────────────────────────────────────────────
            elif node_type.endswith(".Node"):
                node = Node(label)
                _restore_port_lists(node, nstate)
                for inp_name, inp_data in nstate.get("inputs", {}).items():
                    if inp_name in node.inputs:
                        node.inputs[inp_name].value = inp_data["value"]
                    else:
                        node.inputs.add(inp_name, None, None, inp_data["value"])
                if "state" in nstate:
                    node.state = nstate["state"]
                if "expanded" in nstate:
                    node.expanded = nstate["expanded"]
                node._parent_label = nstate.get("parent")
                node._graph = self
                temp_nodes[label] = node

            # ── FunctionNode / other importable node ───────────────────────
            else:
                try:
                    node = get_node_from_path(nstate["type"], graph=self)
                    if node is None:
                        raise ImportError(
                            f"get_node_from_path returned None for '{nstate['type']}'"
                        )
                except Exception:
                    node = Node(label)

                # Restore the saved label (get_node_from_path uses class name)
                node.label = nstate["label"]

                _restore_port_lists(node, nstate)
                for inp_name, inp_data in nstate.get("inputs", {}).items():
                    if inp_name in node.inputs:
                        node.inputs[inp_name].value = inp_data["value"]
                    else:
                        node.inputs.add(inp_name, None, None, inp_data["value"])

                if "state" in nstate:
                    node.state = nstate["state"]
                if "expanded" in nstate:
                    node.expanded = nstate["expanded"]

                node._parent_label = nstate.get("parent")
                node._graph = self
                temp_nodes[label] = node

        # ----------------------------------------------------------
        # Pass 2: establish parent relationships / build subgraphs
        #
        # New-format GroupNodes/WorkflowGroups: subgraph already built;
        # only clean up _parent_label on their children.
        # Old-format GroupNodes/WorkflowGroups: subgraph empty; insert
        # children whose _parent_label matches.
        # Plain nodes: wire into parent subgraph as before.
        # ----------------------------------------------------------

        # Children of new-format nodes are already placed — skip them
        # in the parent-wiring loop to avoid double-insertion.
        already_placed: set[str] = set()
        for grp_label in self_restored_new_format:
            grp_node = temp_nodes.get(grp_label)
            if grp_node is not None and isinstance(grp_node, GroupNode):
                for child_label in grp_node.subgraph.nodes:
                    already_placed.add(child_label)

        for label, node in temp_nodes.items():
            if label in already_placed:
                # Already inside a subgraph — just remove the temporary attr.
                if hasattr(node, "_parent_label"):
                    del node._parent_label
                continue

            parent_label = getattr(node, "_parent_label", None)

            if parent_label and parent_label in temp_nodes:
                parent_node = temp_nodes[parent_label]
                if isinstance(parent_node, GroupNode):
                    node.parent = parent_label
                    # For old-format groups the child is not yet in the
                    # subgraph; insert it.  For new-format groups the child
                    # IS already there (covered by already_placed above), so
                    # this branch is only reached for old-format children.
                    if label not in parent_node.subgraph.nodes:
                        parent_node.subgraph.nodes[label] = node
                    node._graph = parent_node.subgraph
                else:
                    node.parent = parent_label
            else:
                node.parent = None

            if hasattr(node, "_parent_label"):
                del node._parent_label

        # ----------------------------------------------------------
        # Pass 3: populate top-level nodes dict
        # Only nodes that have no parent belong at the top level.
        # Children (already_placed or placed by Pass 2) are excluded.
        # ----------------------------------------------------------
        for label, node in temp_nodes.items():
            if label in already_placed:
                continue
            if node.parent is None:
                self.nodes[label] = node
                node._graph = self

        # ----------------------------------------------------------
        # Pass 4: ensure all ports referenced by edges exist
        # ----------------------------------------------------------
        for edge_dict in state.get("edges", []):
            src_label = edge_dict["source"]
            src_handle = edge_dict["sourceHandle"]
            tgt_label = edge_dict["target"]
            tgt_handle = edge_dict["targetHandle"]

            src_node = temp_nodes.get(src_label)
            if src_node is not None and src_handle != "self":
                if src_handle not in src_node.outputs.ports:
                    src_node.outputs.add(src_handle)

            tgt_node = temp_nodes.get(tgt_label)
            if tgt_node is not None:
                tgt_port = tgt_node.inputs.ports.get(tgt_handle)
                if tgt_port is not None and is_port_list_port(tgt_port):
                    # Legacy or hand-edited state: a PortList declaration is a
                    # hidden bookkeeping port and can never be an edge target.
                    # Redirect to a fresh child so the edge stays meaningful
                    # instead of failing validate_gui_consistency later, which
                    # would make update_gui silently refuse to push.
                    new_handle = tgt_node.inputs.add_port_list_port(tgt_handle)
                    warnings.warn(
                        f"Edge {src_label}.{src_handle} -> "
                        f"{tgt_label}.{tgt_handle} targets a PortList "
                        f"declaration; redirected to new dynamic port "
                        f"'{new_handle}'.",
                        stacklevel=2,
                    )
                    # Pass 5 re-reads these dicts, so patch in place.
                    edge_dict["targetHandle"] = new_handle
                elif tgt_port is None:
                    tgt_node.inputs.add(tgt_handle)

        # ----------------------------------------------------------
        # Pass 5: route edges to the correct graph level
        # ----------------------------------------------------------
        def _child_to_group(node_label: str) -> str | None:
            """Return the parent group label if node lives in a subgraph."""
            n = temp_nodes.get(node_label)
            if n is None:
                return None
            p = getattr(n, "parent", None)
            return p if isinstance(p, str) else None

        for edge_dict in state.get("edges", []):
            src = edge_dict["source"]
            tgt = edge_dict["target"]
            src_handle = edge_dict.get("sourceHandle", "")
            tgt_handle = edge_dict.get("targetHandle", "")

            src_group = _child_to_group(src)
            tgt_group = _child_to_group(tgt)

            edge = Edge(
                source=src,
                sourceHandle=src_handle,
                target=tgt,
                targetHandle=tgt_handle,
            )

            if src_group is not None and src_group == tgt_group:
                # Internal edge — both endpoints are children of the same group.
                group_node = temp_nodes[src_group]
                group_node.subgraph.edges.append(edge)
            else:
                # Top-level edge (crosses a group boundary or has no group).
                self.edges.append(edge)

        # ----------------------------------------------------------
        # Pass 6: synchronise port values with their source ports
        # ----------------------------------------------------------
        def _sync_ports(graph: "Graph"):
            for edge in graph.edges:
                src_node = temp_nodes.get(edge.source)
                tgt_node = temp_nodes.get(edge.target)
                if src_node and tgt_node:
                    tgt_port = tgt_node.inputs.ports.get(edge.targetHandle)
                    if tgt_port is None:
                        continue
                    if edge.sourceHandle == "self":
                        tgt_port._value = src_node
                        tgt_port.ready = True
                        tgt_port._connected = True
                        tgt_port.connections = [
                            SimpleNamespace(owner=src_node, label=edge.sourceHandle)
                        ]
                    else:
                        src_port = src_node.outputs.ports.get(edge.sourceHandle)
                        if src_port and tgt_port:
                            tgt_port._value = src_port
                            tgt_port.ready = True
                            tgt_port._connected = True
                            tgt_port.connections = [
                                SimpleNamespace(owner=src_node, label=edge.sourceHandle)
                            ]

            for node in graph.nodes.values():
                if isinstance(node, GroupNode):
                    _sync_ports(node.subgraph)

        _sync_ports(self)

        # ----------------------------------------------------------
        # Pass 7: ensure all ports have _connected attribute initialized
        # Fix for AttributeError when hashing deserialized nodes:
        # Unconnected ports never get _connected set in Pass 6, causing
        # failures in node_to_jsongroup() which accesses port.connected
        # ----------------------------------------------------------
        def _ensure_connected_flag(graph: "Graph"):
            for node in graph.nodes.values():
                for port in node.inputs.ports.values():
                    if not hasattr(port, "_connected"):
                        port._connected = False
                for port in node.outputs.ports.values():
                    if not hasattr(port, "_connected"):
                        port._connected = False
            for node in graph.nodes.values():
                if isinstance(node, GroupNode):
                    _ensure_connected_flag(node.subgraph)

        _ensure_connected_flag(self)

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def save(self, path: str) -> None:
        """Save the graph to a JSON file at *path*."""

        def _json_converter(obj):
            if hasattr(obj, "tolist"):  # numpy arrays and scalars
                return obj.tolist()
            if isinstance(obj, (Node, Port)):
                return str(obj)
            raise TypeError(f"Object of type {type(obj)} is not JSON serializable")

        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.__getstate__(), f, indent=2, default=_json_converter)

    @classmethod
    def load(
        cls, path: str, force_module_reload: bool | None = None, db=None
    ) -> "Graph":
        """Load a graph from the JSON file at *path*."""
        with open(path, "r", encoding="utf-8") as f:
            state = json.load(f)
        graph = cls(force_module_reload=force_module_reload)
        graph.__setstate__(state)
        graph._db = db
        return graph

    def save_as_code(
        self,
        path,
        group_style: str = "decorator",
        inline_local_nodes: bool = True,
    ):
        """Write this graph as a .py workflow source file at *path*."""
        from pathlib import Path
        from .graph_to_workflow import graph_to_workflow_code

        p = Path(path)
        code = graph_to_workflow_code(
            self,
            workflow_name=self.label,
            group_style=group_style,
            inline_local_nodes=inline_local_nodes,
        )
        try:
            import black

            code = black.format_str(code, mode=black.Mode())
        except ImportError:
            pass
        p.write_text(code, encoding="utf-8")
        return p

    @classmethod
    def load_from_code(
        cls,
        path,
        force_module_reload: bool | None = None,
        db=None,
    ) -> "Graph":
        """Load a Graph from a .py workflow source file at *path*."""
        from pathlib import Path
        from .workflow_to_graph import workflow_code_to_graph

        code = Path(path).read_text(encoding="utf-8")
        graph = workflow_code_to_graph(code, force_module_reload=force_module_reload)
        graph._db = db
        return graph
