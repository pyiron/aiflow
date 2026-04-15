"""
Utility functions for visual expansion and collapse of GroupNode instances.
"""

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .graph import Graph
from .node import GroupNode
from .edge import Edge


def expand_node(graph: "Graph", group_label: str):
    """
    Expand a GroupNode by making its child nodes visible in the main graph
    and restoring internal edges.  Uses BoundaryPort metadata for rewiring
    (no legacy '__' string splitting).
    """
    group_node = graph.nodes.get(group_label)
    if group_node is None:
        raise ValueError(f"Group node '{group_label}' not found in graph")
    if not isinstance(group_node, GroupNode):
        raise TypeError(f"Node '{group_label}' is not a GroupNode")

    group_node.expanded = True

    # ── 1. Register child nodes in the top-level graph ──────────────────
    for child in group_node.subgraph.nodes.values():
        if child.label not in graph.nodes:
            graph.nodes[child.label] = child
        child.parent = group_node   # GroupNode object reference for GUI

    # ── 2. Add internal subgraph edges (avoid duplicates) ────────────────
    for edge in group_node.subgraph.edges:
        exists = any(
            e.source      == edge.source      and
            e.sourceHandle == edge.sourceHandle and
            e.target      == edge.target      and
            e.targetHandle == edge.targetHandle
            for e in graph.edges
        )
        if not exists:
            graph.edges.append(edge)

    # ── 3. Rewire boundary edges using BoundaryPort metadata ─────────────
    #
    # External edges currently point to the group node's boundary ports,
    # e.g.  source=preprocessing, sourceHandle=mean
    # They must stay AS IS — the proxy nodes will bridge the gap visually.
    # We do NOT rewire in expand_node anymore; the proxy nodes + synthetic
    # edges in _nodes_to_gui / _edges_to_gui handle the visual bridge.
    #
    # However, we DO need to re-add any hidden edges stored during grouping.
    hidden_edges = getattr(group_node, "_hidden_edges", [])
    for edge in hidden_edges:
        exists = any(
            e.source      == edge.source      and
            e.sourceHandle == edge.sourceHandle and
            e.target      == edge.target      and
            e.targetHandle == edge.targetHandle
            for e in graph.edges
        )
        if not exists:
            graph.edges.append(edge)


def collapse_node(graph: "Graph", group_label: str):
    """
    Collapse an expanded GroupNode.  Uses BoundaryPort metadata — no '__'
    string splitting.
    """
    if group_label not in graph.nodes:
        raise ValueError(f"Group node '{group_label}' not found")
    group_node = graph.nodes[group_label]
    if not isinstance(group_node, GroupNode):
        raise TypeError(f"Node '{group_label}' is not a GroupNode")

    group_node.expanded = False
    child_labels = set(group_node.subgraph.nodes.keys())

    # ── Remove internal edges between child nodes ────────────────────────
    internal_edges = [
        e for e in list(graph.edges)
        if e.source in child_labels and e.target in child_labels
    ]
    for edge in internal_edges:
        graph.edges.remove(edge)

    # ── External edges referencing child nodes are already correctly ─────
    # pointing at the group node's boundary ports (they were rewired during
    # group_nodes() and never changed during expand_node).  Nothing to do.

    # ── Remove child nodes from the top-level dict ───────────────────────
    for child_label in child_labels:
        graph.nodes.pop(child_label, None)
        # Reset parent to string label (single-residency convention)

    for child in group_node.subgraph.nodes.values():
        child.parent = group_label