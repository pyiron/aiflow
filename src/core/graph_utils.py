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
    Expand a GroupNode by adding its child nodes and the internal edges of its subgraph
    to the main graph while keeping the GroupNode itself. Child nodes are added by reference
    (no copies) and their ``parent`` attribute is set to the GroupNode. All internal edges
    are also added to the main graph. Any external edges that were previously rewired to the
    GroupNode are rewired back to the appropriate child node ports.
    """
    # Retrieve the GroupNode object from the graph using the provided label,
    # bypassing the NodesDict __contains__ logic which may hide nested groups.
    group_node = graph.nodes.get(group_label)
    if group_node is None:
        raise ValueError(f"Group node '{group_label}' not found in graph")
    if not isinstance(group_node, GroupNode):
        raise TypeError(f"Node '{group_label}' is not a GroupNode")
    group_node.expanded = True

    # Add child nodes to the main graph (by reference) and set proper parent
    for child in group_node.subgraph.nodes.values():
        if child.label not in graph.nodes:
            graph.nodes[child.label] = child
        # Store parent as the GroupNode object for correct parent reference handling
        child.parent = group_node

    # Add internal edges from the subgraph to the main graph (avoid duplicates)
    for edge in group_node.subgraph.edges:
        exists = any(
            e.source == edge.source and
            e.sourceHandle == edge.sourceHandle and
            e.target == edge.target and
            e.targetHandle == edge.targetHandle
            for e in graph.edges
        )
        if not exists:
            graph.edges.append(edge)

    # Re‑add any hidden edges that were stored during grouping (e.g., edges involving
    # child GroupNodes). These edges were removed from the graph and kept on the
    # GroupNode as ``_hidden_edges``. Restoring them ensures nested group expansion
    # correctly restores external connections.
    hidden_edges = getattr(group_node, "_hidden_edges", [])
    for edge in hidden_edges:
        exists = any(
            e.source == edge.source and
            e.sourceHandle == edge.sourceHandle and
            e.target == edge.target and
            e.targetHandle == edge.targetHandle
            for e in graph.edges
        )
        if not exists:
            graph.edges.append(edge)

    # Rewire external edges that were connected to the GroupNode back to child ports
    for edge in list(graph.edges):
        if edge.source == group_node.label and '__' in edge.sourceHandle:
            child_label, port = edge.sourceHandle.split('__', 1)
            edge.source = child_label
            edge.sourceHandle = port
        if edge.target == group_node.label and '__' in edge.targetHandle:
            child_label, port = edge.targetHandle.split('__', 1)
            edge.target = child_label
            edge.targetHandle = port

def collapse_node(graph: "Graph", group_label: str):
    """
    Collapse an expanded GroupNode back to its original grouped state.
    Child nodes are removed from the main graph, and all internal edges
    between child nodes are removed. No collapsed edge is created; any
    external edges are rewired back to the group node.
    """
    if group_label not in graph.nodes:
        raise ValueError(f"Group node '{group_label}' not found")
    group_node = graph.nodes[group_label]
    if not isinstance(group_node, GroupNode):
        raise TypeError(f"Node '{group_label}' is not a GroupNode")
    group_node.expanded = False

    child_labels = set(group_node.subgraph.nodes.keys())

    # Remove all internal edges between child nodes
    internal_edges = [
        edge for edge in list(graph.edges)
        if edge.source in child_labels and edge.target in child_labels
    ]
    for edge in internal_edges:
        graph.edges.remove(edge)

    # Rewire any external edges that were pointing to child nodes back to the group node
    for edge in list(graph.edges):
        # Rewire edges where the source is a child node and the target is NOT a child node
        if edge.source in child_labels and edge.target not in child_labels:
            child = edge.source
            edge.source = group_node.label
            edge.sourceHandle = f"{child}__{edge.sourceHandle}"
        # Rewire edges where the target is a child node, the source is NOT a child node,
        # and the source is not already the group node (to avoid re‑rewiring internal edges)
        if (
            edge.target in child_labels
            and edge.source not in child_labels
            and edge.source != group_node.label
        ):
            child = edge.target
            edge.target = group_node.label
            edge.targetHandle = f"{child}__{edge.targetHandle}"
    
    # NOTE: Previously, unused group ports were removed here.
    # This caused validation failures after expanding and collapsing
    # because ports required for rewired edges (e.g., 'repeat_1__structure')
    # were deleted before the edges were re‑attached.
    # The cleanup has been disabled to preserve all ports added during grouping,
    # ensuring that validation can locate the necessary handles.
    # Remove child nodes from the main graph (they remain in the subgraph)
    for child_label in child_labels:
        # Use pop to safely remove child nodes without raising if missing
        graph.nodes.pop(child_label, None)
