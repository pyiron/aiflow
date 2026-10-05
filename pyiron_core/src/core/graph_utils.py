"""
Utility functions for visual expansion and collapse of GroupNode instances.
"""

from typing import TYPE_CHECKING, Optional, Tuple

if TYPE_CHECKING:
    from .graph import Graph
from .node import GroupNode
from .edge import Edge


def _find_node_and_graph(
    graph: "Graph",
    node_label: str,
) -> Tuple[Optional["GroupNode"], Optional["Graph"]]:
    """
    Search for a node by label in the top-level graph and recursively
    inside all expanded GroupNode subgraphs.

    Returns
    -------
    (node, host_graph)
        The node and the Graph it directly lives in, or (None, None).
    """
    # Check top-level first
    node = graph.nodes.get(node_label)
    if node is not None:
        return node, graph

    # Search inside ALL GroupNode subgraphs (not just expanded ones),
    # because we need to find collapsed nested groups too.
    for n in graph.nodes.values():
        if isinstance(n, GroupNode):
            result_node = n.subgraph.nodes.get(node_label)
            if result_node is not None:
                return result_node, n.subgraph
            # Recurse deeper
            result_node, result_graph = _find_node_and_graph(n.subgraph, node_label)
            if result_node is not None:
                return result_node, result_graph

    return None, None


def expand_node(graph: "Graph", group_label: str):
    """
    Expand a GroupNode by making its child nodes visible in the top-level
    graph and restoring internal edges.

    Children are always added to the TOP-LEVEL graph regardless of nesting
    depth so that _nodes_to_gui and _edges_to_gui can find them.

    Works for both top-level GroupNodes and GroupNodes nested inside an
    already-expanded parent.

    Raises
    ------
    ValueError
        If a child's label is already taken at the top level by a different
        node.  Children are inlined *by label*, so such a child could not be
        added and its edges would be read as the existing node's — the group
        would appear to feed its own children.  Worse, the later
        :func:`collapse_node` removes every child label from the top-level
        graph, so a label shared with the group node itself (or with a
        neighbour) deletes that node and leaves its edges without a source.
        Refusing here keeps a confusing canvas from becoming a broken one.
    """
    # Find the GroupNode at any nesting level
    group_node, _host = _find_node_and_graph(graph, group_label)

    if group_node is None:
        raise ValueError(f"Group node '{group_label}' not found in graph")
    if not isinstance(group_node, GroupNode):
        raise TypeError(f"Node '{group_label}' is not a GroupNode")

    # Identity, not membership: re-expanding a group, or expanding one nested
    # in an already-expanded parent, legitimately finds its own children up
    # here already.  Only a *different* node under the same label is a clash.
    clashes = sorted(
        child.label
        for child in group_node.subgraph.nodes.values()
        if graph.nodes.get(child.label) not in (None, child)
    )
    if clashes:
        raise ValueError(
            f"Cannot expand '{group_label}': it contains "
            f"{'a node' if len(clashes) == 1 else 'nodes'} labelled "
            f"{', '.join(repr(c) for c in clashes)}, which would shadow the "
            f"node{'' if len(clashes) == 1 else 's'} of that name already in "
            f"the graph.  Rename one side so the labels are unique."
        )

    group_node.expanded = True

    # Add child nodes to the TOP-LEVEL graph
    for child in group_node.subgraph.nodes.values():
        if child.label not in graph.nodes:
            graph.nodes[child.label] = child
        child.parent = group_node  # GroupNode object for GUI parentId resolution

    # Add internal edges to the TOP-LEVEL graph (avoid duplicates)
    for edge in group_node.subgraph.edges:
        exists = any(
            e.source == edge.source
            and e.sourceHandle == edge.sourceHandle
            and e.target == edge.target
            and e.targetHandle == edge.targetHandle
            for e in graph.edges
        )
        if not exists:
            graph.edges.append(edge)

    # Re-add any hidden edges stored during grouping
    for edge in getattr(group_node, "_hidden_edges", []):
        exists = any(
            e.source == edge.source
            and e.sourceHandle == edge.sourceHandle
            and e.target == edge.target
            and e.targetHandle == edge.targetHandle
            for e in graph.edges
        )
        if not exists:
            graph.edges.append(edge)


def collapse_node(graph: "Graph", group_label: str):
    """
    Collapse an expanded GroupNode back to its grouped state.

    Removes children from the TOP-LEVEL graph. Recursively collapses any
    expanded nested GroupNodes first so no grandchildren are left orphaned.
    """
    group_node, _host = _find_node_and_graph(graph, group_label)

    if group_node is None:
        raise ValueError(f"Group node '{group_label}' not found in graph")
    if not isinstance(group_node, GroupNode):
        raise TypeError(f"Node '{group_label}' is not a GroupNode")

    # Recursively collapse any expanded children first so their nodes
    # are removed from the top-level graph before we remove the children.
    for child in list(group_node.subgraph.nodes.values()):
        if isinstance(child, GroupNode) and getattr(child, "expanded", False):
            collapse_node(graph, child.label)

    group_node.expanded = False
    child_labels = set(group_node.subgraph.nodes.keys())

    # Remove internal edges (between children) from the TOP-LEVEL graph
    internal_edges = [
        e
        for e in list(graph.edges)
        if e.source in child_labels and e.target in child_labels
    ]
    for edge in internal_edges:
        graph.edges.remove(edge)

    # Remove child nodes from the TOP-LEVEL graph
    for child_label in child_labels:
        graph.nodes.pop(child_label, None)

    # Reset parent references to string label (single-residency convention)
    for child in group_node.subgraph.nodes.values():
        child.parent = group_label
