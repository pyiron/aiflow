# Grouping, Expansion, and Collapse in pyiron_aiflow

## Overview

The graph system in *pyiron_aiflow* allows nodes to be grouped into a single logical unit (`GroupNode`). This enables a cleaner UI representation and supports hierarchical graph structures. The core operations involved are:
- **`Graph.group_nodes`** – creates a `GroupNode` from a list of nodes.
- **`Graph.expand` / `expand_node`** – expands a collapsed group, exposing its internal nodes and edges.
- **`Graph.collapse` / `collapse_node`** – collapses an expanded group back to a single node.
- **`Graph.ungroup_node`** – permanently removes a group, reinserting its children.

## Relationship Between the Functions

| Function / Method | Purpose | Interaction |
|-------------------|---------|-------------|
| `Graph.group_nodes` | Builds a `GroupNode` containing selected nodes. Moves internal edges to a sub‑graph and rewires external edges to synthetic ports on the group node. | Initial step; after grouping the graph contains only the new group node (children live in `GroupNode.subgraph`). |
| `expand_node` (exposed as `Graph.expand`) | Inserts the children of a collapsed group back into the top‑level graph, restores internal edges, hidden edges, and rewires external edges back to the original child ports. | Inverse of collapse; the group node remains so it can be collapsed again later. |
| `collapse_node` (exposed as `Graph.collapse`) | Removes the children from the top‑level graph, deletes internal edges, and rewires external edges to the group node using synthetic ports. | Restores the state created by `group_nodes`. |
| `Graph.ungroup_node` | Deletes the `GroupNode` entirely, reinserting its children and all edges (including hidden ones). | Final removal of grouping. |

## Underlying Data Structures

### `GroupNode.subgraph`
- **Type**: `Graph`
- Holds the internal representation of the grouped nodes.
- Populated during `group_nodes` by adding each selected node to a freshly created `Graph` instance.
- Contains `subgraph.nodes` (a `NodesDict`) and `subgraph.edges` (`EdgeCollection`).
- Nodes are added **by reference** (no copies), preserving state.

### Hidden‑Edge List (`GroupNode._hidden_edges`)
- Dynamically attached list of `Edge` objects that were **not** moved to the sub‑graph because they involve a child that is itself a `GroupNode`.
- Stored on the `GroupNode` during grouping.
- Restored by `expand_node` to keep connections between nested groups.

### Synthetic Port Naming Convention
- Pattern: `<child_label>__<original_port_name>`
- Created in `group_nodes` when rewiring external edges to the group node.
- Guarantees unique port names on the group and encodes the original child and port.
- During collapse, the `__` delimiter is used to split the handle and re‑wire the edge back to the appropriate child.
- During expansion, the same convention is parsed to reconnect edges to child ports.

## How Grouping Works Step‑by‑Step
1. **Filter nodes** – child nodes of already‑selected groups are removed to avoid duplication.
2. **Validate** – ensure all nodes exist.
3. **Create sub‑graph** – add selected nodes to a new `Graph`.
4. **Move internal edges** – edges wholly inside the selection are moved to the sub‑graph; edges involving nested groups become *hidden edges*.
5. **Create `GroupNode`** – generate a deterministic name if none provided, attach the sub‑graph and hidden edges.
6. **Rewire external edges** – replace source/target with the group name and synthetic port handles.
7. **Set parent references** – children’ `parent` points to the new group.
8. **Add group node** – insert the `GroupNode` into the top‑level graph.

## Expansion / Collapse Cycle
- **Expand**: children re‑appear in `graph.nodes`, internal edges and hidden edges are added back, synthetic ports are parsed to reconnect external edges.
- **Collapse**: children are removed, internal edges are discarded, external edges are rewired to the group using synthetic ports, hidden edges remain stored on the group.

---

*This document summarises the key concepts of grouping, expansion, and collapse within the graph subsystem of pyiron_aiflow.*

