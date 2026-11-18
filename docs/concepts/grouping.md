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
| `Graph.group_nodes` | Builds a `GroupNode` containing selected nodes. Moves internal edges to a sub‑graph and rewires external edges to boundary ports on the group node. | Initial step; after grouping the selected nodes are replaced by the new group node (children live in `GroupNode.subgraph`). |
| `expand_node` (exposed as `Graph.expand`) | Inserts the children of a collapsed group back into the top‑level graph and restores internal edges. | Inverse of collapse; the group node remains so it can be collapsed again later. |
| `collapse_node` (exposed as `Graph.collapse`) | Removes the children from the top‑level graph, collapsing expanded nested groups first. | Restores the state created by `group_nodes`. |
| `Graph.ungroup_node` | Deletes the `GroupNode` entirely, reinserting its children and rewiring its boundary edges to them.  Works on a collapsed or an expanded group. | Final removal of grouping. |

## Underlying Data Structures

### `GroupNode.subgraph`
- **Type**: `Graph`
- Holds the internal representation of the grouped nodes.
- Populated during `group_nodes` by moving each selected node out of the top‑level graph into a freshly created `Graph` instance.
- Contains `subgraph.nodes` (a `NodesDict`) and `subgraph.edges` (`EdgeCollection`).
- Nodes are added **by reference** (no copies), preserving state.

### Boundary Ports
- Every port on the group's surface is recorded as a `BoundaryPort`: the group port's name, plus the label and port of the child it connects to.
- **Naming:** a boundary port takes the child port's own label when that name is still free on the group; otherwise `<child_label>__<port_label>`, and then an integer suffix.
- Ungrouping rewires edges from this record, not by parsing the port name.
- Besides the ports wired by cross‑group edges, grouping exposes the child inputs that need a value (no default, or a value changed from the default; every unconnected input with `expose_all_inputs=True`) and the outputs of the topologically last child.

## How Grouping Works Step‑by‑Step
1. **Collapse** any expanded groups in the selection.
2. **Validate** – every node must exist at the top level, and the group name must be free.  Without a name, the group is called `group_<sorted labels>`.
3. **Create sub‑graph** – move the selected nodes into a new `Graph`; each child's `parent` becomes the group's label.
4. **Move internal edges** – edges with both ends inside the selection move to the sub‑graph.
5. **Create `GroupNode`** and rewire the cross‑group edges to its boundary ports.
6. **Expose** the remaining input and output ports (see above).
7. **Add group node** – insert the `GroupNode` into the top‑level graph.

## Expansion / Collapse Cycle
- **Expand**: children re‑appear in `graph.nodes` next to the group node, and the internal edges are added back.
- **Collapse**: children are removed from `graph.nodes` again; they and their internal edges stay in `GroupNode.subgraph`.

---

*This document summarises the key concepts of grouping, expansion, and collapse within the graph subsystem of pyiron_aiflow.*
