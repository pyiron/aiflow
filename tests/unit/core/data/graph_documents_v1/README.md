# Version-1 graph documents (frozen)

These JSON files were written by `Graph.save` (and, for `omitted.json` and
`group_document.json`, by `Graph.to_dict` and `GroupNode.to_dict`, i.e.
`group_to_dict`) at commit `dddeeace85a414563e1a2d804f3d091601d747a9`.  They are
saved files as users have them, and every later version of aiflow must keep
loading them (`tests/unit/core/test_graph_serialization.py`).

They are frozen data: **never regenerate or edit them.**  A change to the save
format adds a new directory of documents; it does not touch these.

| File | What it holds |
|---|---|
| `chain.json` | two function nodes and an edge |
| `nested_groups.json` | a group nested in a group, with its own defaults and call-site values, and a multi-output group feeding a node |
| `port_lists.json` | `PortList` ports on a node and on a group |
| `isolate.json` | a node whose `isolate` was switched on (version 1 does not record it) |
| `force_module_reload.json` | a graph with `force_module_reload` set to `true` |
| `node_port.json` | a group with a port of type `Node`, fed by a node reference; version 1 wrote that type as the bare string `"Node"` |
| `omitted.json` | a value JSON cannot hold, listed under `"omitted"` |
| `group_document.json` | a group saved by itself, as the database stores it (`"format": "aiflow.group"`) |

The node types are in `tests/unit/fixtures/nodes.py` and `future_nodes.py`.  The documents name
them by module and name, and record the groups' source and version, so those
fixtures must keep their names, signatures and bodies: a change there makes
these files fail to load for a reason that has nothing to do with the format.
