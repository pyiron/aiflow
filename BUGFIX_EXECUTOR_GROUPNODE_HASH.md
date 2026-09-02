# Executor GroupNode Hash Bug — Context & Planned Fix

## Branch

`fix/executor-db-column` (on `JNmpi/pyiron_aiflow`)

---

## Related prior work — executor resource injection

**Branch / PR:** `executor_resource_injection` → open PR on `JNmpi/pyiron_aiflow`

When a node function declares parameters whose names match executor resource
kwargs (e.g. `threads_per_core`, `partition`, `run_time_max`), the aiflow
execution layer injects those values from the connected executor into the
function call. This is how `RunLammpsBasae`'s `threads_per_core` parameter
(and `RunLammpsCalculation`'s `executor` parameter) actually receive their
runtime values from a `SlurmClusterExecutor`.

That fix is **complementary** to the current DB work:
- `executor_resource_injection` — makes the executor work correctly **at runtime**
  by matching and injecting resource kwargs into the function.
- `fix/executor-db-column` (this branch) — makes the executor node **visible in
  the database** and **restorable** via `GetUpstreamGraph`, so the full
  provenance chain (including which executor ran a node) is recoverable.

The two PRs are independent and do not conflict.

---

## What has already been implemented

### Phase 1 — Store side: populate `executor` column

**File:** `pyiron_database/src/pyiron_database/instance_database/node.py`
**Function:** `store_node_in_database`

When a node has an `executor` input port (dynamically added via the GUI's
`toggle_reserved_port` command — the port is NOT part of the function
signature), the hash of the upstream executor node is stored in the
`NodeData.executor` column:

```python
executor_hash: str | None = None
_executor_port = node.inputs.ports.get("executor")
if _executor_port is not None:
    _executor_connections = getattr(_executor_port, "connections", [])
    if _executor_connections:
        try:
            executor_hash = get_hash(_executor_connections[0].owner)
        except Exception:
            pass
```

This is stored in `NodeData(executor=executor_hash, ...)`.

### Phase 2 — Restore side: wire executor branch in `GetUpstreamGraph`

**File:** `pyiron_database/src/pyiron_database/instance_database/node.py`
**Function:** `restore_node_from_database`

After all regular `connected_inputs` are processed, the executor branch is
restored separately (because the executor port is a reserved port excluded from
`connected_inputs`):

```python
if getattr(db_result, "executor", None):
    try:
        executor_node, parent = restore_node_from_database(
            db, db_result.executor, parent, verbose, _seen
        )
        executor_out_ports = list(executor_node.outputs.ports.keys())
        if executor_out_ports:
            if "executor" not in node.inputs.ports:
                node.inputs.add(
                    "executor",
                    port_type=object,
                    default=None,
                    value=None,
                    has_explicit_default=True,
                )
            parent.add_edge(Edge(
                target=node.label,
                targetHandle="executor",
                source=executor_node.label,
                sourceHandle=executor_out_ports[0],
            ))
    except Exception as _exc:
        if verbose:
            print(f"  [DB] Warning: could not restore executor branch: {_exc}")
```

Key detail: the executor port is added dynamically with `node.inputs.add(...)`
if it is absent (it won't be present on a freshly-instantiated node whose
function signature doesn't declare `executor`).

**Confirmed working** for the simple case: SlurmExecutor connected directly to
RunLammpsBasae's executor port → hash stored correctly → restore wires
SlurmExecutor back.

---

## New bug discovered — GroupNode executor not restored as GroupNode

### Symptom

When the user creates a **GroupNode** wrapping SlurmExecutor +
SlurmAdvancedSettings in the GUI and connects it to RunLammpsBasae's executor
port, `GetUpstreamGraph` restores SlurmExecutor and SlurmAdvancedSettings as
**individual top-level nodes** instead of restoring the GroupNode.

The GroupNode IS present in the database (stored by `store_input_nodes_recursively`),
but the `executor` column for RunLammpsBasae does not reference it.

### Root cause — store side

In `store_node_in_database`, the executor hash is computed as:

```python
executor_hash = get_hash(_executor_connections[0].owner)
```

`_executor_connections[0]` is the GroupNode's **output port** that feeds into
RunLammpsBasae's executor input. GroupNode output ports are proxy ports whose
`.owner` is the **internal source node** (SlurmExecutor), not the GroupNode
wrapper itself.

So `executor_hash = get_hash(SlurmExecutor)`, not `get_hash(GroupNode)`.

On restore: `restore_node_from_database(db, slurm_executor_hash)` is called →
SlurmExecutor is restored → its `connected_inputs` pulls in SlurmAdvancedSettings
→ both appear as top-level nodes. GroupNode is bypassed entirely.

### Why the other GroupNode (LammpsMiniimze) is unaffected

`LammpsMiniimze` is restored through the normal `connected_inputs` loop, not
through the executor branch. Its external inputs (`io_bundle`, `potential`, etc.)
are correctly listed in `connected_inputs` and restored as top-level nodes. The
executor GroupNode issue is isolated to the `executor` column hash computation.

---

## Planned fix — store side

**File:** `pyiron_database/src/pyiron_database/instance_database/node.py`
**Function:** `store_node_in_database`

After resolving the `_src_owner` from the port connection, walk the parent graph
to check whether that owner is an internal node of some GroupNode. If so,
substitute the GroupNode:

```python
executor_hash: str | None = None
_executor_port = node.inputs.ports.get("executor")
if _executor_port is not None:
    _executor_connections = getattr(_executor_port, "connections", [])
    if _executor_connections:
        try:
            _src_owner = _executor_connections[0].owner
            # If the source port's owner is a node inside a GroupNode's subgraph,
            # use the GroupNode itself so the whole group is addressable from the DB.
            _parent_graph = getattr(node, "_graph", None)
            if _parent_graph is not None:
                for _candidate in _parent_graph.nodes.values():
                    _sub = getattr(_candidate, "subgraph", None)
                    if _sub is not None and _src_owner.label in getattr(_sub, "nodes", {}):
                        _src_owner = _candidate
                        break
            executor_hash = get_hash(_src_owner)
        except Exception:
            pass
```

### Why this is safe

- If the executor is a plain node (SlurmExecutor directly, no GroupNode wrapper),
  no GroupNode candidate will match, `_src_owner` stays as-is, behavior unchanged.
- If the executor is a GroupNode, `_src_owner` is replaced with the GroupNode
  and its hash is stored instead of the internal node's hash.
- Restore side: `restore_node_from_database(db, groupnode_hash)` is called →
  GroupNode is reconstructed via `__setstate__` → GroupNode appears in the
  restored graph as a single node, as expected.

---

## Files touched so far in this branch

| File | Change |
|------|--------|
| `pyiron_database/src/pyiron_database/instance_database/node.py` | Store: executor hash in `NodeData`; Restore: executor branch wiring + dynamic port add |
| `pyironflow/src/pyironflow/flow_widget.py` | `_push_db_data`: add `executor` field to DB panel rows |
| `pyironflow/js/types.ts` | `DbRow` interface: add `executor: string` |
| `pyironflow/js/DatabasePanel.tsx` | Add executor column to COLUMNS, DEFAULT_WIDTHS, and row rendering |

## Still TODO

1. Apply the GroupNode hash fix above to `store_node_in_database`.
2. Rebuild JS bundle after the TypeScript changes to `DatabasePanel.tsx` / `types.ts`:
   ```bash
   cd pyironflow
   node_modules/.bin/esbuild js/widget.tsx --minify --format=esm --bundle \
     --outdir=src/pyironflow/static \
     --loader:.css=text --loader:.svg=dataurl --loader:.jpg=dataurl
   ```
3. Add unit tests covering:
   - Simple executor (SlurmExecutor directly) store/restore roundtrip
   - GroupNode executor store/restore roundtrip (the new bug)
   - Executor port dynamically added during restore when absent from function sig
4. Open PR to `JNmpi/pyiron_aiflow` from `fix/executor-db-column`.
5. **Toggle to record workflow to database** — add a UI control (or node parameter)
   that lets the user opt in/out of writing node results to the database at run time,
   without having to wire a `store` port manually on every node.
6. **GroupNode executor not used — executes live instead** — investigate why a
   GroupNode connected to a node's `executor` port does not route execution through
   the executor (e.g. `SlurmClusterExecutor` inside a GroupNode); the node runs
   in-process instead. Likely the executor injection logic in the aiflow execution
   layer does not unwrap GroupNode boundary ports to reach the inner executor object.
