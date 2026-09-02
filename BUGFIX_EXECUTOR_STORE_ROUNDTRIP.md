# Bug Fix: Executor Recording and Roundtrip Hash Verification

## Summary

When `RunLammpsBasae` was launched with `executor=wf.SlurmExecutor` and `store=True`,
four distinct bugs prevented the node from being correctly recorded in the database and
from passing the post-storage roundtrip hash verification. Each bug, its root cause, the
fix applied, and the justification for where the fix lives are described below.

---

## Phase 0 — Double-import mismatch in the notebook

**Symptom**
```
db_open_workflow: add_node: node must be of type Node
but is <class 'core.node.LammpsInit'>
```

**Root cause**  
The notebook imported `pyiron_database` before the local `pyiron_core/src` path was
prepended to `sys.path`. Python cached the system-installed `core` module. When the local
copy was subsequently imported (e.g. via `from pyiron_nodes... import LammpsInit`), a
different `core.node.Node` base class was in scope. The `isinstance(node, Node)` check
inside `pyiron_database` then failed because it compared against the wrong class object.

**Fix**  
Reordered the notebook cells: `sys.path.insert(0, ...)` for both `pyiron_core/src` and
`pyiron_database/src` placed unconditionally before the first import of any package from
those directories.

**Level**  
Notebook / user configuration. No package code changed.

---

## Bug 1 — JSON serialization crash: `SlurmClusterExecutor` not serializable

**Symptom**
```
TypeError: Object of type SlurmClusterExecutor is not JSON serializable
```
`RunLammpsBasae` was silently never written to the database.

**Root cause**  
`store_node_in_database` collected reserved-port values (including `executor`) into a
single `_reserved_vals` dict and called `json.dumps` on it. When `executor` held a live
`SlurmClusterExecutor` object, `json.dumps` crashed. The exception was caught by
`Graph._handle_node_storage` and logged as a warning, leaving no DB entry.

**Fix — package level**  
`pyiron_database/src/pyiron_database/instance_database/node.py`,
`store_node_in_database`:

Split the reserved-port loop into two dicts:
- `_reserved_vals`: primitives only (`bool`, `int`, `float`, `str`, `None`). Written
  under `"reserved_inputs"` in the `definition` JSON — survives restore.
- `_provenance_vals`: everything else. Written under `"resource_provenance"` as a
  JSON-safe dict containing the type name, source node label, source node hash, and
  source port label. Provides audit traceability without attempting to serialize the
  live object.

A helper `_provenance_for_port` was added to build the provenance record by walking
`port.connections[0]` to find the source node.

**Why this cannot be fixed at the node level**  
`store_node_in_database` is entirely internal to `pyiron_database`. Node functions
(decorated with `@as_function_node` or `@group_node`) have no hook into the
serialization path. The only place this logic can be changed is in the package.

---

## Bug 2 — Roundtrip mismatch: `executor` port leaked into `connected_inputs`

**Symptom**
```
ValueError: Roundtrip hash mismatch for 'RunLammpsBasae':
  node.connected_inputs "['io_bundle', 'executor']" != "['io_bundle']"
```

**Root cause**  
`node_to_jsongroup` built `connected_inputs` from all ports where `input.connected` was
`True`. The `executor` port was connected (to `SlurmExecutor`) and therefore included.
But `executor` is a reserved port: it is excluded from the hash inputs and is never
reconnected by `restore_node_from_database`. So the stored `connected_inputs` contained
`"executor"` while the restored node's `connected_inputs` did not, making the hashes
diverge immediately.

**Fix — package level**  
`pyiron_database/src/pyiron_database/instance_database/node.py`,
`node_to_jsongroup`:

Added a filter so that any port whose label is in `RESERVED_PORTS` (`{"store",
"executor", "debug"}`) is excluded from the `connected_inputs` list:

```python
connected_inputs = [
    input.label for input in node.inputs
    if input.connected and input.label not in _HASH_EXCLUDED_PORTS_ci
]
```

**Why this cannot be fixed at the node level**  
`node_to_jsongroup` and the `connected_inputs` list it produces are entirely within
`pyiron_database`. Node authors have no mechanism to influence which ports end up in
that list.

---

## Bug 3 — `io_bundle` mutation across node boundaries (deepcopy)

**Symptom**  
Potential hash instability: `AssembleLammpsInput` (inside the `LammpsMiniimze` group
node) mutated the `LammpsIOBundle` object it received in-place. Because Python passes
mutable objects by reference, this mutation propagated to any other node holding a
reference to the same `io_bundle` object.

**Fix — node level**  
`pyiron_nodes/atomistic/engine/lammps.py` — `RunLammpsBasae`:
```python
import copy
io_bundle2 = copy.deepcopy(io_bundle)
```

`pyiron_nodes/atomistic/engine/lammps_input.py` — `AssembleLammpsInput` and
`SetLammpsInputString`:
```python
import copy
io_bundle = copy.deepcopy(io_bundle)
```

**Was this strictly necessary for the roundtrip fix?**  
No — and this is important. Node hashes are computed from *input* ports, not outputs. The
hash of `CreateLammpsStructure` depends on its inputs (`structure`, `potential`,
`working_directory`), none of which change when `AssembleLammpsInput` mutates the
`LammpsIOBundle` that `CreateLammpsStructure` produced as output. Therefore, io_bundle
mutation does not propagate into any upstream node's hash.

The deepcopy changes are correct coding practice (each node works on its own copy,
preventing unintended side-effects in multi-stage pipelines) but they did not resolve the
roundtrip error. The roundtrip error persisted after these changes until Bug 4 was fixed.

**Why the fix is at the node level**  
The mutation is inside the node function bodies — exactly the right place to add the
defensive copy. The `@as_function_node` decorator and the package provide no automatic
isolation of mutable arguments, so this is the node author's responsibility.

---

## Bug 4 — `GroupNode._module_path` not restored in `__setstate__` (root cause of roundtrip failure)

**Symptom**
```
ValueError: Roundtrip hash mismatch for 'RunLammpsBasae':
  stored hash:   1d13bc7b...
  restored hash: 85106d84...
  inputs.io_bundle '1d13bc7b...@io_bundle' != '85106d84...@io_bundle'
```

**Root cause — step by step**

1. The hash of `RunLammpsBasae.inputs.io_bundle` is stored as
   `get_hash(LammpsMiniimze) + "@io_bundle"`.

2. Roundtrip verification calls `restore_node_from_database` for `RunLammpsBasae`,
   which recursively restores `LammpsMiniimze` from the database.

3. To restore a `GroupNode`, `restore_node_from_database` does:
   ```python
   node = object.__new__(GroupNode)          # bare allocation — no __init__
   node.__setstate__(json.loads(definition)) # populate from stored state
   ```

4. `GroupNode.__setstate__` calls `GroupNode.__init__` to set up registries and
   boundary maps. Inside `__init__`, the following line runs:
   ```python
   self._module_path = f"{_cls_module}.{self.__class__.__name__}"
   ```
   Because `self.__class__` is the base `GroupNode` class (not the user-defined
   `LammpsMiniimze` subclass), this sets:
   ```
   _module_path = "core.node.GroupNode"
   ```

5. `_module_path` is **never subsequently overwritten** in `__setstate__`. The stored
   value (`"__main__.LammpsMiniimze"`, saved as `"type"` in `__getstate__`) is
   silently ignored.

6. `node_to_jsongroup` reads `_module_path` to derive `qualname` and `module`:
   - Live node: `qualname = "LammpsMiniimze"`, `module = "__main__"`
   - Restored node: `qualname = "GroupNode"`, `module = "core.node"`

7. These two fields are part of the hashed JSON. Different values → different hashes
   → `get_hash(restored_LammpsMiniimze) ≠ get_hash(live_LammpsMiniimze)` → the
   `io_bundle` reference in `RunLammpsBasae` resolves to the wrong hash → roundtrip
   fails.

**Fix — package level**  
`pyiron_core/src/core/node.py`, `GroupNode.__setstate__`, immediately after the
`GroupNode.__init__` call:

```python
GroupNode.__init__(self, label=state["label"], subgraph=subgraph)

# __init__ computes _module_path from self.__class__, which is the base
# GroupNode class (e.g. "core.node.GroupNode") when restored via
# object.__new__(GroupNode).  Overwrite with the original path recorded
# at construction time (e.g. "__main__.LammpsMiniimze") so that
# node_to_jsongroup produces the correct qualname/module and the hash
# matches the one computed from the live node.
if "type" in state:
    self._module_path = state["type"]
```

`__getstate__` already serializes `self._module_path` under the key `"type"` (line 1587),
so the stored value is always available. This single-line restore is all that was missing.

**Why this cannot be fixed at the node level**

There are three independent reasons:

1. **No hook exists.** `GroupNode.__setstate__` is called entirely inside
   `restore_node_from_database` in `pyiron_database`. Node factory functions
   (`@group_node` decorated functions like `LammpsMiniimze`) are not involved in
   the restore path at all. There is no callback, `__init_subclass__`, or
   metaclass hook that would allow a user-defined group node to inject code into
   `__setstate__`.

2. **Bare allocation bypasses user subclasses.** The restore path does
   `object.__new__(GroupNode)` — hardcoded to the base class. Even if a user
   created a proper Python subclass of `GroupNode` with a corrected `__setstate__`,
   that subclass would never be instantiated during restore.

3. **The bug is in the framework's own serialization contract.** `__getstate__`
   faithfully records `_module_path` under `"type"`. `__setstate__` is the function
   responsible for restoring from that record — and it failed to do so. This is a
   framework-internal contract between `__getstate__` and `__setstate__` that only
   the package maintainer can close.

---

## Files changed

| File | Change |
|---|---|
| `pyiron_database/src/pyiron_database/instance_database/node.py` | Bug 1: `_provenance_vals` split + `_provenance_for_port` helper |
| `pyiron_database/src/pyiron_database/instance_database/node.py` | Bug 2: Exclude `RESERVED_PORTS` from `connected_inputs` in `node_to_jsongroup` |
| `pyiron_nodes/atomistic/engine/lammps.py` | Bug 3: `deepcopy(io_bundle)` in `RunLammpsBasae` |
| `pyiron_nodes/atomistic/engine/lammps_input.py` | Bug 3: `deepcopy(io_bundle)` in `AssembleLammpsInput` and `SetLammpsInputString` |
| `pyiron_core/src/core/node.py` | Bug 4: Restore `_module_path` from `state["type"]` in `GroupNode.__setstate__` |

Only Bug 3 is fixable at the node/node-function level. Bugs 1, 2, and 4 require changes
to the `pyiron_database` or `pyiron_core` packages.
