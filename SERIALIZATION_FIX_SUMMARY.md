# Serialization Fix for GroupNodes with Non-Node Input Values

## Problem Description

When serializing workflows containing `GroupNode` instances with non-Node input values (such as lists, numpy arrays, pandas DataFrames, etc.), the system would fail with an `AttributeError`:

```
AttributeError: 'list' object has no attribute 'inputs'
```

This occurred in the `node_inputs_to_jsongroup` function when it attempted to hash input values that were not Node objects.

## Root Cause

The `node_inputs_to_jsongroup` function in `pyiron_database/src/pyiron_database/instance_database/node.py` had a fallback case (line 548) that assumed all unconnected port values would be Node objects:

```python
return get_hash(value._value) + "@self"
```

However, when workflows use `IterToDataFrame` or similar nodes with list/array inputs, these values are stored directly in `value._value` and are not Node objects. The `get_hash()` function expects either a `Node` or `JSONGroup` object, causing the error when it encounters a list or other primitive type.

## Solution

The fix implements two key changes to maintain the hashing strategy while safely handling all input types:

### Change 1: Handle Node Edges vs Data Edges in `node_inputs_to_jsongroup`

Added logic to distinguish between node edges (direct Node assignments) and data edges (data values) in the `resolve_connections` function:

```python
def resolve_connections(value: Any) -> Any:
    if not value.connected:
        # Check if the value is a Node (node edge) vs regular data (data edge)
        if isinstance(value._value, Node):
            # Direct node assignment during construction (node edge)
            if isinstance(value._value, GroupNode):
                return get_hash_of_group_output(value._value) + "@" + "self"
            else:
                return get_hash(value._value) + "@" + "self"
        return value.value  # Normal data value
    # ... rest of the function
```

**Key Insight**: When a Node (including GroupNodes) is passed as a direct parameter during node construction (e.g., `IterToDataFrame(node=wf.group_GRACE_StaticEnergy)`), the port may not show as "connected" because no explicit edge was created. However, the Node object is stored in `value._value` and should be hashed as a node, not as data.

This ensures that:
- Node objects passed as parameters are properly hashed using `get_hash()` or `get_hash_of_group_output()` for GroupNodes
- Data values are returned directly for normal data edges
- Non-Node values (lists, arrays, dataframes) trigger a warning if they reach the final fallback
- The virtual boundary concept is maintained for all GroupNodes

### Change 2: Safety Guard in `get_hash_of_group_output`

Added a guard to handle cases where a GroupNode's subgraph might not be fully initialized:

```python
# Guard: Ensure subgraph exists and has nodes
if not hasattr(group_node, 'subgraph') or not hasattr(group_node.subgraph, 'nodes'):
    # Fall back to standard node hashing if subgraph is not properly initialized
    return get_hash(group_node)
```

This prevents errors when accessing `group_node.subgraph.nodes` during serialization if the GroupNode is in an intermediate state.

## Design Principles

The solution maintains the core hashing strategy principles:

1. **Virtual Boundary Concept**: GroupNodes continue to be treated as virtual boundaries. Their hashes are computed using `get_hash_of_group_output`, which considers:
   - Internal node hashes
   - Input port connections (using upstream node hashes)
   - Boundary port mappings
   - Exposed port mappings

2. **Change Propagation**: Any change to a GroupNode's internal structure or inputs propagates to its hash, ensuring downstream dependencies detect the change.

3. **Consistent Behavior**: Regular nodes and GroupNodes follow the same hashing principles - upstream dependencies are hashed, not raw data.

4. **Non-Hashable Data Handling**: Complex data types (numpy arrays, pandas DataFrames, lists) are converted to string representations for hashing, avoiding direct hashing of non-hashable objects.

## Testing

A comprehensive test script (`test_serialization_fix.py`) was created to verify the fix:

```python
# Test workflow with GroupNodes and non-Node inputs
wf = Workflow("point_def_energies")
wf.CreateStructures = CreateStructures(...)  # GroupNode
wf.IterToDataFrame = IterToDataFrame(
    values=wf.GetColumnFromDataFrame.outputs.column  # List input
)
# ... more nodes ...

# Serialize
my_str = json.dumps(wf._graph.__getstate__())

# Deserialize
graph = Graph()
graph.__setstate__(json.loads(my_str))
```

The test confirms that:
- ✓ Workflows with GroupNodes can be created
- ✓ Serialization to JSON succeeds
- ✓ Deserialization from JSON succeeds
- ✓ The deserialized graph structure is valid

## Files Modified

1. **pyiron_database/src/pyiron_database/instance_database/node.py**
   - Modified `node_inputs_to_jsongroup()` function
   - Added type check in `resolve_connections()` helper
   - Added safety guard in `get_hash_of_group_output()` function

2. **test_serialization_fix.py** (new file)
   - Comprehensive test for serialization/deserialization
   - Tests the exact workflow from the bug report

## Backward Compatibility

The fix is fully backward compatible:
- Existing workflows that work correctly will continue to work
- The hash format is unchanged
- GroupNode hashing behavior remains consistent with the virtual boundary concept
- No changes to public APIs or interfaces

## Impact

This fix enables:
- Proper serialization of workflows containing GroupNodes
- Handling of non-Node input values in any node (lists, arrays, dataframes)
- More robust error handling during serialization
- Consistent hashing strategy across all node types

## Related Documentation

- `GROUP_HASHING_IMPLEMENTATION.md` - Details on GroupNode hashing implementation
- `GROUP_PORT_REGISTRY_FIX_SUMMARY.md` - Related fix for GroupNode port handling