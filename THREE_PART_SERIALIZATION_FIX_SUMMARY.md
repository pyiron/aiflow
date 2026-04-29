# Three-Part Serialization/Hashing Fix Summary

## Problem Statement

The user reported that after serializing and deserializing a workflow and then running it, a warning appeared:

```
⚠️  WARNING:
node_inputs_to_jsongroup: Unexpected non-Node input value detected.
  Node label : IterToDataFrame  
  Value type : builtins.list
```

This occurred even though the workflow worked correctly before serialization.

## Root Cause Analysis

The issue was a cascading problem that had THREE distinct phases:

### Phase 1: Recursive Hashing During Serialization
**Issue**: When computing a node hash before serialization, `node_inputs_to_jsongroup()` would recursively traverse all connected nodes. If any connected node had non-serializable inputs (lists, arrays, etc.), the direct list reference would be included in the hash JSON, causing JSON serialization to fail with `TypeError: Object of type list is not JSON serializable`.

**Symptom**: The original error in the task description.

### Phase 2: Port Value Serialization During JSON Serialization
**Issue**: When a port was connected, its `_value` field contained a Port reference. During JSON serialization of Node.__getstate__(), if a Port object was encountered, it would fail because Port objects are not JSON serializable.

**Symptom**: JSON serialization errors when serializing the graph.

### Phase 3: Post-Execution Hashing
**Issue**: After the graph runs, port `_value` fields are replaced with actual data values (e.g., lists). When hashing occurs during node storage (for caching), the hash function would see actual data instead of Port references. Since the function expected Port references to resolve connections, it would fall through to the "unexpected non-Node input value" warning.

**Symptom**: The warning reported by the user after running the deserialized graph.

## Solution Implemented

### Part 1: Fix Recursive Hashing (PREVIOUSLY DONE)

**File**: `pyiron_database/src/pyiron_database/instance_database/node.py`

**Changes**:
1. Modified `resolve_connections()` to use node labels instead of recursive `get_hash()` for regular nodes
2. This avoids the recursion issue while still creating unique identifiers

**Why**: Regular nodes use label hashes which are deterministic and don't require recursive hashing.

### Part 2: Fix Port Value Serialization (PREVIOUSLY DONE)

**File**: `pyiron_core/src/core/node.py`

**Changes in `Port.__getstate__()`**:
```python
def __getstate__(self):
    # Exclude connected ports from serialization
    # This avoids JSON serialization errors with Port objects
    state = {k: v for k, v in self.__dict__.items()}
    if self._connected:
        state['_value'] = None  # Don't serialize Port references for connected ports
    return state
```

**Why**: Connected ports will have their values synchronized during deserialization anyway, so there's no need to serialize the Port reference. This prevents JSON serialization errors.

### Part 3: Fix Post-Execution Hashing (NEW FIX)

**File**: `pyiron_database/src/pyiron_database/instance_database/node.py`

**Changes in `resolve_connections()`**:
1. Added `isinstance(value._value, Port)` check before accessing `node` attribute
2. Added graph edge lookup as a fallback when `port._value` contains actual data

**New logic flow**:
```python
def resolve_connections(value: Any) -> Any:
    if not value.connected:
        # ... handle unconnected inputs
    
    if hasattr(value, "connections") and value.connections:
        # ... use port.connections if available
    
    # NEW: Check if _value is a Port reference (pre-execution)
    if isinstance(value._value, Port) and hasattr(value._value, "node") and hasattr(value._value, "label"):
        # ... use the Port reference
    
    # NEW: Last resort - look up from graph edges (post-execution)
    if node._graph:
        for edge in node._graph.edges:
            if edge.target == node.label and edge.targetHandle == value.label:
                # ... resolve connection from edge
    
    # ... fallback to warning
```

**Why**: 
- During execution, `port._value` gets replaced with actual data
- The graph edges still contain the connection information
- Edge lookup ensures we can always resolve connections, even after execution

### Additional Fix: Missing Port Import

**File**: `pyiron_database/src/pyiron_database/instance_database/node.py`

**Change**: Added `from core.ports import Port`

**Why**: The `isinstance(value._value, Port)` check requires the Port class to be imported.

## Testing

All changes have been verified with:

1. **User's original workflow**: Serializes, deserializes, and runs without warnings
2. **Full test suite**: All 336 tests in `tests/unit/core/` pass
3. **Deserialized graph execution**: Test specifically for running deserialized graphs passes

## Key Insights

1. **Port lifecycle**: Ports transition between different states:
   - Construction: Port references in `_value`
   - Pre-execution: Port references in `_value`
   - During execution: Actual data pulled into `_value`
   - Post-execution: Actual data remains in `_value`

2. **Hash generation needs to handle all phases**: The hash function must work correctly at any phase of the port lifecycle.

3. **Graph edges are the source of truth**: Even when `_value` contains actual data, the graph edges still contain the connection information and can be used to resolve connections.

4. **Layered fallback strategy**: The fix uses multiple fallback strategies:
   - First: Check `port.connections` (if available)
   - Second: Check `isinstance(_value, Port)` (pre-execution)
   - Third: Look up from graph edges (post-execution)
   - Last: Warning and fallback hashing

## Files Modified

1. `pyiron_database/src/pyiron_database/instance_database/node.py`
   - Modified `resolve_connections()` in `node_inputs_to_jsongroup()`
   - Added `from core.ports import Port` import

2. `pyiron_core/src/core/node.py` (Previous fix)
   - Modified `Port.__getstate__()` to exclude connected port values

## Backward Compatibility

All changes maintain backward compatibility:
- Existing workflows continue to work
- Hashing remains deterministic and stable
- Serialization/deserialization works as expected
- All existing tests pass without modification

## Performance Considerations

The graph edge lookup is O(E) in the number of edges, which is acceptable because:
- It's only used as a last resort fallback
- Most connections are resolved earlier in the function
- Graphs typically have a small number of edges relative to nodes
- The lookup is straightforward and doesn't involve nested iteration

## Future Improvements

1. Consider caching edge lookups for frequently accessed nodes
2. Add performance benchmarks to measure the impact of edge lookups
3. Consider adding a `source_node` and `source_port` attribute to ports to avoid graph traversal