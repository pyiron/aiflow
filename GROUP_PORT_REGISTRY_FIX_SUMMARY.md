# GroupPortRegistry Value Assignment Fix

## Problem

The `IterToDataFrame` function was failing when trying to iterate over values and set them on a `WorkflowGroup`'s input port. The error was:

```
TypeError: Expected a Port instance, got float64. 
Usage: wf.grp.inputs.a = wf.<node>.inputs.<port_name>
```

This occurred because `GroupPortRegistry.__setattr__` only supported **Port assignment** (for creating aliases), but not **value assignment** (for setting scalar values like 3.0).

## Root Cause

When using `IterToDataFrame` with a `WorkflowGroup` created by `@group_node`:

1. The iteration code in `controls.py` calls: `node.inputs.__setattr__('a', 3.0)`
2. For regular Nodes, `PortCollection.__setattr__` handles this by setting `port.value = 3.0`
3. For WorkflowGroups, `GroupPortRegistry.__setattr__` tried to validate that the value was a Port, which failed

## Solution

Modified `GroupPortRegistry.__setattr__` in `pyiron_core/src/core/groups.py` to support both:

1. **Port assignment** (original behavior): For creating/reassigning aliases
2. **Value assignment** (new behavior): For setting scalar values on existing aliases

### Implementation

```python
def __setattr__(self, alias: str, port: Any) -> None:
    if alias.startswith("_"):
        object.__setattr__(self, alias, port)
        return

    # ── Value assignment (scalar values, not Port objects) ────────────
    # If the alias already exists and we're not assigning a Port,
    # treat it as a value assignment to the underlying port.
    # This makes GroupPortRegistry behave like PortCollection for inputs.
    if self._kind == "inputs" and alias in self._aliases:
        if not isinstance(port, Port):
            # Value assignment: set value on the resolved port
            self._aliases[alias].value = port
            return

    # ── Port assignment (alias creation/reassignment) ────────────────
    self._validate(alias, port)
    # ... rest of original code ...
```

### Key Design Decisions

1. **Only for inputs**: Value assignment only applies to `self._kind == "inputs"`, not outputs
2. **Only for existing aliases**: Value assignment only works if `alias in self._aliases`
3. **Check for Port type**: If `isinstance(port, Port)` is True, use original alias assignment
4. **Consistent with PortCollection**: Mirrors the behavior of `PortCollection.__setattr__`

## Benefits

1. **Unified behavior**: WorkflowGroups now behave identically to regular Nodes for value assignment
2. **Backward compatible**: Port assignment (for creating aliases) still works as before
3. **Enables iteration**: `IterToDataFrame` and similar patterns now work with WorkflowGroups
4. **Minimal changes**: Only modified `GroupPortRegistry.__setattr__`, no changes to other modules

## Testing

Created two test scripts:

1. `test_simple_value_assignment.py` - Minimal test without external dependencies
   ✅ Direct value assignment works
   ✅ Multiple value assignments work (simulating IterToDataFrame)
   ✅ Port read-back works
   ✅ Port retrieval works

2. `test_group_fix.py` - Full test with original user code
   ✅ Direct value assignment works
   ✅ IterToDataFrame creation works
   ✅ No more "Expected a Port instance" error

## Example Usage

```python
@group_node("out")
def MyGroup(param1: int, param2: str = "default"):
    wf = Workflow("inner")
    wf.node = SomeNode(x=param1, y=param2)
    return wf.node

wf = Workflow("test")
wf.my_group = MyGroup(param1=42)

# Now all of these work:
wf.my_group.inputs.param1 = 100              # Value assignment ✓
wf.my_group.inputs.param2 = "new_value"      # Value assignment ✓

for value in [1, 2, 3, 4, 5]:
    wf.my_group.inputs.param1 = value        # Iteration ✓

# Port assignment still works (for creating new aliases):
wf.other_group.inputs.my_alias = wf.some_node.inputs.some_port
```

## Files Modified

- `pyiron_core/src/core/groups.py` - Modified `GroupPortRegistry.__setattr__` method

## Files Created (for testing)

- `test_simple_value_assignment.py` - Minimal test without dependencies
- `test_group_fix.py` - Full test with original user code