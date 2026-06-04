# Union Type Hints Fix

## Problem

Type hints with union types like `Optional[int | float]` were not handled correctly by the GUI:

1. **Missing checkbox**: The checkbox for optional parameters was not shown
2. **String values instead of numbers**: Changing the value for parameters like `temperature_damping_timescale: Optional[int | float] = 100.0` returned a string (`"100.0"`) rather than a float or integer

The issue appeared to be caused by the union of `int | float`, since having `Optional[int]` (or `Optional[float]`) worked as expected.

## Root Cause

The problem was in two files:

### 1. `pyironflow/js/utils.ts` - `parseLiteralType()` function

This function did not handle the pipe syntax (`|`) for union types. It only looked for:
- `Optional[Literal[…]]` patterns
- `Literal[…]` patterns
- `Optional[…primitive…]` patterns (single type inside)

It failed to recognize:
- Pipe syntax unions: `int | float`
- Optional wrapping pipe unions: `Optional[int | float]`

### 2. `pyironflow/js/CustomNode.tsx` - `unwrapOptionalType()` and `convertInput()` functions

- `unwrapOptionalType()` only stripped `Optional[…]` wrapper but didn't handle pipe syntax
- `convertInput()` relied on the base type from `unwrapOptionalType()`, which wasn't correctly extracted for union types

## Solution

### Changes to `pyironflow/js/utils.ts`

Added a new helper function `parsePipeUnion()` to parse pipe syntax unions:

```typescript
function parsePipeUnion(typeStr: string): {
  optional: boolean;
  types: string[];
}
```

This function:
- Splits the type string on the `|` operator
- Removes whitespace and quotes
- Filters out `None` and `NoneType` values
- Returns whether the union is optional (contained None) and the remaining types

Enhanced `parseLiteralType()` to:
1. Detect `|` in the type string
2. Extract all types from the union
3. Determine if it's optional (None was present)
4. For primitive unions (int, float, str, bool), use the first type as the base type
  - **Critical fix**: for `int | float`, prefer `float` to handle both cases and preserve decimal values
5. Handle `Optional[X | Y]` by applying the same logic to the inner types

### Changes to `pyironflow/js/CustomNode.tsx`

Enhanced `unwrapOptionalType()` to:
1. Strip `Optional[…]` wrapper (existing functionality)
2. Handle pipe syntax unions by:
   - Splitting on `|`
   - Filtering out None types
   - **Critical fix**: Prefer `"float"` over `"int"` when both are present in the union
   - This ensures decimal values like `7.3` are preserved as floats instead of being truncated to `7`

Enhanced `convertInput()` to work with the improved type unwrapping:
- Uses the base type from `unwrapOptionalType()` to convert values
- `parseInt()` for `"int"` types
- `parseFloat()` for `"float"` types (now correctly used for `int | float` unions)

### Additional Fix: Null Handling for Optional Parameters

Fixed issue where unchecking the checkbox returned an empty string `""` instead of `null` (Python's `None`):
- Modified the `onChange` handler in `CustomNode.tsx` to preserve `null` values
- When checkbox is unchecked, `null` is now correctly passed to the backend
- Display still shows empty string for unchecked state, but the value is `null`

## Examples of Supported Type Hints

After the fix, the following type hints are properly handled:

| Type Hint | Optional? | Base Type | Notes |
|-----------|-----------|-----------|-------|
| `Optional[int]` | ✓ Yes | `int` | Already worked, still works |
| `Optional[float]` | ✓ Yes | `float` | Already worked, still works |
| `Optional[int \| float]` | ✓ Yes | `float` | **NEW** - Now shows checkbox |
| `int \| float \| None` | ✓ Yes | `float` | **NEW** - Now shows checkbox |
| `int \| float` | ✗ No | `float` | **NEW** - Input without checkbox |
| `str \| None` | ✓ Yes | `str` | **NEW** - Now shows checkbox |

## Testing

A test file `pyironflow/test_union_types.py` has been created with examples:

1. `pressure_test()` - Uses `Optional[int | float]` for both parameters
2. `simple_optional_test()` - Uses `Optional[int]` (regression test)
3. `union_test()` - Uses `int | float` without Optional

To test in the GUI:
1. Import the test module in a Jupyter notebook
2. Add the test nodes to the workflow
3. Verify:
   - Checkboxes appear for optional parameters
   - Default values are correct
   - Edited values are numbers (not strings)
   - Non-optional unions show input without checkbox

## Impact

- **Backward compatible**: All existing type hints continue to work
- **New functionality**: Pipe syntax unions are now properly supported
- **Bug fix**: Optional unions now show checkboxes and return proper types

## Files Modified

1. `pyironflow/js/utils.ts` - Enhanced type parsing
2. `pyironflow/js/CustomNode.tsx` - Enhanced type unwrapping
3. `pyironflow/test_union_types.py` - Test examples (new file)

## Build Requirements

The TypeScript files need to be compiled with `npm run build` in the `pyironflow` directory. The build process will generate the JavaScript files used by the anywidget runtime.

Note: If npm is not available, the Hatch build system will handle the compilation during package installation.