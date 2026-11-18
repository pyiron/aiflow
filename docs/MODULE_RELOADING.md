# Module Reloading Feature

## Overview

The module reloading feature allows you to control whether Python modules are reloaded when loading nodes from the Node Library or from saved workflow JSON files. This is particularly useful during development when you're actively modifying node code.

## Problem Statement

By default, Python caches imported modules. When you load nodes:
- From the Node Library (TreeView)
- From saved workflow JSON files (Workflow Library)

Any changes made to the node's `.py` file after the initial import are ignored because Python uses the cached module version.

## Solution

A per-graph configuration flag `force_module_reload` that controls module reloading behavior:

### Configuration Levels

1. **PyironFlow Widget Level** (controls all graphs in the widget)
   - Set `force_module_reload` parameter when creating a `PyironFlow` widget
   - Applies to all existing and newly created graphs in that widget
   - Available values:
     - `True`: All graphs in the widget reload modules
     - `False`: No graphs in the widget reload modules
     - `None`: Use environment variable (default)
   - Example:
     ```python
     from aiflow.gui import PyironFlow
     pf = PyironFlow(force_module_reload=True)
     ```

2. **Per-Graph Configuration** (recommended for specific workflows)
   - Set `force_module_reload` parameter when creating a `Graph`
   - Available values:
     - `True`: Always reload modules
     - `False`: Never reload modules (use cached imports)
     - `None`: Use environment variable (default)
   - Preserved when saving/loading the graph as JSON (`Graph.save` / `Graph.load`); a workflow saved as Python code does not keep it
   - Example:
     ```python
     from aiflow.core import Graph
     graph = Graph(label="MyWorkflow", force_module_reload=True)
     ```

3. **Environment Variable** (global default)
   - Set `PYIRONFLOW_RELOAD_MODULES` environment variable to `"true"` or `"false"`
   - Affects all graphs without explicit configuration
   - Example: `export PYIRONFLOW_RELOAD_MODULES=true`

### Priority Order

When a node is loaded, the graph's `force_module_reload` decides; if it is
`None`, the environment variable `PYIRONFLOW_RELOAD_MODULES` does, and without
that nothing is reloaded.

Inside a `PyironFlow` widget, the widget's setting is copied onto every tab's
graph, `None` included, when the widget is created, when a tab is added and when
the settings are updated.  So in the GUI the widget's setting wins over a
graph's own.

## Usage Examples

### Example 1: Development Workflow (Always Reload)

```python
from aiflow.core import Graph

# Create a graph that always reloads modules
dev_graph = Graph(label="MyDevWorkflow", force_module_reload=True)

# Nodes loaded into it from the node library or a saved workflow now
# re-import their module, so they use the latest code
```

### Example 2: Production Workflow (Never Reload)

```python
from aiflow.core import Graph

# Create a graph that never reloads modules for better performance
prod_graph = Graph(label="MyProdWorkflow", force_module_reload=False)

# Nodes loaded into it use the cached modules - faster loading
```

### Example 3: Using Environment Variable

```python
import os
from aiflow.core import Graph

# Enable reloading globally
os.environ["PYIRONFLOW_RELOAD_MODULES"] = "true"

# All graphs without explicit setting will reload modules
graph = Graph(label="Workflow")  # force_module_reload=None by default
```

### Example 4: PyironFlow Widget Level

Control module reloading for all graphs in a PyironFlow widget:

```python
from aiflow.gui import PyironFlow
from aiflow.core import Graph

# Create a PyironFlow widget with reloading enabled for ALL graphs
pf = PyironFlow(
    wf_list=[Graph("Workflow1"), Graph("Workflow2")],
    force_module_reload=True
)

# All existing and new graphs in this widget will reload modules
# Including graphs created by clicking the "+" tab

# You can verify the setting:
for wf_widget in pf.wf_widgets:
    print(f"{wf_widget.graph.label}: {wf_widget.graph.force_module_reload}")
# Output:
#   Workflow1: True
#   Workflow2: True
```

This is particularly useful in interactive development environments where you want all workflows to use the latest code.

### Example 5: Per-Workflow JSON Files

The `force_module_reload` setting is preserved in workflows saved as JSON (not
in workflows saved as Python code, which is how the GUI saves them):

```python
from aiflow.core import Graph

# Create and save a workflow with reloading enabled
graph = Graph(label="MyWorkflow", force_module_reload=True)
graph.save("my_workflow.json")

# Load it back - the flag is preserved
loaded_graph = Graph.load("my_workflow.json")
print(loaded_graph.force_module_reload)  # Output: True
```

## When to Use Module Reloading

### Use `force_module_reload=True` when:
- Developing and frequently modifying node code
- Testing changes in interactive notebooks
- Debugging node implementations
- Need immediate feedback from code changes

### Use `force_module_reload=False` when:
- Running production workflows
- Performance is critical
- Node code is stable
- Working with large graphs with many nodes

### Use `force_module_reload=None` (env var) when:
- Want consistent behavior across all graphs
- Need easy toggling between dev/prod modes
- Running multiple workflows with same requirements

## Performance Considerations

**With reloading enabled (`True`):**
- Additional overhead: Each module is re-read from disk
- Impact: Noticeable in large graphs with many distinct modules
- Trade-off: Development speed vs. performance

**With reloading disabled (`False`):**
- No additional overhead
- Uses Python's module cache
- Best for production workflows

## Troubleshooting

### Module Not Reloading

If you've set `force_module_reload=True` but changes aren't appearing:

1. Verify the graph's setting:
   ```{.python continuation}
   print(graph.force_module_reload)  # Should be True
   ```

2. Check if you're loading from a saved workflow:
   ```{.python continuation}
   # JSON workflow files preserve their original flag; inside the GUI the
   # widget's setting replaces it.  Check the loaded graph's setting
   loaded_graph = Graph.load("my_workflow.json")
   print(loaded_graph.force_module_reload)
   ```

3. Ensure you load the node after enabling reloading: the flag is checked
   when a node is imported (from the Node Library or a saved workflow), not
   when it runs.
   ```{.python continuation}
   graph.force_module_reload = True
   ```

### Syntax Errors in Modified Modules

If a modified module has syntax errors:
- The reload will fail gracefully
- The node will not be loaded
- Error messages will appear in the GUI log

### Circular Dependencies

Rare, but possible with complex module structures. If you encounter:
```text
ImportError: cannot import name 'X' from partially initialized module
```
- Disable reloading temporarily: `force_module_reload=False`
- Restart the kernel to clear module cache
- Fix the circular dependency

## Best Practices

1. **Development Workflows:**
   ```{.python continuation}
   # In your notebook/dev environment
   dev_graph = Graph(label="Dev", force_module_reload=True)
   ```

2. **Production Workflows:**
   ```{.python continuation}
   # In production code
   prod_graph = Graph(label="Prod", force_module_reload=False)
   ```

3. **Team Collaboration:**
   - Document the expected setting in workflow names or comments
   - Use version-controlled workflow files (Git, etc.)
   - Test workflows with both settings before deployment

4. **Testing:**
   ```{.python continuation}
   # Unit tests should typically disable reloading
   test_graph = Graph(label="Test", force_module_reload=False)
   ```

## API Reference

### Graph Class

```{.python notest}
class Graph:
    def __init__(self, label="", force_module_reload=None, db=None, storage_path=None):
        """
        Parameters
        ----------
        label : str, optional
            Graph label/name
        force_module_reload : bool or None, optional
            Module reload behavior:
            - True: Always reload modules
            - False: Never reload modules
            - None: Use PYIRONFLOW_RELOAD_MODULES env var (default)
        db, storage_path : optional
            Where stored node results go
        """
```

### get_node_from_path Function

```{.python notest}
def get_node_from_path(import_path, log=None, graph=None, debug=False):
    """
    Retrieve a Python object from an import path.

    Parameters
    ----------
    import_path : str
        Import path to the object
    log : optional
        Logger object
    graph : Graph or None
        Graph instance for configuration access
    debug : bool
        Print the import path and whether the module is reloaded
    """
```

## Migration Guide

### From Older Versions

If you have existing code or workflows:

1. **Existing Graphs:**
   - Default behavior unchanged (no reloading)
   - Explicitly set `force_module_reload=True` if needed

2. **Saved Workflows:**
   - Old workflow files work as before (flag missing → interpreted as None)
   - New workflow files include the flag

3. **Code Changes Required:**
   - None for basic usage
   - Optional: Add `force_module_reload=True` to Graph constructors in dev environments

## Testing

### Unit Tests

Comprehensive unit tests for module reloading are located in `tests/unit/core/test_module_reloading.py`. These tests verify:

- **Graph parameter tests**:
  - Default value of `force_module_reload` is `None`
  - Setting `force_module_reload` to `True`/`False`
  - Serialization preservation of the setting

- **Module reloading tests**:
  - No reload when `force_module_reload=False`
  - Reload behavior when `force_module_reload=True`
  - Fallback to environment variable when graph is `None`

- **Debug parameter tests**:
  - `debug=False` produces no output
  - `debug=True` produces detailed debug information

- **Integration tests**:
  - Graph.copy() preserves `force_module_reload`
  - Multiple graphs have independent settings

- **Edge cases**:
  - Behavior when both graph and `force_module_reload` are `None`
  - Handling of modules not yet imported

Run the unit tests:

```bash
pytest tests/unit/core/test_module_reloading.py -v
```

Run all core unit tests:

```bash
pytest tests/unit/core/ -v
```

### Manual Testing

For manual verification in a notebook:

```python
from aiflow.gui import PyironFlow

# Create widget with module reloading enabled and debug output
pf = PyironFlow(force_module_reload=True, debug=True)
```

Then:
1. Click on a node in the Node Library
2. Edit the node's source file (e.g., add a `print` statement)
3. Click on the same node again
4. Check the output for a `-> RELOADING module: …` line
5. Verify the edited code is executed
