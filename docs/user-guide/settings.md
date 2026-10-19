# Settings Configuration

This guide explains how to configure PyIron AI Flow's control settings, which affect workflow execution, debugging, and system behavior.

## Overview

Control settings are global configuration parameters that influence how PyIron AI Flow operates. Unlike workflow-specific settings, these control parameters affect all workflows and persist across Jupyter sessions.

### What Are Control Settings?

Control settings manage:

- **Debugging behavior** - Enable detailed logging for troubleshooting
- **Module reloading** - Control when Python modules are reloaded
- **Node caching** - Optimize execution through node hashing
- **Path configurations** - Where workflows and node modules are stored
- **Database connections** - Configure storage backends (coming soon)

### Why Settings Matter

Properly configured settings help you:

- **Debug workflows** more effectively with detailed logging
- **Control execution behavior** for development vs. production
- **Optimize performance** through intelligent caching
- **Organize workflows** with custom storage paths
- **Maintain consistency** across different projects

## Available Settings

### Debug Mode

**Type**: `boolean`  
**Default**: `false`

Enable detailed logging for troubleshooting workflow execution issues.

```python
# Enable debug mode
flow = PyironFlow(debug=True)
```

When enabled:
- Detailed execution logs are generated
- Error messages include stack traces
- Performance timing information is logged
- Node state changes are tracked

!!! tip
    Use debug mode during development and debugging, but disable it in production for better performance.

### Force Module Reload

**Type**: `boolean | None`  
**Default**: `None` (use global default)

Control whether Python modules are reloaded when loading workflows.

```python
# Always reload modules (good for development)
flow = PyironFlow(force_module_reload=True)

# Never reload modules (better performance)
flow = PyironFlow(force_module_reload=False)

# Use global default
flow = PyironFlow(force_module_reload=None)
```

**Values**:
- `true`: **Always reload modules** - Ensures you have the latest code changes
- `false`: **Never reload modules** - Faster, but may use stale code
- `None`: **Use global default** - PyIron Flow's automatic behavior

!!! note
    See [Module Reloading Guide](../MODULE_RELOADING.md) for detailed information about module reloading behavior.

### Hash Nodes

**Type**: `boolean`  
**Default**: `false`

Enable node hashing for caching and optimization.

```python
# Enable node hashing for caching
flow = PyironFlow(hash_nodes=True)
```

When enabled:
- Node inputs are hashed before execution
- Cached results are reused for identical inputs
- Execution time is reduced for repeated operations
- Memory usage increases slightly

!!! warning
    Hashing assumes deterministic node execution. Ensure your nodes produce consistent outputs for the same inputs.

### Workflow Path

**Type**: `string` (path)  
**Default**: `None` (uses `aiflow.core.config.paths.WORKFLOW_STORAGE`)

Directory where workflow JSON files are stored.

```python
# Custom workflow storage location
flow = PyironFlow(workflow_path="/my/custom/workflows")
```

The workflow path:
- Stores saved workflows as JSON files
- Must be a writable directory
- Is created automatically if it doesn't exist
- Affects all workflow save/load operations

### Nodes Path

**Type**: `string` (path)  
**Default**: `None` (tries to import `pyiron_nodes`)

Directory containing node modules.

```python
# Custom node modules location
flow = PyironFlow(nodes_path="/my/custom/nodes")
```

The nodes path:
- Points to Python packages containing custom nodes
- Is added to `sys.path` automatically
- Allows importing custom node classes
- Should be the parent directory of node packages

### Database Configuration

**Type**: `DatabaseConfig | None`  
**Default**: `None` (not implemented yet)

Database connection settings for persistent storage.

!!! info
    Database configuration is coming soon. This feature will allow you to connect to SQL databases for workflow storage.

## Settings Priority System

When PyIron AI Flow starts, it determines which settings to use based on a priority system:

```
Constructor Parameters (Highest Priority)
         ↓
    Config File
         ↓
Hardcoded Defaults (Lowest Priority)
```

### 1. Constructor Parameters (Highest Priority)

Settings passed to `PyironFlow()` constructor always take precedence:

```python
# Constructor params override everything
flow = PyironFlow(
    debug=True,                      # Overrides config file
    force_module_reload=False,       # Overrides config file
    workflow_path="/custom/path"     # Overrides config file
)
```

### 2. Config File (Medium Priority)

Settings loaded from `~/.pyiron_aiflow_config.json`:

```json
{
  "CONTROL_SETTINGS": {
    "debug": true,
    "force_module_reload": false,
    "hash_nodes": false,
    "workflow_path": "/my/workflows",
    "nodes_path": "/my/nodes",
    "database": null
  }
}
```

### 3. Hardcoded Defaults (Lowest Priority)

Fallback values used when no other source provides settings:

```python
# From settings_manager.py
ControlSettings(
    debug=False,
    force_module_reload=None,
    hash_nodes=False,
    workflow_path="",
    nodes_path="",
    database=None
)
```

### Practical Examples

**Example 1: All Defaults**
```python
# No config file, no constructor params
flow = PyironFlow()
# Uses hardcoded defaults
```

**Example 2: Config File Only**
```python
# Config has debug=True
flow = PyironFlow()
# Debug enabled from config file
```

**Example 3: Constructor Override**
```python
# Config has debug=True
flow = PyironFlow(debug=False)
# Disabled (constructor wins)
```

**Example 4: Mixed Configuration**
```python
# Config has debug=True, workflow_path="/config/path"
flow = PyironFlow(debug=False)
# debug: False (constructor)
# workflow_path: "/config/path" (config file)
# hash_nodes: False (default)
```

## Using the GUI Settings Panel

### Accessing Settings

1. Open a Jupyter notebook with PyIron Flow
2. Initialize your workflow
3. Click the **Settings** tab in the sidebar (next to Log, AI, Output)

### Settings Panel Features

The settings panel has two modes:

#### Read-Only Mode

- Displays current settings values
- Shows enabled/disabled status for boolean flags
- Shows path configurations
- Click **Edit** button to modify

#### Edit Mode

- Modify settings with form controls
- **Debug mode**: Checkbox
- **Force module reload**: Checkbox
- **Hash nodes**: Checkbox
- **Workflow path**: Text input
- **Nodes path**: Text input
- **Database**: Coming soon

### Saving Settings

1. Make your changes in edit mode
2. Click **Save** button
3. Settings are:
   - Applied immediately to all workflow tabs
   - Saved to `~/.pyiron_aiflow_config.json`
   - Persisted for future Jupyter sessions

!!! tip
    Changes to `force_module_reload` only affect new workflow executions. Existing workflows continue with their current settings.

## Config File Management

### Config File Location

Settings are persisted in your home directory:

```bash
~/.pyiron_aiflow_config.json
```

### Manual Editing

You can manually edit the config file:

```bash
# Edit config file
nano ~/.pyiron_aiflow_config.json
```

**Format**:

```json
{
  "CONTROL_SETTINGS": {
    "debug": false,
    "force_module_reload": null,
    "hash_nodes": false,
    "workflow_path": "/my/workflows",
    "nodes_path": "/my/nodes",
    "database": null
  }
}
```

**Important notes**:
- JSON format must be valid
- Boolean values: `true` or `false` (not `"true"` or `"false"`)
- Null values: `null` (not `"null"`)
- Paths as strings
- Changes apply after restarting Jupyter kernel

### Resetting to Defaults

To reset all settings to defaults:

```bash
# Remove config file
rm ~/.pyiron_aiflow_config.json

# Settings will use hardcoded defaults next startup
```

## Programmatic Configuration

### Setting Parameters in Constructor

Pass settings during initialization:

```python
from aiflow.gui import PyironFlow

flow = PyironFlow(
    debug=True,
    force_module_reload=True,
    hash_nodes=True,
    workflow_path="/tmp/my_workflows",
    nodes_path="/tmp/my_nodes"
)
```

### Reading Current Settings

Get current settings programmatically:

```python
# Get settings as ControlSettings object
settings = flow.get_settings()

print(f"Debug mode: {settings.debug}")
print(f"Force reload: {settings.force_module_reload}")
print(f"Workflow path: {settings.workflow_path}")
```

### Updating Settings Dynamically

Update settings after initialization:

```python
from aiflow.gui.settings_manager import ControlSettings

# Create new settings object
new_settings = ControlSettings(
    debug=True,
    force_module_reload=False,
    hash_nodes=True,
    workflow_path="/new/path",
    nodes_path="/new/nodes",
    database=None
)

# Apply changes
flow.update_settings(new_settings)

# Changes propagate to all workflow tabs
```

## Common Use Cases

### Development Workflow

Enable all debugging features:

```python
flow = PyironFlow(
    debug=True,
    force_module_reload=True,
    hash_nodes=False
)
```

**Benefits**:
- See detailed execution logs
- Always load latest code changes
- No caching (slower but predictable)

### Production Workflow

Optimize for performance:

```python
flow = PyironFlow(
    debug=False,
    force_module_reload=False,
    hash_nodes=True
)
```

**Benefits**:
- Minimal logging (faster)
- Use cached modules
- Enable result caching

### Custom Project Structure

Organize workflows by project:

```python
project_flow = PyironFlow(
    workflow_path="/projects/my_project/workflows",
    nodes_path="/projects/my_project/nodes"
)
```

**Benefits**:
- Keep project workflows separate
- Use project-specific node modules
- Easier task management

### Testing with Module Reload

Test changes without restarting kernel:

```python
# Development iteration
flow = PyironFlow(
    force_module_reload=True,
    debug=True
)

# Build and test workflow
# Make code changes to nodes

# Workflow will reload nodes automatically
# No need to restart kernel
```

## Troubleshooting

### Settings Not Applying

**Problem**: Settings changes don't seem to work.

**Solutions**:
1. Check settings priority - constructor params override config
2. Restart Jupyter kernel after manual config file edits
3. Verify JSON format in config file
4. Check for typos in parameter names

```python
# Verify settings loaded
settings = flow.get_settings()
print(settings.to_dict())
```

### Config File Not Found

**Problem**: Settings keep reverting to defaults.

**Solution**: Verify config file location:

```bash
# Check if config exists
ls -la ~/.pyiron_aiflow_config.json

# Check permissions
cat ~/.pyiron_aiflow_config.json
```

### Path Configuration Issues

**Problem**: Invalid workflow or nodes path.

**Solutions**:
1. Ensure paths exist or will be created
2. Verify write permissions
3. Use absolute paths for clarity

```python
import os

# Verify paths
workflow_path = "/my/workflows"
assert os.path.exists(os.path.dirname(workflow_path))
```

### Module Reload Not Working

**Problem**: Code changes not reflected in workflows.

**Solutions**:
1. Set `force_module_reload=True`
2. Check if node modules are in `nodes_path`
3. Verify nodes are imported correctly

```python
# Force reload and verify path
flow = PyironFlow(
    force_module_reload=True,
    nodes_path="/path/to/nodes"
)

# Check sys.path
import sys
print("/path/to/nodes" in sys.path)
```

## Next Steps

- **[Building Graphs](../llm_workflow_guide.md)** - Create and organize workflows
- **[Execution Strategies](../execution/executors.md)** - Choose execution methods
- **[Module Reloading Guide](../MODULE_RELOADING.md)** - Deep dive into module reloading
- **[API Reference](../reference/aiflow/gui/settings_manager.md)** - Settings API documentation

## Related Topics

- [Quick Start Guide](../quick-start.md)
- [Getting Started](../getting-started.md)
- [Troubleshooting](../getting-started.md#troubleshooting)