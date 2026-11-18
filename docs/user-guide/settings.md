# Settings Configuration

This guide explains how to configure PyIron AI Flow's control settings, which affect workflow execution, debugging, and system behavior.

## Overview

Control settings are global configuration parameters that influence how PyIron AI Flow operates. Unlike workflow-specific settings, these control parameters affect all workflows and persist across Jupyter sessions.

### What Are Control Settings?

Control settings manage:

- **Debugging behavior** - Print how nodes are imported
- **Module reloading** - Control when Python modules are reloaded
- **Path configurations** - Where workflows and node modules are stored
- **Database connection** - The instance database node results are recorded in

## Available Settings

### Debug Mode

**Type**: `boolean`  
**Default**: `false`

Print diagnostic output when a node is added from the node library: its import
path, and whether its module is reloaded.

```python
from aiflow.gui import PyironFlow

# Enable debug mode
flow = PyironFlow(debug=True)
```

### Force Module Reload

**Type**: `boolean | None`  
**Default**: `None` (use global default)

Control whether Python modules are reloaded when loading workflows.

```{.python continuation}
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
- `None`: **Use global default** - the `PYIRONFLOW_RELOAD_MODULES` environment variable

!!! note
    See [Module Reloading Guide](../MODULE_RELOADING.md) for detailed information about module reloading behavior.

### Hash Nodes

**Type**: `boolean`  
**Default**: `false`

Saved with the other settings and shown in the Settings panel, but no part of
aiflow reads it at present.  Caching is switched on per node with its `store`
input; see [Hash-Based Storage](../execution/executors.md#hash-based-storage).

### Workflow Path

**Type**: `string` (path)  
**Default**: `""` (uses `aiflow.core.config.paths.WORKFLOW_STORAGE`)

Directory where the GUI saves and opens workflows.

```{.python continuation}
# Custom workflow storage location
flow = PyironFlow(workflow_path="my_workflows")
```

The workflow path:
- Stores saved workflows as Python (`.py`) files
- Must be a writable directory
- Is created automatically if it doesn't exist

### Extra Workflow Paths

**Type**: `list[string]` (paths)  
**Default**: `[]`

Additional directories shown as their own roots in the sidebar tree and
searched when a workflow file is opened.

```{.python continuation}
flow = PyironFlow(extra_workflow_paths=["shared_workflows"])
```

### Nodes Path

**Type**: `string` (path)  
**Default**: `""` (the installed `aiflow_nodes` package, if any)

Directory containing node modules.

```{.python continuation}
# Custom node modules location
flow = PyironFlow(nodes_path="my_nodes")
```

The parent directory of the nodes path is added to `sys.path`, so the node
package can be imported by name.

### Database

**Type**: `DatabaseConfig | None`  
**Default**: `None` (no database)

The instance database the GUI records stored node results in: its type
(`"none"` or `"postgresql"`), host, port, database name, user, table name and
storage path.  Set it in the **Database** section of the Settings panel; the
password goes to the system keyring; on a machine without a usable keyring
it is written to the config file's `SECRETS` section instead (the file is kept
readable by its owner only).  `PyironFlow()`
connects to the configured database on start; a `db=` argument takes its
place.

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

Settings passed to the `PyironFlow()` constructor take precedence:

```{.python continuation}
# Constructor params override the config file
flow = PyironFlow(
    force_module_reload=False,
    workflow_path="my_workflows",
)
```

`debug` and `hash_nodes` are the exception: the constructor can only switch
them on.  `debug=False` keeps a `true` from the config file.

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
    "extra_workflow_paths": [],
    "allow_remote_source_exec": false,
    "recording_enabled": true,
    "node_catalog_url": "",
    "database": null
  }
}
```

### 3. Hardcoded Defaults (Lowest Priority)

Fallback values used when no other source provides settings:

```{.python continuation}
from aiflow.gui.settings_manager import ControlSettings

# The defaults
ControlSettings(
    debug=False,
    force_module_reload=None,
    hash_nodes=False,
    workflow_path="",
    nodes_path="",
    extra_workflow_paths=[],
    database=None,
    allow_remote_source_exec=False,
    recording_enabled=True,
    node_catalog_url="",
)
```

### Practical Examples

**Example 1: All Defaults**
```{.python continuation}
# No config file, no constructor params
flow = PyironFlow()
# Uses hardcoded defaults
```

**Example 2: Config File Only**
```{.python continuation}
# Config has debug=True
flow = PyironFlow()
# Debug enabled from config file
```

**Example 3: Constructor Override**
```{.python continuation}
# Config has workflow_path="/config/path"
flow = PyironFlow(workflow_path="my_workflows")
# workflow_path: "my_workflows" (constructor wins)
```

**Example 4: Mixed Configuration**
```{.python continuation}
# Config has debug=True, workflow_path="/config/path"
flow = PyironFlow(force_module_reload=True)
# force_module_reload: True (constructor)
# debug: True, workflow_path: "/config/path" (config file)
# hash_nodes: False (default)
```

## Using the GUI Settings Panel

### Accessing Settings

1. Open a Jupyter notebook with PyIron Flow
2. Initialize your workflow
3. Open the **Settings** sub-tab of the Flow panel

### Settings Panel Features

The panel is one form, always editable, in sections:

- **General**: debug mode, force module reload, hash nodes, recording results to
  the database, allowing remote source execution
- **Paths**: workflow path, nodes path, additional workflow paths
- **Node catalog**: the URL of the remote node catalog
- **Database**: the instance database connection
- **AI credentials**: API keys, stored in the system keyring

### Saving Settings

1. Make your changes
2. Click **Save** (or **Revert** to discard them)
3. Settings are:
   - Applied immediately to all workflow tabs
   - Saved to `~/.pyiron_aiflow_config.json`
   - Persisted for future Jupyter sessions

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

The control settings are its `CONTROL_SETTINGS` section, in the format shown
[above](#2-config-file-medium-priority).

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
    workflow_path="my_workflows",
    nodes_path="my_nodes",
)
```

### Reading Current Settings

Get current settings programmatically:

```{.python continuation}
# Get settings as ControlSettings object
settings = flow.get_settings()

print(f"Debug mode: {settings.debug}")
print(f"Force reload: {settings.force_module_reload}")
print(f"Workflow path: {settings.workflow_path}")
```

### Updating Settings Dynamically

Update settings after initialization:

```{.python continuation}
from dataclasses import replace

# Start from the current settings: update_settings applies and saves every
# field, so a fresh ControlSettings would reset the others (and disconnect
# the database)
new_settings = replace(
    flow.get_settings(),
    debug=True,
    force_module_reload=False,
    workflow_path="new_workflows",
)

# Apply changes; also saves them to the config file
ok, message = flow.update_settings(new_settings)

# Changes propagate to all workflow tabs
```

## Common Use Cases

### Development Workflow

Enable all debugging features:

```{.python continuation}
flow = PyironFlow(
    debug=True,
    force_module_reload=True,
)
```

**Benefits**:
- See how each node is imported
- Always load latest code changes

### Production Workflow

```{.python continuation}
flow = PyironFlow(
    force_module_reload=False,
)
```

**Benefits**:
- Use cached modules

### Custom Project Structure

Organize workflows by project:

```{.python continuation}
project_flow = PyironFlow(
    workflow_path="my_project/workflows",
    nodes_path="my_project/nodes",
)
```

**Benefits**:
- Keep project workflows separate
- Use project-specific node modules
- Easier task management

### Testing with Module Reload

Test changes without restarting kernel:

```{.python continuation}
# Development iteration
flow = PyironFlow(
    force_module_reload=True,
    debug=True,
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

```{.python continuation}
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

### Module Reload Not Working

**Problem**: Code changes not reflected in workflows.

**Solutions**:
1. Set `force_module_reload=True`
2. Check if node modules are in `nodes_path`
3. Verify nodes are imported correctly

```{.python continuation}
import os
import sys

# Force reload and verify path
flow = PyironFlow(
    force_module_reload=True,
    nodes_path="my_nodes",
)

# The parent directory of nodes_path is on sys.path
print(os.path.dirname(os.path.abspath("my_nodes")) in sys.path)
```

## Next Steps

- **[Execution Strategies](../execution/executors.md)** - Choose execution methods
- **[Module Reloading Guide](../MODULE_RELOADING.md)** - Deep dive into module reloading
- **[API Reference](../reference/aiflow/gui/settings_manager.md)** - Settings API documentation

## Related Topics

- [Quick Start Guide](../quick-start.md)
- [Getting Started](../getting-started.md)
- [Troubleshooting](../getting-started.md#troubleshooting)
