# Settings Configuration

This guide explains where aiflow keeps its settings, how secrets such as API
keys and the database password are looked up, and how to set each group of
settings from the GUI, from code or by editing the config file.

## The config file

All settings live in one file in your home directory:

```bash
~/.pyiron_aiflow_config.json
```

It has one section per part of aiflow, and each section belongs to the package
that uses it:

| Section | Holds | Owned by |
|---|---|---|
| `core` | Where workflows, stored results and the assistant's files go | `aiflow.core.settings` |
| `database` | The instance database connection, without its password | `aiflow.database.settings` |
| `ai` | The assistant's options and the OpenAI-compatible endpoint | `aiflow.ai.settings` |
| `discovery` | Node libraries beyond the installed plugins, sim-atlas servers, the custom nodes package | `aiflow.discovery.config` |
| `gui` | The GUI's own controls and its layout | `aiflow.gui.settings_manager` |
| `secrets` | API keys and passwords, only on a machine without a keyring | `aiflow.core.secrets` |

A complete file looks like this; every section and every entry is optional:

```json
{
  "core": {"root": "~/pyiron_core_data"},
  "database": {
    "type": "postgresql", "host": "localhost", "port": 5432,
    "database": "alice", "user": "alice", "table_name": "nodes"
  },
  "ai": {
    "assistant": {"harness": "claude", "model": "sonnet"},
    "openai_base_url": ""
  },
  "discovery": {
    "libraries": [],
    "servers": [],
    "custom_nodes": ""
  },
  "gui": {
    "debug": false,
    "force_module_reload": null,
    "workflow_path": "",
    "extra_workflow_paths": [],
    "recording_enabled": true,
    "layout": {"flow_widget_width": 1200, "flow_widget_height": 800,
               "output_widget_width": 400}
  },
  "secrets": {"openai/api_key": "…"}
}
```

Saving one section never touches the others, and the file is always readable
by its owner only (mode `0600`), because it may hold secrets.  Importing aiflow
creates neither the file nor any directory: the file is written the first time
something is saved, and directories when something is first written into them.

### Upgrading from an older config file

Older versions wrote the file with other top-level keys.  Those keys are
ignored, not migrated, so the settings they held must be entered again:

| Old key | Now | What to do |
|---|---|---|
| `PYIRON_CORE_ROOT`, `DATA_STORAGE`, `WORKFLOW_STORAGE`, `AI_STORAGE` | `core` | Write `{"core": {"root": "…"}}` (or the single paths, see [Storage paths](#storage-paths)) |
| `CONTROL_SETTINGS`, `GUI_LAYOUT` | `gui` | Enter the GUI settings again in the settings panel |
| the `database` entry of `CONTROL_SETTINGS` | `database` | Enter the connection again in the settings panel |
| `AI_SETTINGS`, `AI_CREDENTIALS` | `ai` | Choose the assistant's options and the endpoint again |
| `SECRETS` | `secrets` | Enter keys and passwords again that were kept in the file |

Secrets in the system keyring are not affected: their keyring entries are
unchanged, so they are found again.  Once everything is entered again, delete
the old keys from the file.

The node settings of the `gui` section, `nodes_path` and `node_catalog_url`,
are migrated once, the first time the GUI starts: the catalog URL becomes the
only entry of `discovery.servers`, and a node folder that is an installed
package becomes `discovery.custom_nodes`.  The root of a node library installed
as a plugin, and the workflow folder that older versions saved as the default,
are dropped silently, since both are found without it.  Any other node folder
is no longer used, and the GUI log says so: install it as a package (`pip install -e`) and
name it under [Node libraries](#node-libraries).

The assistant's files moved from `<root>/pyiron_core_data/ai_storage` to
`<root>/ai_storage`; sessions and chats in the old directory are not moved.

## Storage paths

The `core` section says where aiflow stores files.  Each entry is optional:

| Entry | Default | Holds |
|---|---|---|
| `root` | `~/pyiron_core_data` | The default parent of the three below |
| `workflows` | `<root>/workflows` | Workflows the GUI saves and opens |
| `data` | `<root>/.storage` | Stored node results (`store=True`) |
| `ai` | `<root>/ai_storage` | The assistant's sessions and saved chats |

`~` is expanded, and an entry left out lies under `root`.  The paths are read
each time they are used, so a changed setting takes effect without restarting
the kernel:

```python
from aiflow.core.settings import save_section, storage_paths

save_section("core", {"root": "~/my_project_data"})
print(storage_paths().data)  # <home>/my_project_data/.storage
```

## Secrets

Three secrets are stored: the two API keys the assistant's engines use and the
instance database's password.  Every part of aiflow looks a secret up in the
same order, and the first place that holds it wins:

1. **The system keyring** (macOS Keychain, Windows Credential Locker, Secret
   Service on Linux).  This is where the settings panel stores a secret when
   there is one.
2. **The config file's `secrets` section**, in plain text.  The panel stores a
   secret here only when the machine has no usable keyring, such as a cluster
   login node, and says so when it does.
3. **This session**: when even the config file cannot be written, the panel
   keeps the secret in the running kernel until it restarts.
4. **An environment variable**, which aiflow only reads.

| Secret | Keyring service / username | Environment variable |
|---|---|---|
| OpenAI-compatible API key | `openai` / `api_key` | `OPENAI_API_KEY` |
| Anthropic API key | `anthropic` / `api_key` | `ANTHROPIC_API_KEY` |
| Database password | `aiflow-db` / `<user>@<host>:<port>/<database>` | `PGPASSWORD` |

The database password is stored per connection, so two databases never share
one.  The settings panel shows for each secret whether it is set and where it
was found, never its value.  A secret saved in the panel is used by the
assistant's engines and the database connection alike.

## Database

The `database` section describes the instance database stored node results
are recorded in: its type (`"none"` or `"postgresql"`), host, port, database
name, user, table name and storage path.  Set it in the **Database** section of
the settings panel, where **Test connection** tries it before you save.  The
password is not part of the section; it is a [secret](#secrets).

`PyironFlow()` connects to the configured database when it starts.  If the
connection cannot be made, the GUI opens without a database and logs a
warning; a `db=` argument takes the configured database's place.  A script
opens the same database without the GUI:

```python
from aiflow.database import settings

print(settings.load())  # what is configured
db = settings.connect_configured()  # None when no database is configured
```

and runs a workflow on it with `Workflow(name, store=db)` or
`wf.run(store=db)`; see [Hash-based storage](../execution/executors.md#hash-based-storage).

## Assistant

The `ai` section holds the assistant's options (`assistant`: harness, model,
mode and limits), which you choose in the AI panel, and the OpenAI-compatible
endpoint (`openai_base_url`), which you set in the settings panel.  Both are
read each time the assistant uses them:

```python
from aiflow.ai import settings

print(settings.load_config().harness)
print(settings.get_api_base())  # the endpoint, else OPENAI_API_BASE, else the default
```

`harness` names the engine the assistant runs on; the AI panel's **Engine**
list offers the ones that are installed:

| Harness | Engine | Installed with | Models |
|---|---|---|---|
| `claude` (the default) | Claude Code, through the Claude Agent SDK | the `ai` extra (and so `gui`) | Claude Code's aliases (`sonnet`, `opus`, `haiku`, `fable`) or full model ids; it signs in with the Anthropic API key or Claude Code's own login |
| `deepagents` | LangChain Deep Agents | the `deepagents` extra (and so `all`) | `"provider:model"`: `anthropic:<model>` with the Anthropic API key, or `openai:<model>` on the OpenAI-compatible endpoint with the OpenAI-compatible API key |

The OpenAI-compatible endpoint is used only by the `deepagents` harness's
`openai:` models, so the settings panel offers it only when that harness is
installed.  An engine becomes available after aiflow is installed again with
its extra (`pip install -e ".[all]"`): the harnesses are found through the
package's entry points.  A settings file naming an engine that is not
installed, or written before there were harnesses (`"backend": ...`), loads
with the default engine.

## GUI settings

The `gui` section holds the GUI's own controls.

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

### Workflow Path

**Type**: `string` (path)  
**Default**: `""` (the `workflows` [storage path](#storage-paths))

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

### Recording

- `recording_enabled` (default `true`): whether graphs in newly opened tabs
  start with storing results switched on.  Each tab switches it for its own
  graph from the toolbar.

### Node libraries

The `discovery` section of the config file is the only place node libraries,
servers and the custom nodes package are configured.  Every entry is opt-in:
with an empty section, the sidebar and the assistant see the node libraries
installed as plugins, and no server is asked anything.

- `libraries` (default `[]`): module names of further node libraries.  A node
  library is an installed package, named by its module; aiflow never adds a
  folder to `sys.path`, so a folder of nodes has to be installed first
  (`pip install -e <folder>`).
- `servers` (default `[]`): base URLs of sim-atlas servers, including their
  version prefix, e.g. `https://host/api/v1`.  Search in the sidebar also
  finds their nodes.  aiflow never runs a server's source in place: dropping
  or choosing a node that is not installed opens a dialog with its install
  hint (`pip install <name>==<version>`, or `conda install` when the server
  names a conda package) and, when a custom nodes package is set, **Use
  locally**, with the node's source.  Confirming it saves exactly the source
  shown into the custom package's `atlas` package (`<custom_nodes>.atlas.<module>`,
  headed by a comment naming the server and the node's sim-atlas id) and adds
  the node from there, so a saved workflow reloads it like any other node.
  The workflow assistant cannot confirm it; it shows the install hint instead.
- `custom_nodes` (default `""`): the module name of the one package new nodes
  are written into.  `NodeDiscovery.create_custom_package` writes a skeleton;
  install it with `pip install -e`, then name it here.

```{.python continuation}
from aiflow.discovery import DiscoveryConfig

DiscoveryConfig(libraries=("my_nodes",), servers=()).save()
```

### Layout

The `layout` entry sets the sizes of the GUI's parts in pixels
(`flow_widget_width`, `flow_widget_height`, `output_widget_width`).  The panel
has no control for it; edit the file, or pass `gui_layout` to `PyironFlow`.

## Settings Priority System

When `PyironFlow` starts, it determines which GUI settings to use based on a
priority system:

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

This includes `False`: `debug=False` turns off a `true` from the config file.
A parameter left out (or passed as `None`) takes the saved setting.

### 2. Config File (Medium Priority)

The `gui` section of `~/.pyiron_aiflow_config.json`, as shown
[above](#the-config-file).

### 3. Hardcoded Defaults (Lowest Priority)

Fallback values used when no other source provides settings:

```{.python continuation}
from aiflow.gui.settings_manager import ControlSettings

# The defaults
ControlSettings(
    debug=False,
    force_module_reload=None,
    workflow_path="",
    extra_workflow_paths=[],
    recording_enabled=True,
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
```

## Using the GUI Settings Panel

### Accessing Settings

1. Open a Jupyter notebook with PyIron Flow
2. Initialize your workflow
3. Open the **Settings** sub-tab of the Flow panel

### Settings Panel Features

The panel is one form, always editable, in sections:

- **General**: debug mode, force module reload, recording results to the
  database
- **Paths**: workflow path, additional workflow paths
- **Node libraries**: the module names of node libraries, sim-atlas servers,
  and the custom nodes package
- **Database**: the instance database connection and its password
- **AI credentials**: the API keys, whether the Claude Code engine can run,
  and the OpenAI-compatible endpoint (with the Deep Agents engine)

### Saving Settings

1. Make your changes
2. Click **Save** (or **Revert** to discard them)
3. Settings are:
   - Applied immediately to all workflow tabs
   - Saved to `~/.pyiron_aiflow_config.json`, the GUI's controls to `gui`, the
     node libraries to `discovery` and the database to `database`
   - Persisted for future Jupyter sessions

A key or password is saved as soon as you store it, to the first
[place](#secrets) that takes it; the panel says which.

## Editing the Config File

You can edit the config file by hand:

```bash
nano ~/.pyiron_aiflow_config.json
```

**Important notes**:
- JSON format must be valid
- Boolean values: `true` or `false` (not `"true"` or `"false"`)
- Null values: `null` (not `"null"`)
- Paths as strings
- The `core`, `ai` and `discovery` sections apply at once; the `gui` and
  `database` sections when the next `PyironFlow` is created

To reset all settings to their defaults, remove the file:

```bash
rm ~/.pyiron_aiflow_config.json
```

This also removes the secrets kept in it, but not those in the keyring.

## Programmatic Configuration

### Setting Parameters in Constructor

Pass settings during initialization:

```python
from aiflow.gui import PyironFlow

flow = PyironFlow(
    debug=True,
    force_module_reload=True,
    workflow_path="my_workflows",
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

# The database the GUI uses, as a DatabaseSettings
print(flow.database_config)
```

### Updating Settings Dynamically

Update settings after initialization:

```{.python continuation}
from dataclasses import replace

# Start from the current settings: update_settings applies and saves every
# field, so a fresh ControlSettings would reset the others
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

`update_settings` also takes the database to use as a second argument, a
`DatabaseSettings`; without one, the database stays as it is.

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
)
```

**Benefits**:
- Keep project workflows separate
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
2. Create a new `PyironFlow` after editing the `gui` or `database` section by hand
3. Verify JSON format in config file
4. Check that the setting is in its section, not at the top level: older
   top-level keys are [ignored](#upgrading-from-an-older-config-file)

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

### A Key or Password Is Not Found

**Problem**: The panel says a secret is not set, or the database does not
connect.

**Solutions**:
1. Look at where the panel says the secret comes from: a value in an earlier
   [place](#secrets) wins over the one you expect
2. On a machine without a keyring, store it again from the panel; secrets kept
   in the file by an older version are [ignored](#upgrading-from-an-older-config-file)
3. For the database, the password belongs to one connection: changing the
   host, port, database or user needs the password stored again

### Path Configuration Issues

**Problem**: Invalid workflow path.

**Solutions**:
1. Ensure paths exist or will be created
2. Verify write permissions
3. Use absolute paths for clarity

### Module Reload Not Working

**Problem**: Code changes not reflected in workflows.

**Solutions**:
1. Set `force_module_reload=True`
2. Check that the node library is installed (`pip install -e`) and listed
   under [Node libraries](#node-libraries), or registered as a plugin
3. Verify nodes are imported correctly

```{.python continuation}
import importlib.util

flow = PyironFlow(force_module_reload=True)

# An installed library is found by its module name
print(importlib.util.find_spec("aiflow") is not None)
```

## Next Steps

- **[Execution Strategies](../execution/executors.md)** - Choose execution methods
- **[Module Reloading Guide](../MODULE_RELOADING.md)** - Deep dive into module reloading
- **[API Reference](../reference/aiflow/gui/settings_manager.md)** - Settings API documentation

## Related Topics

- [Quick Start Guide](../quick-start.md)
- [Getting Started](../getting-started.md)
- [Troubleshooting](../getting-started.md#troubleshooting)
