# The canvas in Claude Code

The canvas also runs as a local web page, without Jupyter.  In the Code tab of
the Claude desktop app you can keep it open in the Browser pane while Claude
builds, edits and runs the workflow on it.  Both of you work on the same graph:
Claude sees your edits, and you see each of Claude's as it happens.

Two processes make this work:

- `python -m aiflow.gui.serve` holds the graph and serves the canvas on
  `http://localhost:8765`.
- `python -m aiflow.gui.mcp_bridge` is an MCP server that passes Claude's calls
  on to it.  Its tools are those of the workflow assistant in the AI panel.

## Set up a project

Add three files to the folder you open in Claude Code.  The commands below use
pixi; without it, replace `pixi run python` by your environment's `python`.

`.claude/launch.json` lets the app start the canvas:

```json
{
  "version": "0.0.1",
  "configurations": [
    {
      "name": "aiflow",
      "runtimeExecutable": "pixi",
      "runtimeArgs": ["run", "python", "-m", "aiflow.gui.serve"],
      "port": 8765,
      "autoPort": false
    }
  ]
}
```

`.mcp.json` gives Claude the tools:

```json
{
  "mcpServers": {
    "aiflow": {
      "command": "pixi",
      "args": ["run", "python", "-m", "aiflow.gui.mcp_bridge"]
    }
  }
}
```

`.claude/settings.json` lets Claude read and edit the canvas freely, and makes it
ask before it runs, deletes, replaces or saves anything:

```json
{
  "permissions": {
    "allow": [
      "mcp__aiflow__get_workflow_code",
      "mcp__aiflow__list_nodes",
      "mcp__aiflow__list_edges",
      "mcp__aiflow__get_node_source",
      "mcp__aiflow__search_node_library",
      "mcp__aiflow__list_saved_workflows",
      "mcp__aiflow__add_node",
      "mcp__aiflow__add_edge",
      "mcp__aiflow__set_node_input",
      "mcp__aiflow__rename_node"
    ],
    "ask": [
      "mcp__aiflow__validate_workflow",
      "mcp__aiflow__delete_node",
      "mcp__aiflow__delete_edge",
      "mcp__aiflow__clear_workflow",
      "mcp__aiflow__apply_workflow_code",
      "mcp__aiflow__run_workflow",
      "mcp__aiflow__run_node",
      "mcp__aiflow__save_workflow",
      "mcp__aiflow__load_workflow",
      "mcp__aiflow__create_node_in_library"
    ]
  }
}
```

Then start a **local** session in that folder, approve the `aiflow` MCP server
once, and ask for example: "Open the aiflow canvas and load `my_workflow`."

`serve` takes workflow files to open, `--workflows` for the workflow directory
(by default the one in the settings) and `--port`.  A port other than 8765 also
goes into `launch.json` and, as `--port`, into the bridge's arguments.

## Good to know

- **Undo** on the canvas also takes back Claude's edits, one call at a time.
- **Runs** that Claude starts show live status and can be stopped on the canvas.
  A node that asks a question asks it there.
- **Save** what you want to keep: the graph lives in the server, and stopping the
  server discards what is not saved.
- **Outputs** show as in the notebook: figures, tables, nglview structures.  Other
  live ipywidgets need Jupyter.
- **Only on your own computer.**  The server runs workflows, so it accepts local
  requests only, and none from other web pages.  It has no password: on a shared
  login node other users could reach its port.  For a cluster, see
  [The canvas on a cluster](remote-canvas.md).
