# The canvas on a cluster

Workflows that run on a cluster are easiest to control from there: `SlurmExecutor`
calls `sbatch`, stored results are files, and the database holds the paths of those
files.  So the whole of aiflow runs on a login node, and only the canvas shows on
your own computer, in a browser or [in Claude Code](claude-code.md):

```
your computer:  browser, Claude → localhost:8765
                       │ SSH
login node:     aiflow.gui.serve → database, stored results, sbatch
```

## Before the first connection

On the cluster you need:

- **aiflow** with the `gui` extra and the built widget, in the same version as on
  your computer, and the node libraries your workflows use.
- **The settings** of that account, `~/.pyiron_aiflow_config.json`: the storage
  paths and the [database](settings.md#database).  You can enter them later in the
  canvas' settings panel.
- **A login node that allows long-running processes.**  Name one node, not an
  address that leads to a different node each time: the server runs on the node
  where you started it.

## Connect

In a terminal on your computer, in the environment aiflow is installed in:

```bash
python -m aiflow.gui.remote login01 --python 'cd ~/aiflow_env && pixi run python'
```

`login01` is the node as you give it to `ssh`, so an alias from `~/.ssh/config`
works.  `--python` is the shell command that runs the cluster's Python (default:
`python`).  ssh asks for a password or one-time code as usual, once per connection.
Then open the address it prints.

The command starts the server on the cluster if it isn't running and holds the
connection until you press Ctrl+C.  `--port` changes the local port, and further
arguments, such as `--workflows DIR` or workflow files, go to the server when it is
started.

For Claude Code, `.claude/launch.json` then only names the address.  The other files
are [as for a local canvas](claude-code.md#set-up-a-project), and the session stays a
**local** one:

```json
{
  "version": "0.0.1",
  "configurations": [
    {"name": "aiflow-cluster", "url": "http://localhost:8765", "port": 8765}
  ]
}
```

A local canvas uses the same port, so stop it before you connect.

## Disconnect, reconnect, stop

- **The server keeps running** when you disconnect or the connection breaks, with the
  open graphs and their runs.  The page reconnects by itself once the connection is
  back.
- **After a broken connection**, press Enter in the terminal to connect again.  It
  doesn't try by itself, because a login that needs a one-time code would fail.
- **Stop the server** with the same command and `--stop`, for example to use a new
  version of aiflow.  Graphs that aren't saved are lost, and so are runs in the server
  itself; jobs already in the queue go on and can be recovered in the Database panel.

## Who can reach it

The server has no password.  It listens on a socket file, by default
`/tmp/aiflow-<user>/gui.sock`, in a directory only you can enter; other users of the
login node can't connect.  On your own computer the canvas is a local port, as
without a cluster.

## If it doesn't connect

- **`ssh` reports a refused forwarding**: the cluster's SSH server must allow
  `AllowStreamLocalForwarding`, which is its default.
- **The server is gone after you disconnect**: some clusters end all processes of a
  user who logs out.  `loginctl enable-linger` prevents that where it is allowed.
- **Another reason**: the server's log is `gui.log`, next to the socket.
