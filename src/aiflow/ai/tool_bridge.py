"""A socket so a Claude Code subprocess can reach the live graph.

Claude Code runs as its own process, and the graph the user is looking at lives
in the Jupyter kernel.  The agent therefore cannot call
:class:`~aiflow.ai.graph_tools.GraphToolContext` directly.

This module opens a small server in the kernel — one line-delimited JSON request
per call — and :mod:`aiflow.ai.mcp_graph_server`, launched by the agent as an
MCP stdio server, forwards tool calls to it.  The whole path is:

    claude → (stdio, MCP) → mcp_graph_server → (unix socket) → GraphToolContext

A Unix socket in a private directory is used where there is one: it is reachable
only by this user, and it never occupies a port.  On Windows the fallback is a
loopback TCP socket.  Either way every request carries a random token from a
0600 file, so another process on a shared machine cannot drive the user's canvas.
"""

from __future__ import annotations

import contextvars
import json
import os
import secrets
import socket
import socketserver
import threading
from dataclasses import dataclass
from pathlib import Path

from aiflow.ai.graph_tools import GraphToolContext

#: Nothing legitimate sends more than a workflow module; anything larger is a
#: runaway or a probe, and reading it in full would be the bug.
MAX_REQUEST_BYTES = 4 * 1024 * 1024

#: ``sockaddr_un.sun_path`` is 104 bytes on macOS and 108 on Linux, and the
#: session directory (``AI_STORAGE/sessions/<timestamp>/``) can easily be
#: longer than that.  Past this length the socket goes in a short temp dir
#: instead, and past that it falls back to loopback TCP.
MAX_SOCKET_PATH = 96


@dataclass
class ToolBridge:
    """A running bridge, and what a child process needs to reach it."""

    server: socketserver.BaseServer
    thread: threading.Thread
    address: str
    token: str
    mcp_config: Path
    env: dict[str, str]
    #: Set when the socket had to live outside the session directory.
    tempdir: Path | None = None

    def stop(self) -> None:
        """Shut the bridge down; safe to call more than once."""
        try:
            self.server.shutdown()
            self.server.server_close()
        except Exception:
            pass
        if self.address.startswith("/"):
            Path(self.address).unlink(missing_ok=True)
        if self.tempdir is not None:
            try:
                self.tempdir.rmdir()
            except OSError:
                pass


def _handler_for(ctx: GraphToolContext, kernel_context: list):
    class Handler(socketserver.StreamRequestHandler):
        # Bounds only the wait for a request to arrive.  A tool waiting for the
        # user to confirm it is not reading the socket, so this does not limit
        # how long the user may take.
        timeout = 600

        def handle(self) -> None:
            # ThreadingMixIn gives every request a fresh thread, and a fresh
            # thread starts with an empty context.  The graph tools below redraw
            # the canvas, and on ipykernel 7 a widget update from a context
            # without the cell's ``shell_parent`` raises LookupError — so put
            # the kernel's context back first.  See
            # ``capture_kernel_context`` in the GUI's ``gui_utilities``.
            for var, value in kernel_context:
                var.set(value)

            for raw in self.rfile:
                if len(raw) > MAX_REQUEST_BYTES:
                    self._reply({"ok": False, "error": "request too large"})
                    return
                try:
                    request = json.loads(raw)
                except json.JSONDecodeError as exc:
                    self._reply({"ok": False, "error": f"malformed request: {exc}"})
                    continue
                if not secrets.compare_digest(
                    str(request.get("token", "")), self.server.token
                ):
                    self._reply({"ok": False, "error": "bad token"})
                    return
                result = ctx.call(request.get("tool", ""), request.get("args") or {})
                self._reply({"ok": True, "result": result})

        def _reply(self, payload: dict) -> None:
            self.wfile.write((json.dumps(payload) + "\n").encode())
            self.wfile.flush()

    return Handler


class _UnixServer(socketserver.ThreadingUnixStreamServer):
    daemon_threads = True
    allow_reuse_address = True
    token = ""


class _TCPServer(socketserver.ThreadingTCPServer):
    daemon_threads = True
    allow_reuse_address = True
    token = ""


def start_tool_bridge(ctx: GraphToolContext, session_dir: str | Path) -> ToolBridge:
    """Serve *ctx*'s tools on a socket under *session_dir* and start listening.

    Returns the handle the caller passes to ``run_claude_code`` — ``mcp_config``
    for ``--mcp-config`` and ``env`` for the socket address and token — and must
    stop again with :meth:`ToolBridge.stop`.
    """
    session_dir = Path(session_dir)
    session_dir.mkdir(parents=True, exist_ok=True)
    token = secrets.token_urlsafe(32)
    handler = _handler_for(ctx, list(contextvars.copy_context().items()))

    path, tempdir = _socket_path(session_dir)
    if path is not None:
        path.unlink(missing_ok=True)
        server: socketserver.BaseServer = _UnixServer(str(path), handler)
        # The socket file itself is the capability; keep it to this user.
        os.chmod(path, 0o600)
        address = str(path)
    else:
        server = _TCPServer(("127.0.0.1", 0), handler)
        address = "127.0.0.1:%d" % server.server_address[1]

    server.token = token
    # A short poll interval keeps stop() quick: shutdown() waits out one poll.
    thread = threading.Thread(
        target=server.serve_forever,
        kwargs={"poll_interval": 0.05},
        name="aiflow-tool-bridge",
        daemon=True,
    )
    thread.start()

    env = {"AIFLOW_TOOL_SOCKET": address, "AIFLOW_TOOL_TOKEN": token}
    return ToolBridge(
        server=server,
        thread=thread,
        address=address,
        token=token,
        mcp_config=_write_mcp_config(session_dir, env),
        env=env,
        tempdir=tempdir,
    )


def _socket_path(session_dir: Path) -> tuple[Path | None, Path | None]:
    """Where the Unix socket can live, and the temp dir made for it if any.

    ``(None, None)`` means no usable Unix path — the caller falls back to TCP.
    """
    if not hasattr(socket, "AF_UNIX"):
        return None, None

    candidate = session_dir / "tools.sock"
    if len(str(candidate)) <= MAX_SOCKET_PATH:
        return candidate, None

    import tempfile

    tempdir = Path(tempfile.mkdtemp(prefix="aiflow-"))
    candidate = tempdir / "t.sock"
    if len(str(candidate)) <= MAX_SOCKET_PATH:
        return candidate, tempdir
    tempdir.rmdir()
    return None, None


def _write_mcp_config(session_dir: Path, env: dict[str, str]) -> Path:
    """The ``--mcp-config`` file that tells Claude Code how to start the proxy.

    ``sys.executable`` is named explicitly: the agent inherits the kernel's
    environment variables but not its interpreter, and the proxy has to import
    the same ``aiflow.ai``.
    """
    import sys

    config = {
        "mcpServers": {
            "aiflow": {
                "command": sys.executable,
                "args": ["-m", "aiflow.ai.mcp_graph_server"],
                "env": {**env, "PYTHONPATH": os.environ.get("PYTHONPATH", "")},
            }
        }
    }
    path = session_dir / "mcp_config.json"
    path.write_text(json.dumps(config, indent=2), encoding="utf-8")
    return path


# --------------------------------------------------------------------------- #
#  Client side (runs inside the MCP proxy process)                             #
# --------------------------------------------------------------------------- #


def call_over_bridge(
    tool: str,
    args: dict,
    address: str | None = None,
    token: str | None = None,
    connect_timeout: float = 10.0,
) -> str:
    """Ask the kernel to run *tool*, and return what it said.

    Only reaching the canvas is timed.  The reply is waited for as long as it
    takes, because a destructive tool waits for the user to approve it, and
    giving up first would tell the model the call failed while the kernel
    still runs it once the user clicks.

    Errors come back as text rather than exceptions for the same reason they do
    in :meth:`GraphToolContext.call`: the model is the reader, and it can act on
    a sentence but not on a stack trace.
    """
    address = address or os.environ.get("AIFLOW_TOOL_SOCKET", "")
    token = token or os.environ.get("AIFLOW_TOOL_TOKEN", "")
    if not address:
        return "Error: no aiflow canvas is connected to this session."

    try:
        if address.startswith("/"):
            sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            sock.settimeout(connect_timeout)
            sock.connect(address)
        else:
            host, _, port = address.rpartition(":")
            sock = socket.create_connection((host, int(port)), timeout=connect_timeout)
    except OSError as exc:
        return f"Error: the aiflow canvas is not reachable ({exc})."
    sock.settimeout(None)

    try:
        payload = json.dumps({"token": token, "tool": tool, "args": args}) + "\n"
        sock.sendall(payload.encode())
        with sock.makefile("r") as stream:
            line = stream.readline()
    except OSError as exc:
        return f"Error: the call to {tool} was cut off ({exc})."
    finally:
        sock.close()

    if not line:
        return f"Error: the canvas closed the connection during {tool}."
    try:
        response = json.loads(line)
    except json.JSONDecodeError:
        return f"Error: the canvas sent an unreadable reply to {tool}."
    if not response.get("ok"):
        return f"Error: {response.get('error', 'the call was rejected')}."
    return response.get("result", "")
