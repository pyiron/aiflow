"""The canvas as a local web page, without Jupyter: ``python -m aiflow.gui.serve``.

One process holds the graph.  The browser edits it through the same widget the
notebook shows, its synced traits going over a WebSocket instead of a Jupyter
comm; an agent edits it through the graph tools (``POST /call``, which
:mod:`aiflow.gui.mcp_bridge` offers as MCP tools).  See
``docs/user-guide/claude-code.md``.

The server runs workflows, i.e. arbitrary code, and has no password.  It listens on
the loopback interface only and refuses requests that another web page sends
(:meth:`_LocalOnly.prepare`).  Other users of the same machine can reach a port, so
on a shared machine give it a ``--socket`` instead, a file only its owner can open;
:mod:`aiflow.gui.remote` does that on a cluster and tunnels to it.
"""

from __future__ import annotations

import argparse
import asyncio
import http.client
import json
import os
import pathlib
import signal
import socket
import subprocess
import sys
import threading
import time

import tornado.httpserver
import tornado.netutil
import tornado.web
import tornado.websocket

from aiflow.ai.graph_tools import READ_ONLY_TOOLS, GraphToolContext
from aiflow.core import Workflow
from aiflow.gui.gui import PyironFlow
from aiflow.gui.reactflow import ReactFlowWidget

DEFAULT_PORT = 8765

_STATIC = pathlib.Path(__file__).parent / "static"

_PAGE = """<!doctype html>
<html lang="en">
<meta charset="utf-8">
<title>aiflow</title>
<link rel="icon" href="data:,">
<link rel="stylesheet" href="/static/widget.css">
<style>
  html, body { margin: 0; height: 100%; overflow: hidden; }
  /* The widget sets fixed heights for a notebook cell; here it fills the page. */
  #canvas { height: 100vh !important; }
  #canvas > div:first-child {
    flex: 1 1 0 !important; height: auto !important; min-height: 0;
  }
  #lost {
    position: fixed; inset: 0 0 auto 0; z-index: 9999; padding: 8px; text-align: center;
    font: 14px sans-serif; background: #b91c1c; color: #fff;
  }
</style>
<div id="canvas"></div>
<div id="lost" hidden>No connection to the aiflow server. This page reloads when it is back.</div>
<script type="module">
  import { render } from "/static/widget.js";

  // The part of anywidget's model the canvas uses, over a WebSocket.
  const state = {}, listeners = {}, unsent = {};
  const changed = (name) =>
    [...(listeners["change:" + name] ?? [])].forEach((callback) => callback());
  const socket = new WebSocket(`ws://${location.host}/ws`);
  const model = {
    get: (name) => state[name],
    set: (name, value) => {
      if (state[name] === value) return;
      state[name] = unsent[name] = value;
      changed(name);
    },
    save_changes: () => {
      socket.send(JSON.stringify(unsent));
      for (const name in unsent) delete unsent[name];
    },
    on: (event, callback) => (listeners[event] ??= []).push(callback),
    off: (event, callback) => {
      listeners[event] = (listeners[event] ?? []).filter((f) => callback && f !== callback);
    },
  };

  let rendered = false;
  socket.onmessage = (message) => {
    const update = JSON.parse(message.data);
    Object.assign(state, update);
    if (rendered) Object.keys(update).forEach(changed);
    else render({ model, el: document.getElementById("canvas") });
    rendered = true;
  };
  socket.onclose = () => {
    document.getElementById("lost").hidden = false;
    setInterval(() => fetch("/").then(() => location.reload(), () => {}), 1000);
  };
</script>
</html>
"""


class CanvasServer:
    """One :class:`~aiflow.gui.gui.PyironFlow`, its browsers and its agent."""

    def __init__(self, flow: PyironFlow):
        self.flow = flow
        self.widget = flow._shared_flow_widget
        #: The canvas' own traits: not the bundle, which the page loads itself,
        #: nor what ipywidgets adds.
        self.names = sorted(
            name
            for name in ReactFlowWidget.class_own_traits(sync=True)
            if not name.startswith("_")
        )
        self.browsers: set[_Browser] = set()
        self.loop: asyncio.AbstractEventLoop | None = None
        self._received = threading.local()
        self.widget.observe(
            self._send_change, names=[n for n in self.names if n != "commands"]
        )

    def app(self) -> tornado.web.Application:
        return tornado.web.Application(
            [
                (r"/", _Page),
                (r"/ws", _Browser, {"server": self}),
                (r"/call", _Call, {"server": self}),
                (r"/status", _Status),
                (r"/static/(.*)", _Static, {"path": str(_STATIC)}),
            ],
            websocket_max_message_size=2**28,
        )

    # -- browsers ----------------------------------------------------------- #

    def state(self) -> dict[str, str]:
        return {name: getattr(self.widget, name) for name in self.names}

    def receive(self, browser: _Browser, update: dict[str, str]) -> None:
        """Set the traits a browser changed, on the event loop."""
        self._received.browser, self._received.update = browser, update
        try:
            for name, value in update.items():
                if name in self.names:
                    setattr(self.widget, name, value)
        finally:
            self._received.browser = None

    def _send_change(self, change) -> None:
        """Send a changed trait to every browser but the one it came from.
        Runs on whichever thread set the trait."""
        name, value = change["name"], change["new"]
        source = getattr(self._received, "browser", None)
        if source is not None and self._received.update.get(name) != value:
            source = None  # set by a command's handler, so its browser needs it
        if self.loop is not None:
            self.loop.call_soon_threadsafe(self._broadcast, {name: value}, source)

    def _broadcast(self, update: dict[str, str], source: _Browser | None) -> None:
        for browser in self.browsers - {source}:
            browser.write_message(json.dumps(update))

    # -- the agent ---------------------------------------------------------- #

    def call(self, name: str, args: dict) -> str:
        """Run graph tool *name* on the active tab and return the text for the
        agent.  Blocks until it is done, so it never runs on the event loop.

        Nothing is confirmed on the canvas: the agent's client asks the user.
        """
        tab = self.flow._active_widget
        if name not in READ_ONLY_TOOLS:
            tab.log("info", f"[agent] {name} {json.dumps(args)[:200]}")
        if name in ("run_node", "run_workflow"):
            return self._run(tab, args.get("label") if name == "run_node" else None)
        tools = GraphToolContext(tab, auto_approve=True, verify="constructs")
        if name in READ_ONLY_TOOLS:
            return tools.call(name, args)
        with tab.lock:  # one undo step per call
            before, positions = (
                tab._graph_code_snapshot(),
                tab._current_frontend_positions(),
            )
            text = tools.call(name, args)
            if before is not None:
                tab._record_undo_snapshot(before, None, positions)
        return text

    @staticmethod
    def _run(tab, label: str | None) -> str:
        """Run node *label*, or the whole graph, as the canvas does: off the
        lock, with live status, questions and a Stop button."""
        with tab.lock:
            graph = tab.graph
            if tab.is_running:
                return "Error: a run is in progress. Wait for it, or ask the user to press Stop."
            if label is None:
                tab.run_graph()
            elif label in graph.nodes:
                tab._dispatch_node_command("run", label)
            else:
                return f"Error: no node labelled {label!r}. Nodes: {', '.join(graph.nodes)}."
            thread = tab._run_thread
        thread.join()
        result, failure, cancelled, elapsed = tab._run_outcome
        if cancelled:
            return f"The user stopped the run after {elapsed:.1f} s."
        if failure is not None:
            return f"Error: the run failed.\n{failure[1][-3000:]}"
        queued = [s.describe() for s in graph.last_submissions]
        queued += [f.describe() for f in graph.last_job_failures]
        if queued:
            return "The run ended without waiting for the queue:\n" + "\n".join(queued)
        outputs = {label: result} if label is not None else result
        lines = [
            f"  {node}: " + ", ".join(f"{p}={v!r:.200}" for p, v in ports.items())
            for node, ports in outputs.items()
        ]
        return f"Finished in {elapsed:.1f} s. Outputs:\n" + "\n".join(lines)


class _LocalOnly(tornado.web.RequestHandler):
    """Answers this machine's own requests only."""

    def prepare(self) -> None:
        # A web page elsewhere can address localhost too.  Its requests carry
        # its own origin, or its own host name if that name resolves to here.
        origin = self.request.headers.get("Origin")
        if self.request.host_name not in ("localhost", "127.0.0.1") or (
            origin is not None and origin != f"http://{self.request.host}"
        ):
            raise tornado.web.HTTPError(403)


class _Page(_LocalOnly):
    def get(self) -> None:
        self.write(_PAGE)


class _Status(_LocalOnly):
    def get(self) -> None:
        self.write({"pid": os.getpid()})


class _Static(_LocalOnly, tornado.web.StaticFileHandler):
    def set_extra_headers(self, path: str) -> None:
        self.set_header("Cache-Control", "no-cache")  # a rebuilt widget shows


class _Call(_LocalOnly):
    def initialize(self, server: CanvasServer) -> None:
        self.server = server

    def check_xsrf_cookie(self) -> None:
        """Not needed: ``prepare`` refuses other pages."""

    async def post(self) -> None:
        call = json.loads(self.request.body)
        self.write(
            {
                "text": await asyncio.to_thread(
                    self.server.call, call["name"], call["arguments"]
                )
            }
        )


class _Browser(_LocalOnly, tornado.websocket.WebSocketHandler):
    def initialize(self, server: CanvasServer) -> None:
        self.server = server

    def open(self) -> None:
        self.server.loop = asyncio.get_running_loop()
        self.write_message(json.dumps(self.server.state()))
        self.server.browsers.add(self)

    def on_message(self, message) -> None:
        self.server.receive(self, json.loads(message))

    def on_close(self) -> None:
        self.server.browsers.discard(self)


def running_pid(path: pathlib.Path) -> int | None:
    """The process serving the socket *path*, ``None`` when there is none."""
    connection = http.client.HTTPConnection("localhost")
    connection.sock = socket.socket(socket.AF_UNIX)
    try:
        connection.sock.connect(str(path))
        connection.request("GET", "/status")
        return json.load(connection.getresponse())["pid"]
    except (FileNotFoundError, ConnectionError):
        return None
    finally:
        connection.close()


def _private_directory(path: pathlib.Path) -> None:
    """Create *path* for this user alone, or refuse one that others can enter:
    they could reach the socket in it, or have put their own there."""
    path.mkdir(mode=0o700, exist_ok=True)
    status = path.lstat()
    if status.st_uid != os.getuid() or status.st_mode & 0o077:
        raise SystemExit(f"{path} must belong to you and be closed to others (0700).")


def _start_in_background(path: pathlib.Path, argv: list[str]) -> None:
    """Have a server on the socket *path* that outlives this process: the one
    already running, else a new one with the arguments *argv*."""
    log = path.with_suffix(".log")
    pid, state = running_pid(path), "already running"
    if pid is None:
        with open(log, "wb") as output:
            process = subprocess.Popen(
                [sys.executable, "-m", "aiflow.gui.serve", *argv],
                stdin=subprocess.DEVNULL,
                stdout=output,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
        while (pid := running_pid(path)) is None:
            if process.poll() is not None:
                raise SystemExit(
                    f"The server did not start:\n{log.read_text()[-3000:]}"
                )
            time.sleep(0.2)
        state = "started"
    print(
        f"aiflow server {state} on {socket.gethostname()}, process {pid}, log {log}",
        flush=True,
    )


async def _serve(server: CanvasServer, port: int, path: pathlib.Path | None) -> None:
    if path is None:
        server.app().listen(port, address="127.0.0.1")
        print(f"aiflow canvas: http://localhost:{port}", flush=True)
    else:
        listener = tornado.netutil.bind_unix_socket(str(path), mode=0o600)
        tornado.httpserver.HTTPServer(server.app()).add_socket(listener)
        print(f"aiflow canvas: {path}", flush=True)
    await asyncio.Event().wait()


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="python -m aiflow.gui.serve", description="Serve the canvas on localhost."
    )
    parser.add_argument("files", nargs="*", help="workflow files to open, one per tab")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    parser.add_argument(
        "--socket",
        type=pathlib.Path,
        help="listen on this Unix socket, which only you can open, not on a port",
    )
    action = parser.add_mutually_exclusive_group()
    action.add_argument(
        "--background",
        action="store_true",
        help="start the server on --socket detached, unless it is running, and return",
    )
    action.add_argument(
        "--stop", action="store_true", help="stop the server on --socket"
    )
    parser.add_argument(
        "--workflows", help="workflow directory (default: the one in the settings)"
    )
    argv = sys.argv[1:] if argv is None else argv
    args = parser.parse_args(argv)

    if args.socket is not None:
        _private_directory(args.socket.parent)
    elif args.background or args.stop:
        parser.error("--background and --stop need --socket")
    if args.background:
        rest = [a for a in argv if a != "--background"]
        return _start_in_background(args.socket, rest)
    if args.socket is not None:
        pid = running_pid(args.socket)
        if args.stop:
            if pid is not None:
                os.kill(pid, signal.SIGTERM)
            print("No server is running." if pid is None else f"Stopped process {pid}.")
            return
        if pid is not None:
            raise SystemExit(f"Process {pid} already serves {args.socket}.")

    # Runs are off the main thread, where a windowed matplotlib backend crashes.
    os.environ["MPLBACKEND"] = "Agg"
    flow = PyironFlow(
        wf_list=[Workflow.load(f) for f in args.files] or None,
        workflow_path=args.workflows,
    )
    try:
        asyncio.run(_serve(CanvasServer(flow), args.port, args.socket))
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
