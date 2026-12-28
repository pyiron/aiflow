"""The canvas of a server on a cluster: ``python -m aiflow.gui.remote <host>``.

Runs on the user's computer.  One SSH connection starts :mod:`aiflow.gui.serve` on
*host*, unless it is running, and tunnels a local port to its socket, so the
browser and :mod:`aiflow.gui.mcp_bridge` find the canvas on ``localhost`` as if it
ran here.  The server, and with it the graph and its runs, outlives the connection.
See ``docs/user-guide/remote-canvas.md``.
"""

from __future__ import annotations

import argparse
import shlex
import subprocess

from aiflow.gui.serve import DEFAULT_PORT

#: ssh's own exit status, when it could not connect or lost the connection.
_SSH_FAILED = 255


def default_socket(host: str) -> str:
    """The server's socket on *host*, in a directory named after the user there.

    In ``/tmp``, because a socket belongs to one machine and a cluster's home
    directories are shared by several.
    """
    config = subprocess.run(
        ["ssh", "-G", host], check=True, capture_output=True, text=True
    ).stdout
    user = dict(line.partition(" ")[::2] for line in config.splitlines())["user"]
    return f"/tmp/aiflow-{user}/gui.sock"


def ssh(host: str, script: str, *options: str) -> int:
    """Run *script* in a login shell on *host*, which finds ``sbatch`` and the
    user's tools, and return its exit status.  ssh asks for a password or a
    one-time code on the terminal."""
    command = ["ssh", "-T", *options, host, f"bash -lc {shlex.quote(script)}"]
    with subprocess.Popen(command, stdin=subprocess.PIPE) as process:
        return process.wait()


def connect(host: str, port: int, path: str, server: str) -> int:
    """Hold the tunnel until the user ends it, or *server* does not start.

    A lost connection is not dialled again unasked: where a login needs a
    one-time code, unattended attempts fail and can lock the account.
    """
    # `cat` ends with the connection, so nothing but the server stays behind.
    script = (
        f"{server} --background && "
        f"echo 'Canvas: http://localhost:{port}  (Ctrl+C disconnects)' && cat >/dev/null"
    )
    options = ["-L", f"127.0.0.1:{port}:{path}"]
    options += ["-o", "ExitOnForwardFailure=yes"]
    options += ["-o", "ServerAliveInterval=15", "-o", "ServerAliveCountMax=4"]
    while (status := ssh(host, script, *options)) == _SSH_FAILED:
        input(f"No connection to {host}. Press Enter to connect again. ")
    return status


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m aiflow.gui.remote",
        description="Show the canvas of an aiflow server on a cluster.",
        epilog="Further arguments go to aiflow.gui.serve when it is started.",
    )
    parser.add_argument("host", help="the login node, as you give it to ssh")
    parser.add_argument(
        "--python",
        default="python",
        help="shell command that runs the cluster's Python, "
        "e.g. 'cd ~/aiflow_env && pixi run python'",
    )
    parser.add_argument("--port", type=int, default=DEFAULT_PORT, help="local port")
    parser.add_argument(
        "--socket", help="the server's socket (default: /tmp/aiflow-<user>/gui.sock)"
    )
    parser.add_argument(
        "--stop", action="store_true", help="stop the server; unsaved graphs are lost"
    )
    args, serve_args = parser.parse_known_args(argv)

    path = args.socket or default_socket(args.host)
    server = f"{args.python} -m aiflow.gui.serve " + shlex.join(
        ["--socket", path, *serve_args]
    )
    try:
        if args.stop:
            return ssh(args.host, f"{server} --stop")
        return connect(args.host, args.port, path, server)
    except KeyboardInterrupt:
        print("\nDisconnected. The server keeps running.")
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
