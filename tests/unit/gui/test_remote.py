"""The canvas of a server on another machine: its private socket, the server that
outlives a connection, and the connection."""

import asyncio
import os
import pathlib
import shutil
import tempfile

import pytest
from tornado.testing import bind_unused_port

import aiflow
from aiflow.gui import mcp_bridge, remote, serve

SRC = pathlib.Path(aiflow.__file__).parents[1]


@pytest.fixture
def directory():
    """A private directory with a short name: a socket's path has at most about
    100 characters."""
    path = pathlib.Path(tempfile.mkdtemp(dir="/tmp"))
    yield path
    shutil.rmtree(path)


@pytest.mark.slow
def test_a_background_server_is_private_and_started_once(directory, monkeypatch, capfd):
    monkeypatch.setenv("PYTHONPATH", str(SRC))  # for the server's own process
    path = directory / "gui.sock"
    try:
        serve.main(["--socket", str(path), "--background"])
        pid = serve.running_pid(path)
        assert pid is not None
        assert os.getsid(pid) == pid  # does not end with this session
        assert path.stat().st_mode & 0o777 == 0o600

        serve.main(["--socket", str(path), "--background"])
        assert serve.running_pid(path) == pid
        assert f"already running on {os.uname().nodename}" in capfd.readouterr().out
        with pytest.raises(SystemExit, match="already serves"):
            serve.main(["--socket", str(path)])
    finally:
        serve.main(["--socket", str(path), "--stop"])
    os.waitpid(pid, 0)
    assert serve.running_pid(path) is None  # its socket file is still there


@pytest.mark.slow
def test_a_background_server_that_fails_says_why(directory, monkeypatch):
    monkeypatch.setenv("PYTHONPATH", str(SRC))
    arguments = ["--socket", str(directory / "gui.sock"), "--background"]
    with pytest.raises(SystemExit, match="no_such_workflow.py"):
        serve.main([*arguments, "no_such_workflow.py"])


@pytest.mark.parametrize("mode", [0o755, 0o710, 0o777])
def test_a_socket_directory_others_can_enter_is_refused(directory, mode):
    directory.chmod(mode)
    with pytest.raises(SystemExit, match="closed to others"):
        serve.main(["--socket", str(directory / "gui.sock")])


def test_a_lost_connection_is_dialled_again_only_when_the_user_says_so(
    tmp_path, monkeypatch
):
    calls = tmp_path / "calls"
    ssh = tmp_path / "ssh"  # loses the first connection, ends the second
    ssh.write_text(
        "#!/bin/sh\n"
        'if [ "$1" = -G ]; then echo "host cluster"; echo "user alice"; exit; fi\n'
        f'echo "$@" >> {calls}\n'
        f'[ "$(wc -l < {calls})" -gt 1 ] || exit 255\n'
    )
    ssh.chmod(0o755)
    monkeypatch.setenv("PATH", str(tmp_path), prepend=os.pathsep)
    asked = []
    monkeypatch.setattr(
        "builtins.input", lambda _: asked.append(len(calls.read_text().splitlines()))
    )

    assert remote.main(["cluster", "--port", "9001", "--workflows", "my flows"]) == 0
    assert asked == [1]
    first, second = calls.read_text().splitlines()
    assert first == second
    assert "-L 127.0.0.1:9001:/tmp/aiflow-alice/gui.sock" in first


def test_the_bridge_says_when_the_connection_closes_during_a_call():
    async def scenario():
        sock, port = bind_unused_port()

        async def drop(reader, writer):
            await reader.readuntil(b"\r\n\r\n")
            writer.close()

        async with await asyncio.start_server(drop, sock=sock):
            return await mcp_bridge.call(port, "run_workflow", {})

    answer = asyncio.run(scenario())
    assert answer.startswith("Error") and "may be going on" in answer
