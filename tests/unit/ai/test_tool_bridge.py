"""The socket that lets a Claude Code subprocess act on the live canvas.

What is tested is the part that carries the risk: that a call crosses the
process boundary intact, that a caller without the token is refused, and that a
malformed request cannot take the kernel's server down.  The MCP proxy's
handlers are tested on their own when the optional ``mcp`` package is installed;
running it against a real agent is not.
"""

import asyncio
import json
import os
import socket
import threading

import pytest

from aiflow.ai.graph_tools import GraphToolContext
from aiflow.ai.tool_bridge import call_over_bridge, start_tool_bridge

#: A node of the toy library (``tests/unit/fixtures/toy_nodes``).
BULK = "toy_nodes.structure.Bulk"


@pytest.fixture
def bridge(tmp_path, toy_library):
    from aiflow.gui.flow_widget import PyironFlowWidget
    from aiflow.gui.reactflow import ReactFlowWidget

    widget = PyironFlowWidget(
        workflow_path=str(tmp_path),
        nodes_path=str(toy_library),
        flow_widget=ReactFlowWidget(),
    )
    ctx = GraphToolContext(widget, auto_approve=True)
    running = start_tool_bridge(ctx, tmp_path)
    running.ctx = ctx  # for the tests to assert against
    try:
        yield running
    finally:
        running.stop()


def _send(bridge, payload: dict) -> dict:
    sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    sock.settimeout(10)
    sock.connect(bridge.address)
    try:
        sock.sendall((json.dumps(payload) + "\n").encode())
        with sock.makefile("r") as stream:
            return json.loads(stream.readline())
    finally:
        sock.close()


def test_a_tool_call_crosses_the_socket_and_changes_the_graph(bridge):
    result = call_over_bridge(
        "add_node",
        {"node_path": BULK, "label": "al"},
        address=bridge.address,
        token=bridge.token,
    )

    assert "Added 'al'" in result
    assert "al" in bridge.ctx.graph.nodes


def test_the_environment_variables_alone_are_enough_to_call(bridge, monkeypatch):
    # This is how the proxy process finds the kernel: env, nothing else.
    monkeypatch.setenv("AIFLOW_TOOL_SOCKET", bridge.address)
    monkeypatch.setenv("AIFLOW_TOOL_TOKEN", bridge.token)

    assert "empty" in call_over_bridge("list_nodes", {})


def test_a_wrong_token_is_refused_and_nothing_runs(bridge):
    response = _send(
        bridge,
        {
            "token": "guess",
            "tool": "add_node",
            "args": {"node_path": BULK, "label": "al"},
        },
    )

    assert response == {"ok": False, "error": "bad token"}
    assert bridge.ctx.graph.nodes == {}


def test_a_malformed_request_is_answered_and_the_server_survives(bridge):
    sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    sock.settimeout(10)
    sock.connect(bridge.address)
    sock.sendall(b"{not json\n")
    with sock.makefile("r") as stream:
        response = json.loads(stream.readline())
    sock.close()

    assert response["ok"] is False
    assert "malformed" in response["error"]
    # Still serving.
    assert "empty" in call_over_bridge(
        "list_nodes", {}, address=bridge.address, token=bridge.token
    )


def test_an_unknown_tool_comes_back_as_advice_not_a_crash(bridge):
    result = call_over_bridge(
        "reformat_hard_drive", {}, address=bridge.address, token=bridge.token
    )

    assert result.startswith("Error: no tool named")


def test_the_socket_is_private_to_this_user(bridge):
    assert oct(os.stat(bridge.address).st_mode)[-3:] == "600"


def test_the_mcp_config_names_this_interpreter_and_carries_the_token(bridge):
    import sys

    config = json.loads(bridge.mcp_config.read_text())["mcpServers"]["aiflow"]

    assert config["command"] == sys.executable
    assert config["args"] == ["-m", "aiflow.ai.mcp_graph_server"]
    assert config["env"]["AIFLOW_TOOL_TOKEN"] == bridge.token
    assert config["env"]["AIFLOW_TOOL_SOCKET"] == bridge.address


def test_calling_with_no_address_configured_says_so(monkeypatch):
    monkeypatch.delenv("AIFLOW_TOOL_SOCKET", raising=False)

    assert "no aiflow canvas" in call_over_bridge("list_nodes", {})


def test_calling_a_stopped_bridge_reports_it_rather_than_hanging(bridge):
    bridge.stop()

    result = call_over_bridge(
        "list_nodes", {}, address=bridge.address, token=bridge.token, connect_timeout=5
    )

    assert "not reachable" in result


@pytest.mark.slow
def test_a_call_waits_as_long_as_the_user_takes_to_approve_it(bridge, tmp_path):
    def approve_later(pending):
        timer = threading.Timer(1.0, ctx.resolve, (pending.id, True))
        timer.daemon = True
        timer.start()

    ctx = GraphToolContext(bridge.ctx.widget, confirm=approve_later)
    ctx.call("add_node", {"node_path": BULK, "label": "al"})
    asking = start_tool_bridge(ctx, tmp_path / "asking")
    try:
        result = call_over_bridge(
            "delete_node",
            {"label": "al"},
            address=asking.address,
            token=asking.token,
            connect_timeout=0.2,  # far shorter than the user takes to answer
        )
    finally:
        asking.stop()

    assert "Deleted 'al'" in result


def test_stopping_twice_is_harmless(bridge):
    bridge.stop()
    bridge.stop()


def test_concurrent_calls_are_all_served(bridge):
    results: list[str] = []
    lock = threading.Lock()

    def call(i):
        out = call_over_bridge(
            "add_node",
            {"node_path": BULK, "label": f"n{i}"},
            address=bridge.address,
            token=bridge.token,
        )
        with lock:
            results.append(out)

    threads = [threading.Thread(target=call, args=(i,)) for i in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=30)

    assert len(results) == 4
    assert all("Added" in r for r in results)
    assert len(bridge.ctx.graph.nodes) == 4


@pytest.mark.slow
def test_the_mcp_server_advertises_exactly_the_shared_tool_registry():
    pytest.importorskip("mcp")
    from aiflow.ai.graph_tools import TOOL_SPECS
    from aiflow.ai.mcp_graph_server import _list_tools, build_server

    assert build_server() is not None
    listed = asyncio.run(_list_tools(None, None)).tools
    assert TOOL_SPECS
    assert [t.name for t in listed] == [s.name for s in TOOL_SPECS]
    assert [t.input_schema for t in listed] == [s.parameters for s in TOOL_SPECS]


def test_the_mcp_server_forwards_a_call_over_the_bridge(monkeypatch):
    pytest.importorskip("mcp")
    from mcp.types import CallToolRequestParams

    from aiflow.ai import mcp_graph_server

    calls = []

    def fake_bridge(name, arguments):
        calls.append((name, arguments))
        return "Added bulk"

    monkeypatch.setattr(mcp_graph_server, "call_over_bridge", fake_bridge)
    params = CallToolRequestParams(name="add_node", arguments={"label": "bulk"})
    result = asyncio.run(mcp_graph_server._call_tool(None, params))

    assert calls == [("add_node", {"label": "bulk"})]
    assert [c.text for c in result.content] == ["Added bulk"]
    assert not result.is_error
