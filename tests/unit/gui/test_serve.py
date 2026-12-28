"""The canvas without Jupyter: what the browser and the agent see of one graph."""

import asyncio
import json
import pathlib
import re
import threading

import pytest
from tornado.httpclient import AsyncHTTPClient, HTTPClientError, HTTPRequest
from tornado.httpserver import HTTPServer
from tornado.testing import bind_unused_port
from tornado.websocket import websocket_connect

from aiflow.ai.graph_tools import TOOL_SPECS
from aiflow.core import Workflow
from aiflow.gui import mcp_bridge
from aiflow.gui.gui import PyironFlow
from aiflow.gui.serve import CanvasServer
from fixtures.nodes import Add, Mul

DOC = pathlib.Path(__file__).parents[3] / "docs/user-guide/claude-code.md"


class Browser:
    """A page: the traits it was sent, and a way to set them."""

    def __init__(self, socket):
        self.socket, self.state = socket, {}

    async def until(self, condition):
        while not condition(self.state):
            message = await asyncio.wait_for(self.socket.read_message(), 20)
            self.state.update(json.loads(message))

    async def command(self, command: str, payload: str) -> None:
        self.count = getattr(self, "count", 0) + 1
        text = f"{command}: {payload} - {self.count}"
        await self.socket.write_message(json.dumps({"commands": text}))


@pytest.fixture
def canvas(tmp_path):
    """``canvas(scenario)`` serves ``a -> b`` and runs
    ``scenario(tab, port, browser)`` against it."""
    wf = Workflow("chain")
    wf.a = Add(x=1, y=2)
    wf.b = Mul(x=wf.a, y=10)
    server = CanvasServer(PyironFlow(wf_list=[wf], workflow_path=tmp_path))

    async def serve(scenario):
        sock, port = bind_unused_port()
        http = HTTPServer(server.app())
        http.add_socket(sock)
        browser = Browser(await _connect(port, f"http://localhost:{port}"))
        await browser.until(lambda state: "mydata" in state)
        try:
            await scenario(server.flow._active_widget, port, browser)
        finally:
            http.stop()

    return lambda scenario: asyncio.run(serve(scenario))


async def _connect(port, origin):
    return await websocket_connect(
        HTTPRequest(f"ws://localhost:{port}/ws", headers={"Origin": origin})
    )


def labels(state) -> list[str]:
    return [node["id"] for node in json.loads(state["mydata"])["nodes"]]


def test_the_browser_and_the_agent_edit_one_graph(canvas):
    async def scenario(tab, port, browser):
        assert labels(browser.state) == ["a", "b"]

        await mcp_bridge.call(
            port, "rename_node", {"old_label": "a", "new_label": "first"}
        )
        await browser.until(lambda state: "first" in labels(state))

        value = json.dumps({"label": "first", "handle": "x", "value": 5})
        await browser.command("change_node_value", value)
        # An answer to its own command reaches the browser that sent it.
        await browser.until(lambda state: "change_node_value" in state["log_data"])
        assert "x=5" in await mcp_bridge.call(port, "list_nodes", {})

    canvas(scenario)


def test_an_agents_edit_is_one_undo_step(canvas):
    async def scenario(tab, port, browser):
        await mcp_bridge.call(port, "delete_node", {"label": "b"})
        await browser.until(lambda state: labels(state) == ["a"])
        await browser.command("undo", "")
        await browser.until(lambda state: labels(state) == ["a", "b"])
        assert len(tab.graph.edges) == 1

    canvas(scenario)


@pytest.mark.parametrize(
    "tool, args", [("run_workflow", {}), ("run_node", {"label": "b"})]
)
def test_a_run_answers_with_its_outputs_or_its_failure(canvas, tool, args):
    async def scenario(tab, port, browser):
        answer = await mcp_bridge.call(port, tool, args)
        assert "=30" in answer
        await browser.until(
            lambda state: json.loads(state["node_status"]).get("b") == "Success"
        )

        tab.graph.change_node_input("b", "y", "not a number to add")
        tab.graph.change_node_input("a", "x", "text")
        answer = await mcp_bridge.call(port, tool, args)
        assert answer.startswith("Error") and "TypeError" in answer

    canvas(scenario)


def test_the_user_can_stop_the_agents_run(canvas):
    async def scenario(tab, port, browser):
        entered, release = threading.Event(), threading.Event()

        def wait(**_):
            entered.set()
            release.wait(20)
            return 3

        tab.graph.nodes["a"].func = wait
        run = asyncio.ensure_future(mcp_bridge.call(port, "run_workflow", {}))
        assert await asyncio.to_thread(entered.wait, 20)
        assert "a: " in await mcp_bridge.call(port, "list_nodes", {})  # not blocked
        assert "in progress" in await mcp_bridge.call(port, "run_workflow", {})
        await browser.command("stop", "")
        await browser.until(lambda s: json.loads(s["run_state"]).get("stopping"))
        release.set()
        assert "stopped" in await run

    canvas(scenario)


@pytest.mark.parametrize(
    "headers", [{"Origin": "https://example.org"}, {"Host": "example.org"}]
)
def test_other_web_pages_are_refused(canvas, headers):
    async def scenario(tab, port, browser):
        url = f"localhost:{port}"
        body = json.dumps({"name": "clear_workflow", "arguments": {}})
        requests = [
            HTTPRequest(f"http://{url}/", headers=headers),
            HTTPRequest(f"http://{url}/static/widget.css", headers=headers),
            HTTPRequest(
                f"http://{url}/call", headers=headers, method="POST", body=body
            ),
        ]
        for request in requests:
            with pytest.raises(HTTPClientError, match="403"):
                await AsyncHTTPClient().fetch(request)
        with pytest.raises(HTTPClientError, match="403"):
            await websocket_connect(HTTPRequest(f"ws://{url}/ws", headers=headers))
        assert len(tab.graph.nodes) == 2

    canvas(scenario)


def test_the_bridge_says_when_no_canvas_is_open():
    sock, port = bind_unused_port()
    sock.close()
    answer = asyncio.run(mcp_bridge.call(port, "list_nodes", {}))
    assert answer.startswith("Error: no canvas is open")


def test_the_documented_permissions_ask_before_every_destructive_tool():
    blocks = re.findall(r"```json\n(.*?)```", DOC.read_text(encoding="utf-8"), re.S)
    (rules,) = [b["permissions"] for b in map(json.loads, blocks) if "permissions" in b]
    names = {
        kind: {r.removeprefix("mcp__aiflow__") for r in rules[kind]} for kind in rules
    }
    assert names["allow"] | names["ask"] == {spec.name for spec in TOOL_SPECS}
    assert not names["allow"] & names["ask"]
    # validate_workflow can run the workflow it checks.
    assert names["ask"] == {s.name for s in TOOL_SPECS if s.destructive} | {
        "validate_workflow"
    }
