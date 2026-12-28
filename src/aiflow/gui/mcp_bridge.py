"""The canvas' graph tools for an MCP client: ``python -m aiflow.gui.mcp_bridge``.

A stdio MCP server that passes each call on to a running
:mod:`aiflow.gui.serve`.  It holds no graph and answers ``tools/list`` itself,
so an agent such as Claude Code can start it before the canvas is open.
"""

from __future__ import annotations

import argparse
import asyncio
import json

import mcp.types as types
from mcp.server.lowlevel import Server
from mcp.server.stdio import stdio_server
from tornado.httpclient import AsyncHTTPClient
from tornado.simple_httpclient import HTTPStreamClosedError

from aiflow.ai.graph_tools import READ_ONLY_TOOLS, TOOL_SPECS
from aiflow.gui.serve import DEFAULT_PORT

#: Seconds between progress messages: clients give up on a silent call (Claude
#: Code after 30 minutes), and a run may take hours.
PROGRESS_INTERVAL = 30

INSTRUCTIONS = """\
These tools act on the aiflow workflow open on the canvas in the user's browser.
The user sees every change at once and edits the same graph, so read it
(get_workflow_code, list_nodes) before changing it.  Prefer small edits (add_node,
add_edge, set_node_input) to replacing the graph with apply_workflow_code.  Search the
node library before writing a new node.  Each call is one undo step on the canvas.
"""


def tools() -> list[types.Tool]:
    return [
        types.Tool(
            name=spec.name,
            description=spec.description,
            input_schema=spec.parameters,
            annotations=types.ToolAnnotations(
                read_only_hint=spec.name in READ_ONLY_TOOLS,
                destructive_hint=spec.destructive,
            ),
        )
        for spec in TOOL_SPECS
    ]


async def call(port: int, name: str, arguments: dict) -> str:
    """The canvas' answer to one tool call, however long it takes."""
    try:
        response = await AsyncHTTPClient().fetch(
            f"http://localhost:{port}/call",
            method="POST",
            body=json.dumps({"name": name, "arguments": arguments}),
            request_timeout=0,
        )
    except ConnectionError:
        return (
            f"Error: no canvas is open on port {port}. Start the preview server "
            "that runs `python -m aiflow.gui.serve`, or ask the user to connect to "
            "the cluster (`python -m aiflow.gui.remote`), then try again."
        )
    except HTTPStreamClosedError:
        return (
            "Error: the connection to the canvas closed before it answered. The call "
            "may have taken effect, and a run it started may be going on: read the "
            "workflow (list_nodes) before you repeat it."
        )
    return json.loads(response.body)["text"]


def server(port: int) -> Server:
    async def list_tools(context, params) -> types.ListToolsResult:
        return types.ListToolsResult(tools=tools())

    async def call_tool(context, params) -> types.CallToolResult:
        answer = asyncio.ensure_future(call(port, params.name, params.arguments or {}))
        waited = 0
        while not (await asyncio.wait({answer}, timeout=PROGRESS_INTERVAL))[0]:
            waited += PROGRESS_INTERVAL
            await context.session.report_progress(waited, message=f"{waited} s")
        text = answer.result()
        return types.CallToolResult(
            content=[types.TextContent(type="text", text=text)],
            is_error=text.startswith("Error"),
        )

    return Server(
        "aiflow",
        instructions=INSTRUCTIONS,
        on_list_tools=list_tools,
        on_call_tool=call_tool,
    )


async def _serve(port: int) -> None:
    bridge = server(port)
    async with stdio_server() as (read, write):
        await bridge.run(read, write, bridge.create_initialization_options())


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="python -m aiflow.gui.mcp_bridge", description=__doc__.splitlines()[0]
    )
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    asyncio.run(_serve(parser.parse_args(argv).port))


if __name__ == "__main__":
    main()
