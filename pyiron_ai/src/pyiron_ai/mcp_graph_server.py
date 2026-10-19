"""MCP stdio server exposing the aiflow canvas to headless Claude Code.

Run as ``python -m pyiron_ai.mcp_graph_server``, which is what the
``--mcp-config`` file written by :mod:`pyiron_ai.tool_bridge` tells the agent to
do.  This process owns no graph: every tool call is forwarded over the bridge
socket to the ``GraphToolContext`` living in the Jupyter kernel, so the agent
and the user act on exactly the same objects, under the same confirmation rules.

The tool list is generated from :data:`pyiron_ai.graph_tools.TOOL_SPECS`, so the
Claude Code backend and the OpenAI backend cannot drift apart.
"""

from __future__ import annotations

import sys
from pyiron_ai.graph_tools import TOOL_SPECS
from pyiron_ai.tool_bridge import call_over_bridge


async def _list_tools(ctx, params):
    """``tools/list``: one MCP ``Tool`` per :data:`TOOL_SPECS` entry."""
    from mcp.types import ListToolsResult, Tool

    return ListToolsResult(
        tools=[
            Tool(
                name=spec.name,
                description=spec.description,
                input_schema=spec.parameters,
            )
            for spec in TOOL_SPECS
        ]
    )


async def _call_tool(ctx, params):
    """``tools/call``: forward the call to the kernel over the bridge."""
    from mcp.types import CallToolResult, TextContent

    # Blocking socket I/O on the event loop is fine here: this process
    # serves one agent, one call at a time, and a call that waits is a call
    # waiting for the user to approve it.
    result = call_over_bridge(params.name, params.arguments or {})
    return CallToolResult(content=[TextContent(type="text", text=result)])


def build_server():
    """A low-level MCP ``Server`` with one tool per :data:`TOOL_SPECS` entry."""
    from mcp.server import Server

    return Server("aiflow", on_list_tools=_list_tools, on_call_tool=_call_tool)


def main() -> int:
    try:
        from mcp.server.stdio import stdio_server
    except ImportError:
        print(
            "The `mcp` package is required to give Claude Code access to the "
            "canvas; install it with `pip install \"pyiron_ai[mcp]\"`.",
            file=sys.stderr,
        )
        return 1

    import anyio

    server = build_server()

    async def serve() -> None:
        async with stdio_server() as (read, write):
            await server.run(read, write, server.create_initialization_options())

    anyio.run(serve)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
