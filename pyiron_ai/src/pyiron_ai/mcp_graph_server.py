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
from typing import Any

from pyiron_ai.graph_tools import TOOL_SPECS
from pyiron_ai.tool_bridge import call_over_bridge


def build_server():
    """A low-level MCP ``Server`` with one tool per :data:`TOOL_SPECS` entry."""
    from mcp.server import Server
    from mcp.types import TextContent, Tool

    server = Server("aiflow")

    @server.list_tools()
    async def list_tools() -> list[Tool]:
        return [
            Tool(
                name=spec.name,
                description=spec.description,
                inputSchema=spec.parameters,
            )
            for spec in TOOL_SPECS
        ]

    @server.call_tool()
    async def call_tool(name: str, arguments: dict[str, Any] | None) -> list[TextContent]:
        # Blocking socket I/O on the event loop is fine here: this process
        # serves one agent, one call at a time, and a call that waits is a call
        # waiting for the user to approve it.
        result = call_over_bridge(name, arguments or {})
        return [TextContent(type="text", text=result)]

    return server


def main() -> int:
    try:
        from mcp.server.stdio import stdio_server
    except ImportError:
        print(
            "The `mcp` package is required to give Claude Code access to the "
            "canvas; install it with `mamba install mcp`.",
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
