from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from langchain_core.tools import BaseTool
from langchain_mcp_adapters.client import MultiServerMCPClient


@asynccontextmanager
async def connect(mcp_server_url: str) -> AsyncIterator[list[BaseTool]]:
    """Open an MCP streamable-http session and yield the loaded LangChain tools."""
    client = MultiServerMCPClient(
        {
            "vision": {
                "url": mcp_server_url,
                "transport": "streamable_http",
            }
        }
    )
    tools = await client.get_tools()
    try:
        yield tools
    finally:
        pass
