from __future__ import annotations

import os

DEFAULT_HOST = "0.0.0.0"
DEFAULT_PORT = 5005


def resolve_transport() -> str:
    """Return the FastMCP transport name from MCP_TRANSPORT (default stdio).

    Accepts the friendly alias "http" for "streamable-http".
    """
    transport = os.environ.get("MCP_TRANSPORT", "stdio")
    if transport == "http":
        return "streamable-http"
    return transport


def apply_bind(settings) -> None:
    """Apply MCP_HOST/MCP_PORT onto a FastMCP settings object.

    Defaults to 0.0.0.0:5005 so the server is reachable inside a container.
    """
    settings.host = os.environ.get("MCP_HOST", DEFAULT_HOST)
    settings.port = int(os.environ.get("MCP_PORT", str(DEFAULT_PORT)))
