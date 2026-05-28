from __future__ import annotations

import os
from dataclasses import dataclass


@dataclass(frozen=True)
class ClientConfig:
    mcp_server_url: str
    provider_url: str
    api_key: str
    model: str
    temperature: float = 0.0


def load_from_env() -> ClientConfig:
    api_key = os.environ.get("AGENT_API_KEY", "").strip()
    if not api_key:
        raise ValueError("AGENT_API_KEY is required")

    temp_raw = os.environ.get("AGENT_TEMPERATURE", "").strip()
    temperature = float(temp_raw) if temp_raw else 0.0

    return ClientConfig(
        mcp_server_url=os.environ.get("MCP_SERVER_URL", "http://localhost:5005/mcp"),
        provider_url=os.environ.get("AGENT_PROVIDER_URL", "https://api.openai.com/v1"),
        api_key=api_key,
        model=os.environ.get("AGENT_MODEL", "gpt-4o-mini"),
        temperature=temperature,
    )
