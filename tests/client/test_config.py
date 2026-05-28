from __future__ import annotations

import pytest

from vision_client.config import ClientConfig, load_from_env


def _set_env(monkeypatch, **kw):
    defaults = {
        "MCP_SERVER_URL": "http://localhost:5005/mcp",
        "AGENT_PROVIDER_URL": "https://api.openai.com/v1",
        "AGENT_API_KEY": "sk-test",
        "AGENT_MODEL": "gpt-4o-mini",
        "AGENT_TEMPERATURE": "0",
    }
    defaults.update(kw)
    for k, v in defaults.items():
        if v is None:
            monkeypatch.delenv(k, raising=False)
        else:
            monkeypatch.setenv(k, v)


def test_load_from_env_all_set(monkeypatch):
    _set_env(monkeypatch)
    cfg = load_from_env()
    assert cfg.mcp_server_url == "http://localhost:5005/mcp"
    assert cfg.provider_url == "https://api.openai.com/v1"
    assert cfg.api_key == "sk-test"
    assert cfg.model == "gpt-4o-mini"
    assert cfg.temperature == 0.0


def test_load_from_env_missing_api_key_raises(monkeypatch):
    _set_env(monkeypatch, AGENT_API_KEY=None)
    with pytest.raises(ValueError, match="AGENT_API_KEY"):
        load_from_env()


def test_load_from_env_default_temperature(monkeypatch):
    _set_env(monkeypatch, AGENT_TEMPERATURE=None)
    cfg = load_from_env()
    assert cfg.temperature == 0.0


def test_client_config_is_frozen():
    cfg = ClientConfig(
        mcp_server_url="x",
        provider_url="y",
        api_key="k",
        model="m",
    )
    with pytest.raises((AttributeError, TypeError)):
        cfg.api_key = "leak"  # type: ignore[misc]


def test_load_from_env_custom_temperature(monkeypatch):
    _set_env(monkeypatch, AGENT_TEMPERATURE="0.7")
    cfg = load_from_env()
    assert cfg.temperature == 0.7
