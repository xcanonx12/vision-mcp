from types import SimpleNamespace

from vision_mcp import runtime


def test_resolve_transport_defaults_to_stdio(monkeypatch):
    monkeypatch.delenv("MCP_TRANSPORT", raising=False)
    assert runtime.resolve_transport() == "stdio"


def test_resolve_transport_http_alias(monkeypatch):
    monkeypatch.setenv("MCP_TRANSPORT", "http")
    assert runtime.resolve_transport() == "streamable-http"


def test_resolve_transport_passthrough(monkeypatch):
    monkeypatch.setenv("MCP_TRANSPORT", "streamable-http")
    assert runtime.resolve_transport() == "streamable-http"


def test_apply_bind_sets_host_and_port_from_env(monkeypatch):
    monkeypatch.setenv("MCP_HOST", "0.0.0.0")
    monkeypatch.setenv("MCP_PORT", "5005")
    settings = SimpleNamespace(host="127.0.0.1", port=8000)
    runtime.apply_bind(settings)
    assert settings.host == "0.0.0.0"
    assert settings.port == 5005


def test_apply_bind_defaults_when_env_absent(monkeypatch):
    monkeypatch.delenv("MCP_HOST", raising=False)
    monkeypatch.delenv("MCP_PORT", raising=False)
    settings = SimpleNamespace(host="127.0.0.1", port=8000)
    runtime.apply_bind(settings)
    assert settings.host == "0.0.0.0"
    assert settings.port == 5005


def test_main_http_applies_bind_and_runs(monkeypatch):
    from types import SimpleNamespace
    from vision_mcp import server

    calls = {}
    fake_settings = SimpleNamespace(host="127.0.0.1", port=8000)

    def fake_run(transport):
        calls["transport"] = transport
        calls["host"] = fake_settings.host
        calls["port"] = fake_settings.port

    monkeypatch.setattr(server, "mcp", SimpleNamespace(settings=fake_settings, run=fake_run))
    monkeypatch.setenv("MCP_TRANSPORT", "http")
    monkeypatch.setenv("MCP_HOST", "0.0.0.0")
    monkeypatch.setenv("MCP_PORT", "5005")

    server.main()

    assert calls == {"transport": "streamable-http", "host": "0.0.0.0", "port": 5005}


def test_main_stdio_skips_bind(monkeypatch):
    from types import SimpleNamespace
    from vision_mcp import server

    calls = {}
    monkeypatch.setattr(server, "mcp", SimpleNamespace(settings=SimpleNamespace(host="x", port=1), run=lambda transport: calls.setdefault("transport", transport)))
    monkeypatch.delenv("MCP_TRANSPORT", raising=False)

    server.main()

    assert calls["transport"] == "stdio"
