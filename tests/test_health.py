import pytest
from vision_mcp.tools.health import health_check


def test_health_unavailable(monkeypatch, cfg):
    def boom(*a, **k):
        raise RuntimeError("conn refused")
    import vision_mcp.tools.health as h
    monkeypatch.setattr(h.httpx, "get", boom)
    res = health_check(cfg)
    assert res["success"] is False
    assert res["error"]["code"] == "MODEL_UNAVAILABLE"


@pytest.mark.integration
def test_health_live(cfg):
    res = health_check(cfg)
    assert res["success"] is True
    assert res["model"] == cfg.model_name
    assert res["status"] == "ok"
