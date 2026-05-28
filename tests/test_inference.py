import pytest

from vision_mcp.config import load_config
from vision_mcp.core import inference as inf
from vision_mcp.errors import VisionError, ErrorCode

CFG = load_config()


class _FakeMsg:
    content = "# Hello\nworld"


class _FakeChoice:
    message = _FakeMsg()


class _FakeResp:
    choices = [_FakeChoice()]
    usage = type("U", (), {"prompt_tokens": 10, "completion_tokens": 5})()


def test_run_ocr_parses_content(monkeypatch):
    def fake_create(**kwargs):
        content = kwargs["messages"][-1]["content"]
        assert any(p["type"] == "image_url" for p in content)
        assert kwargs["temperature"] == 0.0
        return _FakeResp()

    client = type("C", (), {})()
    client.chat = type("Chat", (), {})()
    client.chat.completions = type("CC", (), {"create": staticmethod(fake_create)})()
    monkeypatch.setattr(inf, "create_openai_client", lambda cfg: client)

    text = inf.run_ocr("BASE64DATA", CFG)
    assert text == "# Hello\nworld"


def test_run_ocr_wraps_errors(monkeypatch):
    def boom(cfg):
        c = type("C", (), {})()
        c.chat = type("Chat", (), {})()
        def create(**k):
            raise RuntimeError("connection error")
        c.chat.completions = type("CC", (), {"create": staticmethod(create)})()
        return c
    monkeypatch.setattr(inf, "create_openai_client", boom)
    with pytest.raises(VisionError) as e:
        inf.run_ocr("X", CFG)
    assert e.value.code in (ErrorCode.OCR_FAILED, ErrorCode.MODEL_UNAVAILABLE, ErrorCode.TIMEOUT)


@pytest.mark.integration
def test_run_ocr_live(sample_image_path):
    import base64
    b64 = base64.b64encode(open(sample_image_path, "rb").read()).decode()
    text = inf.run_ocr(b64, CFG, image_format="png")
    assert isinstance(text, str) and len(text) > 0
