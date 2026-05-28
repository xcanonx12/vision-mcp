import base64
import pytest

from vision_mcp.config import load_config
from vision_mcp.tools import ocr

CFG = load_config()


def test_ocr_from_path_mocked(monkeypatch, sample_image_path):
    monkeypatch.setattr(ocr.inference, "run_ocr", lambda *a, **k: "```markdown\n# Hi\n```")
    res = ocr.ocr_from_path(sample_image_path, cfg=CFG)
    assert res["success"] is True
    assert res["markdown"] == "# Hi"


def test_ocr_from_path_missing(monkeypatch):
    res = ocr.ocr_from_path("/no/file.png", cfg=CFG)
    assert res["success"] is False
    assert res["error"]["code"] == "INVALID_IMAGE"


def test_ocr_from_base64_mocked(monkeypatch, sample_image_path):
    b64 = base64.b64encode(open(sample_image_path, "rb").read()).decode()
    monkeypatch.setattr(ocr.inference, "run_ocr", lambda *a, **k: "# Hi")
    res = ocr.ocr_from_base64(b64, cfg=CFG)
    assert res["success"] is True and res["markdown"] == "# Hi"


@pytest.mark.integration
def test_ocr_from_path_live(sample_image_path):
    res = ocr.ocr_from_path(sample_image_path, cfg=CFG)
    assert res["success"] is True
    assert isinstance(res["markdown"], str) and len(res["markdown"]) > 0
