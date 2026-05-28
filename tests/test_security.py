import os
from vision_mcp.config import load_config
from vision_mcp.tools import ocr
from vision_mcp.tools import image_ops as ops

CFG = load_config()


def test_malformed_base64_rejected():
    res = ocr.ocr_from_base64("!!!!notbase64!!!!", cfg=CFG)
    assert res["success"] is False and res["error"]["code"] == "INVALID_BASE64"


def test_oversized_payload_rejected(tmp_path):
    big = load_config()
    object.__setattr__(big, "max_image_size_mb", 0.00001)
    import base64, cv2, numpy as np
    img = np.zeros((50, 50, 3), dtype=np.uint8)
    ok, buf = cv2.imencode(".png", img)
    b64 = base64.b64encode(buf.tobytes()).decode()
    res = ocr.ocr_from_base64(b64, cfg=big)
    assert res["success"] is False and res["error"]["code"] == "IMAGE_TOO_LARGE"


def test_ssrf_url_rejected():
    res = ocr.ocr_from_url("http://169.254.169.254/latest/meta-data", cfg=CFG)
    assert res["success"] is False and res["error"]["code"] == "SSRF_BLOCKED"


def test_unsupported_format_rejected(tmp_path):
    p = tmp_path / "x.gif"
    p.write_bytes(b"GIF89a")
    res = ops.grayscale_tool(image_path=str(p), cfg=CFG)
    assert res["success"] is False and res["error"]["code"] == "INVALID_IMAGE"
