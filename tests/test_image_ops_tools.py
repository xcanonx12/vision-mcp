import base64
import cv2
import numpy as np

from vision_mcp.tools import image_ops as ops
from vision_mcp.tools.list_images import list_images


def test_grayscale_tool_path(sample_image_path):
    res = ops.grayscale_tool(image_path=sample_image_path)
    assert res["success"] is True
    raw = base64.b64decode(res["image_base64"])
    dec = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_UNCHANGED)
    assert dec.ndim == 2  # grayscale


def test_resize_tool_max_dim(sample_image_path):
    res = ops.resize_tool(image_path=sample_image_path, max_dimension=20)
    assert res["success"] is True
    assert max(res["width"], res["height"]) == 20


def test_convert_format_tool(sample_image_path):
    res = ops.convert_format_tool(image_path=sample_image_path, target_format="jpeg")
    assert res["success"] is True and res["format"] == "jpeg"


def test_encode_decode_roundtrip(sample_image_path, tmp_path):
    enc = ops.encode_base64_tool(image_path=sample_image_path)
    assert enc["success"] is True
    out = tmp_path / "out.png"
    dec = ops.decode_base64_tool(image_base64=enc["image_base64"], output_path=str(out))
    assert dec["success"] is True and out.exists()


def test_missing_input_errors():
    res = ops.grayscale_tool()
    assert res["success"] is False and res["error"]["code"] == "INVALID_IMAGE"


def test_decode_to_bad_path_returns_error(sample_image_path):
    enc = ops.encode_base64_tool(image_path=sample_image_path)
    res = ops.decode_base64_tool(image_base64=enc["image_base64"],
                                 output_path="/no/such/dir/out.png")
    assert res["success"] is False and res["error"]["code"] == "INVALID_IMAGE"


def test_list_images(tmp_path, sample_image_path):
    res = list_images(directory=str(tmp_path))
    assert res["success"] is True
    assert any(p.endswith("sample.png") for p in res["images"])


def test_grayscale_tool_internal_error_returns_contract(monkeypatch, sample_image_path):
    import vision_mcp.tools.image_ops as m
    monkeypatch.setattr(m.encoding, "encode_image_base64",
                        lambda *a, **k: (_ for _ in ()).throw(RuntimeError("boom")))
    res = m.grayscale_tool(image_path=sample_image_path)
    assert res["success"] is False and res["error"]["code"] == "INVALID_IMAGE"


def test_list_images_oserror_returns_contract(monkeypatch, tmp_path):
    from vision_mcp.tools.list_images import list_images
    import vision_mcp.tools.list_images as lm
    def boom(*a, **k):
        raise PermissionError("denied")
    monkeypatch.setattr(lm.os, "listdir", boom)
    res = list_images(directory=str(tmp_path))
    assert res["success"] is False and res["error"]["code"] == "INVALID_IMAGE"
