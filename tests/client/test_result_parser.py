from __future__ import annotations

import base64
import json
from pathlib import Path

from vision_client.image_session import ImageStore
from vision_client.result_parser import format_tool_result


PNG_B64 = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNkYAAAAAYAAjCB0C8AAAAASUVORK5CYII="


def test_ocr_result_wraps_markdown_in_fence():
    out = json.dumps({"success": True, "markdown": "# Invoice\n\nTotal: $42"})
    msgs = format_tool_result("ocr_from_base64", out, ImageStore())
    assert len(msgs) == 1
    assert msgs[0]["content"].startswith("```markdown\n")
    assert "Invoice" in msgs[0]["content"]
    assert msgs[0]["content"].rstrip().endswith("```")


def test_ocr_empty_markdown_falls_back():
    out = json.dumps({"success": True, "markdown": ""})
    msgs = format_tool_result("ocr_from_path", out, ImageStore())
    assert "empty" in msgs[0]["content"].lower()


def test_image_op_returns_caption_and_image_path():
    store = ImageStore()
    sid = store.add(PNG_B64, mime="image/png")
    out = json.dumps(
        {"success": True, "image_id": sid, "width": 100, "height": 50, "format": "png"}
    )
    msgs = format_tool_result("resize", out, store)
    assert len(msgs) == 2
    assert "Image" in msgs[0]["content"]
    assert "100x50" in msgs[0]["content"]
    img_msg = msgs[1]
    assert isinstance(img_msg["content"], dict)
    assert "path" in img_msg["content"]
    assert Path(img_msg["content"]["path"]).read_bytes() == base64.b64decode(PNG_B64)


def test_image_op_missing_sid_warns():
    out = json.dumps({"success": True, "width": 100})  # no image_id
    msgs = format_tool_result("grayscale", out, ImageStore())
    assert "no image_id" in msgs[0]["content"]


def test_image_op_expired_sid_warns():
    out = json.dumps({"success": True, "image_id": "nonexistent"})
    msgs = format_tool_result("convert_format", out, ImageStore())
    assert "not in store" in msgs[0]["content"]


def test_failed_tool_renders_error_block():
    out = json.dumps(
        {"success": False, "error_code": "OCR_FAILED", "detail": "model timeout"}
    )
    msgs = format_tool_result("ocr_from_url", out, ImageStore())
    assert "⚠" in msgs[0]["content"]
    assert "OCR_FAILED" in msgs[0]["content"]
    assert "model timeout" in msgs[0]["content"]


def test_health_summary():
    out = json.dumps(
        {"success": True, "model_loaded": True, "available_models": ["m1", "m2"]}
    )
    msgs = format_tool_result("health", out, ImageStore())
    assert "model_loaded=True" in msgs[0]["content"]
    assert "m1" in msgs[0]["content"]


def test_codec_encode_summary():
    out = json.dumps({"success": True, "image_base64": "AAAA", "mime": "image/png"})
    msgs = format_tool_result("encode_base64", out, ImageStore())
    assert "encode_base64" in msgs[0]["content"]
    assert "4 base64 chars" in msgs[0]["content"]
    assert "image/png" in msgs[0]["content"]


def test_codec_decode_summary():
    out = json.dumps({"success": True, "output_path": "/tmp/out.png"})
    msgs = format_tool_result("decode_base64", out, ImageStore())
    assert "/tmp/out.png" in msgs[0]["content"]


def test_generic_tool_renders_json():
    out = json.dumps({"success": True, "anything": [1, 2, 3]})
    msgs = format_tool_result("list_directory_images", out, ImageStore())
    assert "list_directory_images" in msgs[0]["content"]
    assert "[1, 2, 3]" in msgs[0]["content"] or "\"anything\"" in msgs[0]["content"]


def test_unparseable_output_renders_raw():
    msgs = format_tool_result("custom", "not-json", ImageStore())
    assert "raw result" in msgs[0]["content"]
    assert "not-json" in msgs[0]["content"]
