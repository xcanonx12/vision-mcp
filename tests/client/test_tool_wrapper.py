from __future__ import annotations

import json

import pytest
from langchain_core.tools import StructuredTool

from vision_client.image_session import ImageStore
from vision_client.tool_wrapper import wrap_tools_with_session


B64_IN = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNkYAAAAAYAAjCB0C8AAAAASUVORK5CYII="
B64_OUT = "AAAAAAAAAAAAAAAAAAAAAA=="


def _ocr_tool():
    schema = {
        "properties": {
            "image_base64": {"type": "string", "title": "Image Base64"},
            "max_tokens": {
                "anyOf": [{"type": "integer"}, {"type": "null"}],
                "default": None,
                "title": "Max Tokens",
            },
        },
        "required": ["image_base64"],
        "title": "ocr_from_base64Arguments",
        "type": "object",
    }

    def _run(image_base64: str, max_tokens=None):
        return json.dumps({"success": True, "markdown": f"OCR(len={len(image_base64)})"})

    return StructuredTool.from_function(
        func=_run, name="ocr_from_base64", description="ocr", args_schema=schema
    )


def _resize_tool():
    schema = {
        "properties": {
            "image_base64": {
                "anyOf": [{"type": "string"}, {"type": "null"}],
                "default": None,
                "title": "Image Base64",
            },
            "width": {
                "anyOf": [{"type": "integer"}, {"type": "null"}],
                "default": None,
                "title": "Width",
            },
        },
        "title": "resizeArguments",
        "type": "object",
    }

    def _run(image_base64=None, width=None):
        return json.dumps({"success": True, "image_base64": B64_OUT, "format": "png"})

    return StructuredTool.from_function(
        func=_run, name="resize", description="resize", args_schema=schema
    )


def _health_tool():
    def _run():
        return json.dumps({"success": True})

    return StructuredTool.from_function(
        func=_run,
        name="health",
        description="health",
        args_schema={"properties": {}, "type": "object", "title": "healthArguments"},
    )


def test_unwrapped_tool_passes_through():
    store = ImageStore()
    health = _health_tool()
    out = wrap_tools_with_session([health], store)
    assert out[0] is health


def test_wrapped_input_schema_swaps_image_base64_for_image_id():
    store = ImageStore()
    ocr = _ocr_tool()
    wrapped = wrap_tools_with_session([ocr], store)[0]

    props = wrapped.args_schema["properties"]
    assert "image_id" in props
    assert "image_base64" not in props
    assert "image_id" in wrapped.args_schema["required"]
    assert "image_base64" not in wrapped.args_schema["required"]


def test_wrapped_input_resolves_image_id_at_call_time():
    store = ImageStore()
    sid = store.add(B64_IN, mime="image/png")
    ocr = _ocr_tool()
    wrapped = wrap_tools_with_session([ocr], store)[0]

    result = wrapped.invoke({"image_id": sid})
    payload = json.loads(result)
    assert payload["success"] is True
    assert f"len={len(B64_IN)}" in payload["markdown"]


def test_wrapped_input_missing_image_id_raises():
    store = ImageStore()
    ocr = _ocr_tool()
    wrapped = wrap_tools_with_session([ocr], store)[0]

    with pytest.raises(KeyError):
        wrapped.invoke({"image_id": "nope"})


def test_returned_image_registers_and_rewrites_payload():
    store = ImageStore()
    sid_in = store.add(B64_IN)
    resize = _resize_tool()
    wrapped = wrap_tools_with_session([resize], store)[0]

    result = wrapped.invoke({"image_id": sid_in, "width": 100})
    payload = json.loads(result)
    assert "image_base64" not in payload
    assert "image_id" in payload
    new_sid = payload["image_id"]
    assert new_sid != sid_in
    assert store.get(new_sid).image_base64 == B64_OUT
