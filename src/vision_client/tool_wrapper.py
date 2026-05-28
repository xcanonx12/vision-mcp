from __future__ import annotations

import copy
import json
from collections.abc import Sequence
from typing import Any

from langchain_core.tools import BaseTool, StructuredTool

from vision_client.image_session import ImageStore


WRAPPED_INPUT_TOOLS: frozenset[str] = frozenset(
    {"resize", "grayscale", "convert_format", "ocr_from_base64"}
)
RETURNS_IMAGE_TOOLS: frozenset[str] = frozenset(
    {"resize", "grayscale", "convert_format"}
)


def _rewrite_schema(schema: dict[str, Any]) -> dict[str, Any]:
    new_schema = copy.deepcopy(schema)
    props = new_schema.get("properties", {})
    if "image_base64" in props:
        props["image_id"] = {
            "type": "string",
            "title": "Image Id",
            "description": "Session image id from a prior upload or tool result.",
        }
        del props["image_base64"]
    required = new_schema.get("required")
    if isinstance(required, list) and "image_base64" in required:
        required = [r for r in required if r != "image_base64"]
        required.append("image_id")
        new_schema["required"] = required
    return new_schema


def _maybe_register_returned_image(result: Any, store: ImageStore) -> Any:
    if isinstance(result, str):
        try:
            parsed = json.loads(result)
        except (ValueError, TypeError):
            return result
        rewritten = _rewrite_payload(parsed, store)
        return json.dumps(rewritten)
    if isinstance(result, dict):
        return _rewrite_payload(result, store)
    return result


def _rewrite_payload(payload: dict[str, Any], store: ImageStore) -> dict[str, Any]:
    if not isinstance(payload, dict):
        return payload
    if "image_base64" in payload and isinstance(payload["image_base64"], str):
        mime = payload.get("mime") or payload.get("format")
        if isinstance(mime, str) and "/" not in mime:
            mime = f"image/{mime.lower()}"
        sid = store.add(payload["image_base64"], mime=mime or "image/png")
        new_payload = {k: v for k, v in payload.items() if k != "image_base64"}
        new_payload["image_id"] = sid
        return new_payload
    return payload


def _wrap_tool(tool: BaseTool, store: ImageStore) -> BaseTool:
    needs_input_rewrite = tool.name in WRAPPED_INPUT_TOOLS
    needs_output_rewrite = tool.name in RETURNS_IMAGE_TOOLS

    if not (needs_input_rewrite or needs_output_rewrite):
        return tool

    original_schema = tool.args_schema if isinstance(tool.args_schema, dict) else None
    new_schema = (
        _rewrite_schema(original_schema)
        if (needs_input_rewrite and original_schema is not None)
        else original_schema
    )

    async def _arun(**kwargs: Any) -> Any:
        if needs_input_rewrite and "image_id" in kwargs:
            sid = kwargs.pop("image_id")
            kwargs["image_base64"] = store.get(sid).image_base64
        result = await tool.ainvoke(kwargs)
        if needs_output_rewrite:
            result = _maybe_register_returned_image(result, store)
        return result

    def _run(**kwargs: Any) -> Any:
        if needs_input_rewrite and "image_id" in kwargs:
            sid = kwargs.pop("image_id")
            kwargs["image_base64"] = store.get(sid).image_base64
        result = tool.invoke(kwargs)
        if needs_output_rewrite:
            result = _maybe_register_returned_image(result, store)
        return result

    return StructuredTool.from_function(
        func=_run,
        coroutine=_arun,
        name=tool.name,
        description=tool.description,
        args_schema=new_schema,
    )


def wrap_tools_with_session(
    tools: Sequence[BaseTool], store: ImageStore
) -> list[BaseTool]:
    return [_wrap_tool(t, store) for t in tools]
