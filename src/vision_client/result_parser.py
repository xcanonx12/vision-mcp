from __future__ import annotations

import base64
import json
import tempfile
from typing import Any

from vision_client.image_session import ImageStore


_EXT_FOR_MIME = {
    "image/png": ".png",
    "image/jpeg": ".jpg",
    "image/jpg": ".jpg",
    "image/webp": ".webp",
    "image/bmp": ".bmp",
    "image/tiff": ".tiff",
}


def image_id_to_temp_path(sid: str, store: ImageStore) -> str:
    item = store.get(sid)
    ext = _EXT_FOR_MIME.get((item.mime or "").lower(), ".png")
    raw = base64.b64decode(item.image_base64)
    f = tempfile.NamedTemporaryFile(prefix="vision_mcp_", suffix=ext, delete=False)
    try:
        f.write(raw)
    finally:
        f.close()
    return f.name


OCR_TOOLS = frozenset({"ocr_from_path", "ocr_from_base64", "ocr_from_url"})
IMAGE_TOOLS = frozenset({"resize", "grayscale", "convert_format"})
CODEC_TOOLS = frozenset({"encode_base64", "decode_base64"})


def _parse_payload(output: Any) -> dict[str, Any] | None:
    if isinstance(output, dict):
        return output
    if isinstance(output, str):
        try:
            data = json.loads(output)
        except (ValueError, TypeError):
            return None
        return data if isinstance(data, dict) else None
    return None


def _error_block(tool_name: str, payload: dict[str, Any]) -> list[dict[str, Any]]:
    code = payload.get("error_code") or payload.get("error") or "ERROR"
    detail = payload.get("detail") or payload.get("message") or "(no detail)"
    return [
        {
            "role": "assistant",
            "content": f"⚠ **{tool_name}** failed — `{code}`: {detail}",
        }
    ]


def _ocr_block(payload: dict[str, Any]) -> list[dict[str, Any]]:
    markdown = payload.get("markdown") or payload.get("text") or ""
    if not markdown:
        return [{"role": "assistant", "content": "(empty OCR result)"}]
    fenced = f"```markdown\n{markdown}\n```"
    return [{"role": "assistant", "content": fenced}]


def _image_block(payload: dict[str, Any], store: ImageStore) -> list[dict[str, Any]]:
    sid = payload.get("image_id")
    if not isinstance(sid, str):
        return [
            {
                "role": "assistant",
                "content": (
                    "(image tool returned no image_id — payload: "
                    f"`{json.dumps(payload)[:300]}`)"
                ),
            }
        ]
    try:
        path = image_id_to_temp_path(sid, store)
    except KeyError:
        return [
            {
                "role": "assistant",
                "content": f"⚠ image_id `{sid}` not in store (expired or invalid).",
            }
        ]
    width = payload.get("width")
    height = payload.get("height")
    fmt = payload.get("format")
    caption_parts = [p for p in (fmt, f"{width}x{height}" if width and height else None) if p]
    caption = " · ".join(caption_parts) if caption_parts else "result"
    return [
        {"role": "assistant", "content": f"**Image** ({caption}):"},
        {"role": "assistant", "content": {"path": path}},
    ]


def _codec_block(tool_name: str, payload: dict[str, Any]) -> list[dict[str, Any]]:
    if tool_name == "encode_base64":
        b64 = payload.get("image_base64") or ""
        return [
            {
                "role": "assistant",
                "content": (
                    f"**{tool_name}** ok — {len(b64)} base64 chars "
                    f"(mime={payload.get('mime', '?')})"
                ),
            }
        ]
    return [
        {
            "role": "assistant",
            "content": f"**{tool_name}** ok — wrote `{payload.get('output_path', '?')}`",
        }
    ]


def _health_block(payload: dict[str, Any]) -> list[dict[str, Any]]:
    loaded = payload.get("model_loaded", "?")
    models = payload.get("available_models") or []
    models_line = ", ".join(models) if isinstance(models, list) else str(models)
    return [
        {
            "role": "assistant",
            "content": f"**health** — model_loaded={loaded}, models=[{models_line}]",
        }
    ]


def _generic_block(tool_name: str, payload: dict[str, Any]) -> list[dict[str, Any]]:
    body = json.dumps(payload, indent=2, default=str)
    return [
        {
            "role": "assistant",
            "content": f"**{tool_name}** result:\n```json\n{body[:4000]}\n```",
        }
    ]


def format_tool_result(
    tool_name: str, output: Any, store: ImageStore
) -> list[dict[str, Any]]:
    """Translate an MCP tool output into chat messages."""
    payload = _parse_payload(output)
    if payload is None:
        return [
            {
                "role": "assistant",
                "content": f"**{tool_name}** raw result:\n```\n{str(output)[:4000]}\n```",
            }
        ]
    if payload.get("success") is False:
        return _error_block(tool_name, payload)

    if tool_name in OCR_TOOLS:
        return _ocr_block(payload)
    if tool_name in IMAGE_TOOLS:
        return _image_block(payload, store)
    if tool_name in CODEC_TOOLS:
        return _codec_block(tool_name, payload)
    if tool_name == "health":
        return _health_block(payload)
    return _generic_block(tool_name, payload)
