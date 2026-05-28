from __future__ import annotations

import json
from typing import Any

from vision_client.result_parser import image_id_to_temp_path as _image_id_to_temp_path

__all__ = [
    "format_tool_start",
    "format_tool_end",
    "image_id_to_temp_path",
    "extract_image_id_from_output",
]


def format_tool_start(tool_name: str, tool_input: dict[str, Any]) -> str:
    try:
        args_json = json.dumps(tool_input, indent=2, default=str)
    except (TypeError, ValueError):
        args_json = str(tool_input)
    return (
        f"<details><summary>🔧 <code>{tool_name}</code> running…</summary>\n\n"
        f"```json\n{args_json}\n```\n\n"
        f"</details>"
    )


def format_tool_end(
    tool_name: str, tool_input: dict[str, Any], tool_output: Any
) -> str:
    try:
        args_json = json.dumps(tool_input, indent=2, default=str)
    except (TypeError, ValueError):
        args_json = str(tool_input)

    out_str = tool_output if isinstance(tool_output, str) else str(tool_output)
    try:
        parsed = json.loads(out_str)
        out_rendered = json.dumps(parsed, indent=2, default=str)
    except (ValueError, TypeError):
        out_rendered = out_str

    return (
        f"<details><summary>✅ <code>{tool_name}</code></summary>\n\n"
        f"**args**\n```json\n{args_json}\n```\n\n"
        f"**result**\n```json\n{out_rendered[:4000]}\n```\n\n"
        f"</details>"
    )


image_id_to_temp_path = _image_id_to_temp_path


def extract_image_id_from_output(tool_output: Any) -> str | None:
    """Return image_id if the tool output payload contains one, else None."""
    if isinstance(tool_output, dict):
        sid = tool_output.get("image_id")
        return sid if isinstance(sid, str) else None
    if isinstance(tool_output, str):
        try:
            parsed = json.loads(tool_output)
        except (ValueError, TypeError):
            return None
        if isinstance(parsed, dict):
            sid = parsed.get("image_id")
            return sid if isinstance(sid, str) else None
    return None
