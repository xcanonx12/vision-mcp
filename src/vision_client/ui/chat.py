from __future__ import annotations

import base64
import mimetypes
from pathlib import Path
from typing import Any

from vision_client.agent import build_agent
from vision_client.config import ClientConfig, load_from_env
from vision_client.image_session import ImageStore
from vision_client.mcp_client import connect
from vision_client.prompt import SYSTEM_PROMPT
from vision_client.result_parser import format_tool_result
from vision_client.tool_wrapper import wrap_tools_with_session
from vision_client.ui.rendering import format_tool_end, format_tool_start


def _resolve_config(overrides: dict[str, Any]) -> ClientConfig:
    base = load_from_env()
    if not overrides:
        return base
    return ClientConfig(
        mcp_server_url=overrides.get("mcp_server_url", base.mcp_server_url),
        provider_url=overrides.get("provider_url", base.provider_url),
        api_key=overrides.get("api_key", base.api_key),
        model=overrides.get("model", base.model),
        temperature=float(overrides.get("temperature", base.temperature)),
    )


def _ingest_uploaded_image(file_path: str, store: ImageStore) -> tuple[str, str]:
    path = Path(file_path)
    mime, _ = mimetypes.guess_type(path.name)
    if not mime or not mime.startswith("image/"):
        mime = "image/png"
    b64 = base64.b64encode(path.read_bytes()).decode("ascii")
    sid = store.add(b64, mime=mime)
    return sid, mime


async def handle_message(
    user_input: dict[str, Any],
    history: list[dict[str, Any]],
    state: dict[str, Any],
):
    """Async generator producing (history, clear_input, state) snapshots."""
    history = list(history)
    text = (user_input or {}).get("text") or ""
    files = (user_input or {}).get("files") or []
    store: ImageStore = state["store"]

    bound_id: str | None = None
    if files:
        bound_id, _ = _ingest_uploaded_image(files[0], store)
        history.append({"role": "user", "content": {"path": files[0]}})

    if text:
        history.append({"role": "user", "content": text})

    user_text = text
    if bound_id:
        suffix = (
            f"[An image was uploaded. Use image_id={bound_id} when "
            f"calling tools that accept image_id.]"
        )
        user_text = f"{text}\n\n{suffix}" if text else suffix

    history.append({"role": "assistant", "content": ""})
    yield history, None, state

    try:
        config = _resolve_config(state.get("config_overrides") or {})
    except ValueError as e:
        history[-1] = {"role": "assistant", "content": f"⚠ Config error: {e}"}
        yield history, None, state
        return

    try:
        async with connect(config.mcp_server_url) as raw_tools:
            tools = wrap_tools_with_session(raw_tools, store)
            agent = build_agent(config, tools)

            messages = [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_text},
            ]
            assistant_text = ""
            tool_block_idx: dict[str, int] = {}

            async for ev in agent.astream(messages):
                ev_type = ev.get("type")

                if ev_type == "token":
                    delta = ev.get("delta", "")
                    if delta:
                        assistant_text += delta
                        history[-1] = {"role": "assistant", "content": assistant_text}
                        yield history, None, state

                elif ev_type == "model_done":
                    has_tools = bool(ev.get("tool_calls"))
                    if has_tools and not assistant_text:
                        # Clear the empty placeholder; tool blocks will follow.
                        history.pop()
                        history.append({"role": "assistant", "content": ""})
                    elif not has_tools and not assistant_text:
                        final = ev.get("text") or ""
                        if isinstance(final, str) and final:
                            history[-1] = {
                                "role": "assistant",
                                "content": final,
                            }
                            yield history, None, state

                elif ev_type == "tool_start":
                    name = ev.get("name", "tool")
                    args = ev.get("args", {})
                    block = format_tool_start(name, args)
                    history.insert(-1, {"role": "assistant", "content": block})
                    tool_block_idx[ev.get("id", name)] = len(history) - 2
                    yield history, None, state

                elif ev_type == "tool_end":
                    name = ev.get("name", "tool")
                    args = ev.get("args", {})
                    out = ev.get("output", "")
                    block = format_tool_end(name, args, out)
                    idx = tool_block_idx.get(ev.get("id", name))
                    if idx is not None and 0 <= idx < len(history) - 1:
                        history[idx] = {"role": "assistant", "content": block}
                    else:
                        history.insert(-1, {"role": "assistant", "content": block})

                    for msg in format_tool_result(name, out, store):
                        history.insert(-1, msg)
                    yield history, None, state

            if (
                not assistant_text
                and history
                and history[-1].get("content") in ("", None)
            ):
                history[-1] = {
                    "role": "assistant",
                    "content": "(done)",
                }
                yield history, None, state

    except Exception as e:  # noqa: BLE001
        history[-1] = {
            "role": "assistant",
            "content": f"⚠ Agent error: {type(e).__name__}: {e}",
        }
        yield history, None, state
