from __future__ import annotations

import base64
import json
from contextlib import asynccontextmanager

import pytest

from vision_client.image_session import ImageStore
from vision_client.ui import chat as chat_module
from vision_client.ui.state import session_state_factory


PNG_B64 = (
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNkYAAAAAYAAjCB0C8AAAAASUVORK5CYII="
)
PNG_BYTES = base64.b64decode(PNG_B64)


class _FakeAgent:
    def __init__(self, events):
        self._events = events

    async def astream(self, messages):
        for ev in self._events:
            yield ev


@pytest.fixture
def patch_runtime(monkeypatch):
    def _apply(events):
        @asynccontextmanager
        async def fake_connect(url):
            yield []

        def fake_wrap(tools, store):
            return tools

        def fake_build_agent(config, tools):
            return _FakeAgent(events)

        def fake_load_from_env():
            from vision_client.config import ClientConfig

            return ClientConfig(
                mcp_server_url="http://localhost:5005/mcp",
                provider_url="http://x/v1",
                api_key="sk-x",
                model="m",
                temperature=0.0,
            )

        monkeypatch.setattr(chat_module, "connect", fake_connect)
        monkeypatch.setattr(chat_module, "wrap_tools_with_session", fake_wrap)
        monkeypatch.setattr(chat_module, "build_agent", fake_build_agent)
        monkeypatch.setattr(chat_module, "load_from_env", fake_load_from_env)

    return _apply


async def test_streaming_tokens_accumulate(patch_runtime):
    events = [
        {"type": "token", "delta": "Hello"},
        {"type": "token", "delta": " world."},
        {"type": "model_done", "text": "Hello world.", "tool_calls": []},
    ]
    patch_runtime(events)

    state = session_state_factory()
    snapshots = []
    async for snap in chat_module.handle_message(
        {"text": "hi", "files": []}, [], state
    ):
        snapshots.append(snap)

    final_history = snapshots[-1][0]
    assert final_history[-1] == {"role": "assistant", "content": "Hello world."}
    assert any(m == {"role": "user", "content": "hi"} for m in final_history)


async def test_tool_call_renders_block_and_result_parser_output(patch_runtime):
    events = [
        {
            "type": "model_done",
            "text": "",
            "tool_calls": [{"name": "ocr_from_base64", "args": {"image_id": "abc"}, "id": "r1"}],
        },
        {
            "type": "tool_start",
            "name": "ocr_from_base64",
            "args": {"image_id": "abc"},
            "id": "r1",
        },
        {
            "type": "tool_end",
            "name": "ocr_from_base64",
            "args": {"image_id": "abc"},
            "id": "r1",
            "output": json.dumps({"success": True, "markdown": "# Invoice\n\nTotal: $42"}),
        },
    ]
    patch_runtime(events)

    state = session_state_factory()
    snapshots = []
    async for snap in chat_module.handle_message(
        {"text": "ocr it", "files": []}, [], state
    ):
        snapshots.append(snap)

    final_history = snapshots[-1][0]
    contents = [m["content"] for m in final_history if isinstance(m["content"], str)]
    assert any("ocr_from_base64" in c and "✅" in c for c in contents), final_history
    assert any("```markdown" in c and "Invoice" in c for c in contents), final_history


async def test_image_tool_inline_render(patch_runtime, tmp_path):
    img = tmp_path / "u.png"
    img.write_bytes(PNG_BYTES)

    state = session_state_factory()
    sid = state["store"].add(PNG_B64, mime="image/png")

    events = [
        {
            "type": "model_done",
            "text": "",
            "tool_calls": [{"name": "resize", "args": {"image_id": sid, "width": 50}, "id": "r1"}],
        },
        {
            "type": "tool_start",
            "name": "resize",
            "args": {"image_id": sid, "width": 50},
            "id": "r1",
        },
        {
            "type": "tool_end",
            "name": "resize",
            "args": {"image_id": sid, "width": 50},
            "id": "r1",
            "output": json.dumps(
                {"success": True, "image_id": sid, "width": 50, "height": 25, "format": "png"}
            ),
        },
    ]
    patch_runtime(events)

    snapshots = []
    async for snap in chat_module.handle_message(
        {"text": "resize", "files": []}, [], state
    ):
        snapshots.append(snap)

    final_history = snapshots[-1][0]
    img_msgs = [
        m for m in final_history
        if isinstance(m.get("content"), dict) and "path" in m["content"]
    ]
    assert img_msgs, f"no inline image rendered; history={final_history}"


async def test_uploaded_image_registers_in_store(patch_runtime, tmp_path):
    events = [
        {"type": "token", "delta": "ok"},
        {"type": "model_done", "text": "ok", "tool_calls": []},
    ]
    patch_runtime(events)

    img_path = tmp_path / "u.png"
    img_path.write_bytes(PNG_BYTES)

    state = session_state_factory()
    snapshots = []
    async for snap in chat_module.handle_message(
        {"text": "describe", "files": [str(img_path)]}, [], state
    ):
        snapshots.append(snap)

    store: ImageStore = state["store"]
    assert len(store) == 1


async def test_failed_tool_renders_error(patch_runtime):
    events = [
        {
            "type": "model_done",
            "text": "",
            "tool_calls": [{"name": "ocr_from_url", "args": {"url": "x"}, "id": "r1"}],
        },
        {
            "type": "tool_start",
            "name": "ocr_from_url",
            "args": {"url": "x"},
            "id": "r1",
        },
        {
            "type": "tool_end",
            "name": "ocr_from_url",
            "args": {"url": "x"},
            "id": "r1",
            "output": json.dumps(
                {"success": False, "error_code": "BAD_URL", "detail": "blocked"}
            ),
        },
    ]
    patch_runtime(events)

    state = session_state_factory()
    snapshots = []
    async for snap in chat_module.handle_message(
        {"text": "ocr a url", "files": []}, [], state
    ):
        snapshots.append(snap)

    final_history = snapshots[-1][0]
    contents = [m["content"] for m in final_history if isinstance(m["content"], str)]
    assert any("BAD_URL" in c and "⚠" in c for c in contents), final_history
