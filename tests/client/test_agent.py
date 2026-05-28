from __future__ import annotations

import asyncio
import json
import os
from types import SimpleNamespace

import pytest
from langchain_core.tools import StructuredTool

from vision_client.agent import SingleShotAgent, build_agent
from vision_client.config import ClientConfig


def _echo_tool():
    return StructuredTool.from_function(
        func=lambda x: json.dumps({"success": True, "echo": x}),
        name="echo",
        description="echo a string",
        args_schema={
            "properties": {"x": {"type": "string", "title": "X"}},
            "required": ["x"],
            "type": "object",
            "title": "echoArguments",
        },
    )


class _FakeChunk:
    """Mimic AIMessageChunk: has .content, .tool_calls, supports +."""

    def __init__(self, text="", tool_calls=None):
        self.content = text
        self.tool_calls = list(tool_calls or [])

    def __add__(self, other):
        return _FakeChunk(
            text=(self.content or "") + (other.content or ""),
            tool_calls=self.tool_calls + other.tool_calls,
        )


def _chunk(text="", tool_calls=None):
    return _FakeChunk(text, tool_calls)


class _FakeStreamingLLM:
    def __init__(self, chunks, final_tool_calls=None):
        self._chunks = list(chunks)
        if final_tool_calls:
            self._chunks[-1].tool_calls = list(final_tool_calls)

    async def astream(self, messages):
        for c in self._chunks:
            yield c


def test_build_agent_returns_single_shot():
    cfg = ClientConfig(
        mcp_server_url="x",
        provider_url="http://localhost:9999/v1",
        api_key="sk-fake",
        model="fake-model",
        temperature=0.0,
    )
    agent = build_agent(cfg, [_echo_tool()])
    assert isinstance(agent, SingleShotAgent)


def test_single_shot_streams_tokens_then_done():
    chunks = [_chunk("Hel"), _chunk("lo"), _chunk(".")]
    llm = _FakeStreamingLLM(chunks)
    agent = SingleShotAgent(llm, [_echo_tool()])

    async def run():
        out = []
        async for ev in agent.astream([{"role": "user", "content": "hi"}]):
            out.append(ev)
        return out

    events = asyncio.run(run())
    deltas = [e["delta"] for e in events if e["type"] == "token"]
    assert "".join(deltas) == "Hello."
    done = [e for e in events if e["type"] == "model_done"]
    assert len(done) == 1
    assert done[0]["tool_calls"] == []


def test_single_shot_executes_tool_call_no_followup_llm():
    final_tcs = [{"name": "echo", "args": {"x": "hi"}, "id": "call_1"}]
    chunks = [_chunk(""), _chunk("")]
    llm = _FakeStreamingLLM(chunks, final_tool_calls=final_tcs)
    agent = SingleShotAgent(llm, [_echo_tool()])

    async def run():
        out = []
        async for ev in agent.astream([{"role": "user", "content": "echo hi"}]):
            out.append(ev)
        return out

    events = asyncio.run(run())
    types = [e["type"] for e in events]
    assert types == ["model_done", "tool_start", "tool_end"]
    assert events[1]["name"] == "echo"
    assert events[1]["args"] == {"x": "hi"}
    payload = json.loads(events[2]["output"])
    assert payload == {"success": True, "echo": "hi"}


def test_single_shot_unknown_tool_returns_error_payload():
    final_tcs = [{"name": "nope", "args": {}, "id": "call_x"}]
    chunks = [_chunk("")]
    llm = _FakeStreamingLLM(chunks, final_tool_calls=final_tcs)
    agent = SingleShotAgent(llm, [_echo_tool()])

    async def run():
        out = []
        async for ev in agent.astream([{"role": "user", "content": "x"}]):
            out.append(ev)
        return out

    events = asyncio.run(run())
    tool_end = [e for e in events if e["type"] == "tool_end"][0]
    payload = json.loads(tool_end["output"])
    assert payload["success"] is False
    assert payload["error_code"] == "UNKNOWN_TOOL"


def test_single_shot_tool_exception_becomes_error_payload():
    def _boom(x):
        raise RuntimeError("kaboom")

    bad_tool = StructuredTool.from_function(
        func=_boom,
        name="boom",
        description="raises",
        args_schema={
            "properties": {"x": {"type": "string", "title": "X"}},
            "required": ["x"],
            "type": "object",
            "title": "boomArguments",
        },
    )

    final_tcs = [{"name": "boom", "args": {"x": "y"}, "id": "call_b"}]
    chunks = [_chunk("")]
    llm = _FakeStreamingLLM(chunks, final_tool_calls=final_tcs)
    agent = SingleShotAgent(llm, [bad_tool])

    async def run():
        out = []
        async for ev in agent.astream([{"role": "user", "content": "x"}]):
            out.append(ev)
        return out

    events = asyncio.run(run())
    tool_end = [e for e in events if e["type"] == "tool_end"][0]
    payload = json.loads(tool_end["output"])
    assert payload["success"] is False
    assert payload["error_code"] == "TOOL_RAISED"
    assert "kaboom" in payload["detail"]


@pytest.mark.integration
def test_build_agent_live_llama_server():
    llama_url = os.environ.get("LLAMA_CPP_URL", "http://192.168.1.81:7000")
    model = os.environ.get("MODEL_NAME", "unsloth/Qwen3.5-9B-MTP-GGUF:Q8_0")
    cfg = ClientConfig(
        mcp_server_url="http://localhost:5005/mcp",
        provider_url=f"{llama_url}/v1",
        api_key="not-needed",
        model=model,
        temperature=0.0,
    )
    agent = build_agent(cfg, [_echo_tool()])

    async def run():
        events = []
        async for ev in agent.astream(
            [{"role": "user", "content": "Call echo with x='hi' then stop."}]
        ):
            events.append(ev["type"])
            if len(events) > 200:
                break
        return events

    events = asyncio.run(asyncio.wait_for(run(), timeout=120.0))
    assert "model_done" in events
