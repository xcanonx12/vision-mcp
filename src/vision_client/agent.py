from __future__ import annotations

import json
from collections.abc import AsyncIterator, Sequence
from typing import Any

from langchain_core.messages import AIMessage, AIMessageChunk
from langchain_core.tools import BaseTool
from langchain_openai import ChatOpenAI

from vision_client.config import ClientConfig
from vision_client.prompt import SYSTEM_PROMPT


class SingleShotAgent:
    """Tool-routing agent with no follow-up LLM call.

    Flow:
      1. Stream the LLM's response. Tokens are surfaced as 'token' events so
         the chat UI can render them live.
      2. When streaming ends, inspect the final AIMessage for tool_calls.
      3. For each tool call, dispatch to the corresponding wrapped MCP tool
         and emit 'tool_start' / 'tool_end' events with the result payload.
      4. STOP. The LLM is never asked to narrate the tool output — that
         responsibility moves to vision_client.result_parser, which renders
         the raw payload deterministically and avoids the ReAct hang we
         observed with small local models (looping on follow-up).
    """

    def __init__(self, llm_with_tools: Any, tools: Sequence[BaseTool]) -> None:
        self._llm = llm_with_tools
        self._tool_lookup: dict[str, BaseTool] = {t.name: t for t in tools}

    async def astream(
        self, messages: list[dict[str, Any]]
    ) -> AsyncIterator[dict[str, Any]]:
        full: AIMessageChunk | AIMessage | None = None

        async for chunk in self._llm.astream(messages):
            if full is None:
                full = chunk
            else:
                full = full + chunk

            text = chunk.content if hasattr(chunk, "content") else ""
            if isinstance(text, list):
                text = "".join(
                    part.get("text", "")
                    for part in text
                    if isinstance(part, dict) and part.get("type") == "text"
                )
            if isinstance(text, str) and text:
                yield {"type": "token", "delta": text}

        if full is None:
            yield {"type": "model_done", "text": "", "tool_calls": []}
            return

        tool_calls = list(getattr(full, "tool_calls", []) or [])
        yield {
            "type": "model_done",
            "text": getattr(full, "content", "") if not tool_calls else "",
            "tool_calls": tool_calls,
        }

        for tc in tool_calls:
            name = tc.get("name", "")
            args = tc.get("args", {}) or {}
            tc_id = tc.get("id", name)

            yield {
                "type": "tool_start",
                "name": name,
                "args": args,
                "id": tc_id,
            }

            tool = self._tool_lookup.get(name)
            if tool is None:
                err = json.dumps(
                    {
                        "success": False,
                        "error_code": "UNKNOWN_TOOL",
                        "detail": f"agent requested unknown tool: {name}",
                    }
                )
                yield {
                    "type": "tool_end",
                    "name": name,
                    "args": args,
                    "id": tc_id,
                    "output": err,
                }
                continue

            try:
                result = await tool.ainvoke(args)
            except Exception as e:  # noqa: BLE001
                result = json.dumps(
                    {
                        "success": False,
                        "error_code": "TOOL_RAISED",
                        "detail": f"{type(e).__name__}: {e}",
                    }
                )

            yield {
                "type": "tool_end",
                "name": name,
                "args": args,
                "id": tc_id,
                "output": result,
            }


def build_agent(config: ClientConfig, tools: Sequence[BaseTool]) -> SingleShotAgent:
    llm = ChatOpenAI(
        base_url=config.provider_url,
        api_key=config.api_key,
        model=config.model,
        temperature=config.temperature,
    )
    llm_with_tools = llm.bind_tools(list(tools))
    return SingleShotAgent(llm_with_tools, tools)


__all__ = ["SingleShotAgent", "build_agent", "SYSTEM_PROMPT"]
