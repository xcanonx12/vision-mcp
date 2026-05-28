from __future__ import annotations


KNOWN_NON_TOOL_MODELS: tuple[str, ...] = (
    "llava",
    "bakllava",
    "moondream",
    "minicpm-v",
    "qwen2-vl",
    "qwen-vl-chat",
    "internvl",
    "cogvlm",
    "deepseek-vl",
)

WARNING_BANNER = (
    "⚠ Ensure the selected model supports OpenAI-style tool calling. "
    "Vision-only chat models (LLaVA, MiniCPM-V, Qwen2-VL, etc.) usually do not."
)
WARNING_BANNER_STRONG = (
    "🛑 This model is on the known-no-tool-support list. "
    "Switch to a tool-capable model (e.g. gpt-4o-mini, qwen3 instruct/MTP, "
    "llama3-tools, etc.) before sending requests."
)


def is_known_non_tool_model(model_name: str) -> bool:
    if not model_name:
        return False
    n = model_name.lower()
    return any(needle in n for needle in KNOWN_NON_TOOL_MODELS)


def banner_for(model_name: str) -> str:
    if is_known_non_tool_model(model_name):
        return WARNING_BANNER_STRONG
    return WARNING_BANNER
