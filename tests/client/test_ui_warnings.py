from __future__ import annotations

import pytest

from vision_client.ui.warnings import (
    WARNING_BANNER,
    WARNING_BANNER_STRONG,
    banner_for,
    is_known_non_tool_model,
)


@pytest.mark.parametrize(
    "name",
    [
        "llava-1.5-7b",
        "bakllava-v1",
        "Qwen2-VL-7B-Instruct",
        "minicpm-v-2_6",
        "moondream2",
        "InternVL-Chat-V1-5",
    ],
)
def test_flags_known_non_tool_models(name):
    assert is_known_non_tool_model(name) is True


@pytest.mark.parametrize(
    "name",
    [
        "gpt-4o-mini",
        "qwen3.5-9b-mtp",
        "llama-3.1-70b-tools",
        "claude-opus-4-7",
        "",
    ],
)
def test_passes_tool_capable_or_empty(name):
    assert is_known_non_tool_model(name) is False


def test_banner_strong_for_blocked_model():
    assert banner_for("LLaVA-13b") == WARNING_BANNER_STRONG


def test_banner_default_for_unknown():
    assert banner_for("gpt-4o-mini") == WARNING_BANNER
