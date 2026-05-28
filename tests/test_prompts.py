from vision_mcp.core import prompts


def test_system_prompt_markdown_only():
    s = prompts.OCR_SYSTEM_PROMPT.lower()
    assert "markdown" in s
    assert "do not" in s or "only" in s


def test_user_prompt_nonempty():
    assert len(prompts.OCR_USER_PROMPT.strip()) > 0
