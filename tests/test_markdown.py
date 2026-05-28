from vision_mcp.core import markdown as md


def test_strip_fenced_wrapper():
    raw = "```markdown\n# Title\ntext\n```"
    assert md.clean_markdown(raw) == "# Title\ntext"


def test_strip_assistant_chatter():
    raw = "Sure! Here is the transcription:\n\n# Title"
    out = md.clean_markdown(raw)
    assert out.startswith("# Title")


def test_plain_passthrough():
    raw = "# Title\n\nbody"
    assert md.clean_markdown(raw) == "# Title\n\nbody"
