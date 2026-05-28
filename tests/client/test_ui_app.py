from __future__ import annotations

import gradio as gr

from vision_client.ui import build_app


def test_build_app_returns_blocks():
    app = build_app()
    assert isinstance(app, gr.Blocks)
    assert app.title == "Vision MCP Chat"
