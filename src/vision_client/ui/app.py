from __future__ import annotations

import os

import gradio as gr

from vision_client.ui.chat import handle_message
from vision_client.ui.state import session_state_factory
from vision_client.ui.warnings import WARNING_BANNER, banner_for


APP_TITLE = "Vision MCP Chat"


def _apply_overrides(
    provider_url: str,
    api_key: str,
    model: str,
    temperature: float,
    mcp_url: str,
    state: dict,
):
    overrides = {
        "provider_url": provider_url.strip(),
        "api_key": api_key.strip(),
        "model": model.strip(),
        "temperature": float(temperature),
        "mcp_server_url": mcp_url.strip(),
    }
    overrides = {k: v for k, v in overrides.items() if v not in ("", None)}
    state = dict(state)
    state["config_overrides"] = overrides
    state["agent"] = None
    state["tools"] = None
    return state, banner_for(model), gr.Markdown(visible=True)


def build_app() -> gr.Blocks:
    with gr.Blocks(title=APP_TITLE, fill_height=True) as demo:
        gr.Markdown(f"# {APP_TITLE}")

        with gr.Row():
            with gr.Column(scale=3):
                chatbot = gr.Chatbot(height=560, label="Conversation")
                textbox = gr.MultimodalTextbox(
                    file_types=["image"],
                    file_count="single",
                    placeholder="Ask about an image, or upload one to OCR/transform.",
                    show_label=False,
                )
                clear_btn = gr.Button("Clear conversation", variant="secondary")

            with gr.Column(scale=1, min_width=320):
                gr.Markdown("### Provider config")
                provider_url = gr.Textbox(
                    label="Provider base URL",
                    value=os.environ.get("AGENT_PROVIDER_URL", "https://api.openai.com/v1"),
                    placeholder="https://api.openai.com/v1",
                )
                api_key = gr.Textbox(
                    label="API key",
                    value=os.environ.get("AGENT_API_KEY", ""),
                    type="password",
                )
                model = gr.Textbox(
                    label="Model",
                    value=os.environ.get("AGENT_MODEL", "gpt-4o-mini"),
                )
                temperature = gr.Slider(
                    label="Temperature",
                    minimum=0.0,
                    maximum=2.0,
                    step=0.05,
                    value=float(os.environ.get("AGENT_TEMPERATURE", "0") or 0.0),
                )
                mcp_url = gr.Textbox(
                    label="MCP server URL",
                    value=os.environ.get("MCP_SERVER_URL", "http://localhost:5005/mcp"),
                )
                apply_btn = gr.Button("Apply config", variant="primary")
                banner = gr.Markdown(WARNING_BANNER)

        state = gr.State(value=session_state_factory)

        textbox.submit(
            handle_message,
            inputs=[textbox, chatbot, state],
            outputs=[chatbot, textbox, state],
        )
        clear_btn.click(
            lambda: ([], session_state_factory(), gr.MultimodalTextbox(value=None)),
            outputs=[chatbot, state, textbox],
        )
        apply_btn.click(
            _apply_overrides,
            inputs=[provider_url, api_key, model, temperature, mcp_url, state],
            outputs=[state, banner, banner],
        )
        model.change(lambda m: banner_for(m), inputs=[model], outputs=[banner])

    return demo
