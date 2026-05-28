from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

from vision_client.ui import build_app


def main() -> None:
    load_dotenv(dotenv_path=Path.cwd() / ".env", override=False)
    app = build_app()
    app.launch(
        server_name=os.environ.get("GRADIO_SERVER_NAME", "127.0.0.1"),
        server_port=int(os.environ.get("GRADIO_SERVER_PORT", "7860")),
        share=False,
    )


if __name__ == "__main__":
    main()
