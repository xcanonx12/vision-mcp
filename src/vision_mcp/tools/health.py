from __future__ import annotations

import httpx

from vision_mcp.config import Config, load_config
from vision_mcp.errors import ErrorCode, VisionError, error_response, success_response


def health_check(cfg: Config | None = None) -> dict:
    """Verify llama-server connectivity and model readiness."""
    cfg = cfg or load_config()
    try:
        h = httpx.get(f"{cfg.llama_cpp_url}/health", timeout=5.0)
        h.raise_for_status()
        m = httpx.get(f"{cfg.llama_cpp_url}/v1/models", timeout=5.0)
        m.raise_for_status()
        models = [x.get("id") for x in m.json().get("data", [])]
    except Exception as exc:  # noqa: BLE001 - normalize to standard error
        return error_response(VisionError(ErrorCode.MODEL_UNAVAILABLE, str(exc)))
    return success_response(
        status="ok",
        model=cfg.model_name,
        model_loaded=cfg.model_name in models,
        available_models=models,
    )
