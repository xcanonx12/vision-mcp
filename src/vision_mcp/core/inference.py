from __future__ import annotations

from openai import APIConnectionError, APIError, APITimeoutError, OpenAI

from vision_mcp.config import Config
from vision_mcp.core.prompts import OCR_SYSTEM_PROMPT, OCR_USER_PROMPT
from vision_mcp.errors import ErrorCode, VisionError
from vision_mcp.logging import get_logger

_log = get_logger("vision_mcp.inference")


def create_openai_client(cfg: Config) -> OpenAI:
    return OpenAI(
        base_url=cfg.llama_cpp_url,
        api_key="not-needed-for-llama-cpp",
        timeout=cfg.request_timeout,
    )


def build_chat_request(b64: str, cfg: Config, image_format: str = "png",
                       max_tokens: int | None = None) -> dict:
    data_uri = f"data:image/{image_format};base64,{b64}"
    return {
        "model": cfg.model_name,
        "messages": [
            {"role": "system", "content": OCR_SYSTEM_PROMPT},
            {"role": "user", "content": [
                {"type": "text", "text": OCR_USER_PROMPT},
                {"type": "image_url", "image_url": {"url": data_uri}},
            ]},
        ],
        "temperature": 0.0,
        "top_p": 0.1,
        "max_tokens": max_tokens or cfg.default_max_tokens,
    }


def run_ocr(b64: str, cfg: Config, image_format: str = "png",
            max_tokens: int | None = None) -> str:
    client = create_openai_client(cfg)
    req = build_chat_request(b64, cfg, image_format, max_tokens)
    try:
        resp = client.chat.completions.create(**req)
    except APITimeoutError as exc:
        raise VisionError(ErrorCode.TIMEOUT, f"Inference timed out: {exc}") from exc
    except APIConnectionError as exc:
        raise VisionError(ErrorCode.MODEL_UNAVAILABLE, f"Cannot reach model: {exc}") from exc
    except APIError as exc:
        raise VisionError(ErrorCode.OCR_FAILED, f"Model API error: {exc}") from exc
    except Exception as exc:  # noqa: BLE001
        raise VisionError(ErrorCode.OCR_FAILED, str(exc)) from exc

    usage = getattr(resp, "usage", None)
    if usage is not None:
        _log.info("ocr tokens prompt=%s completion=%s",
                  getattr(usage, "prompt_tokens", "?"),
                  getattr(usage, "completion_tokens", "?"))
    content = resp.choices[0].message.content
    if not content:
        raise VisionError(ErrorCode.OCR_FAILED, "Empty response from model")
    return content
