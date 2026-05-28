from __future__ import annotations

from vision_mcp.config import Config, load_config
from vision_mcp.core import encoding, image_io, inference, markdown, preprocessing
from vision_mcp.errors import ErrorCode, VisionError, error_response, success_response
from vision_mcp.logging import get_logger, timed

_log = get_logger("vision_mcp.ocr")


def _ocr_array(img, cfg: Config, preprocess: dict | None, max_tokens: int | None) -> dict:
    with timed() as pre:
        img = preprocessing.preprocess_pipeline(img, preprocess)
        img = preprocessing.resize(img, max_dimension=cfg.max_dimension)
        b64 = encoding.encode_image_base64(img, "jpeg", quality=90)
    with timed() as inf_t:
        raw = inference.run_ocr(b64, cfg, image_format="jpeg", max_tokens=max_tokens)
    md = markdown.normalize_tables(markdown.clean_markdown(raw))
    _log.info("ocr done preprocess_ms=%.1f inference_ms=%.1f chars=%d",
              pre.duration_ms, inf_t.duration_ms, len(md))
    return success_response(markdown=md)


def ocr_from_path(image_path: str, preprocess: dict | None = None,
                  max_tokens: int | None = None, cfg: Config | None = None) -> dict:
    cfg = cfg or load_config()
    try:
        img = image_io.read_image(image_path, cfg)
        return _ocr_array(img, cfg, preprocess, max_tokens)
    except VisionError as e:
        return error_response(e)
    except Exception as e:  # noqa: BLE001 - guarantee tool returns standard error contract
        return error_response(VisionError(ErrorCode.OCR_FAILED, str(e)))


def ocr_from_base64(image_base64: str, preprocess: dict | None = None,
                    max_tokens: int | None = None, cfg: Config | None = None) -> dict:
    cfg = cfg or load_config()
    try:
        img = image_io.decode_base64_image(image_base64, cfg)
        return _ocr_array(img, cfg, preprocess, max_tokens)
    except VisionError as e:
        return error_response(e)
    except Exception as e:  # noqa: BLE001 - guarantee tool returns standard error contract
        return error_response(VisionError(ErrorCode.OCR_FAILED, str(e)))


def ocr_from_url(url: str, preprocess: dict | None = None,
                 max_tokens: int | None = None, cfg: Config | None = None) -> dict:
    cfg = cfg or load_config()
    try:
        img = image_io.download_image(url, cfg)
        return _ocr_array(img, cfg, preprocess, max_tokens)
    except VisionError as e:
        return error_response(e)
    except Exception as e:  # noqa: BLE001 - guarantee tool returns standard error contract
        return error_response(VisionError(ErrorCode.OCR_FAILED, str(e)))
