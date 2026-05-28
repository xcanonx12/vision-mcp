from __future__ import annotations

import numpy as np

from vision_mcp.config import Config, load_config
from vision_mcp.core import encoding, image_io, preprocessing
from vision_mcp.errors import ErrorCode, VisionError, error_response, success_response


def _load(image_path: str | None, image_base64: str | None, cfg: Config) -> np.ndarray:
    if image_path:
        return image_io.read_image(image_path, cfg)
    if image_base64:
        return image_io.decode_base64_image(image_base64, cfg)
    raise VisionError(ErrorCode.INVALID_IMAGE, "Provide image_path or image_base64")


def _emit(img: np.ndarray, fmt: str) -> dict:
    h, w = img.shape[:2]
    return success_response(
        image_base64=encoding.encode_image_base64(img, fmt),
        format=fmt.lower().replace("jpg", "jpeg"),
        width=w,
        height=h,
    )


def grayscale_tool(image_path: str | None = None, image_base64: str | None = None,
                   output_format: str = "png", cfg: Config | None = None) -> dict:
    cfg = cfg or load_config()
    try:
        img = preprocessing.grayscale(_load(image_path, image_base64, cfg))
        return _emit(img, output_format)
    except VisionError as e:
        return error_response(e)
    except Exception as e:  # noqa: BLE001 - guarantee tool returns standard error contract
        return error_response(VisionError(ErrorCode.INVALID_IMAGE, str(e)))


def resize_tool(image_path: str | None = None, image_base64: str | None = None,
                width: int | None = None, height: int | None = None,
                max_dimension: int | None = None, keep_aspect: bool = True,
                output_format: str = "png", cfg: Config | None = None) -> dict:
    cfg = cfg or load_config()
    try:
        img = _load(image_path, image_base64, cfg)
        img = preprocessing.resize(img, width, height, max_dimension, keep_aspect)
        return _emit(img, output_format)
    except VisionError as e:
        return error_response(e)
    except Exception as e:  # noqa: BLE001 - guarantee tool returns standard error contract
        return error_response(VisionError(ErrorCode.INVALID_IMAGE, str(e)))


def convert_format_tool(target_format: str, image_path: str | None = None,
                        image_base64: str | None = None, cfg: Config | None = None) -> dict:
    cfg = cfg or load_config()
    try:
        img = _load(image_path, image_base64, cfg)
        return _emit(img, target_format)
    except VisionError as e:
        return error_response(e)
    except Exception as e:  # noqa: BLE001 - guarantee tool returns standard error contract
        return error_response(VisionError(ErrorCode.INVALID_IMAGE, str(e)))


def encode_base64_tool(image_path: str, output_format: str = "png",
                       cfg: Config | None = None) -> dict:
    cfg = cfg or load_config()
    try:
        img = image_io.read_image(image_path, cfg)
        return success_response(image_base64=encoding.encode_image_base64(img, output_format))
    except VisionError as e:
        return error_response(e)
    except Exception as e:  # noqa: BLE001 - guarantee tool returns standard error contract
        return error_response(VisionError(ErrorCode.INVALID_IMAGE, str(e)))


def decode_base64_tool(image_base64: str, output_path: str,
                       cfg: Config | None = None) -> dict:
    cfg = cfg or load_config()
    try:
        img = image_io.decode_base64_image(image_base64, cfg)
        import cv2
        if not cv2.imwrite(output_path, img):
            raise VisionError(ErrorCode.INVALID_IMAGE, f"Could not write {output_path}")
        h, w = img.shape[:2]
        return success_response(output_path=output_path, width=w, height=h)
    except VisionError as e:
        return error_response(e)
    except Exception as e:  # noqa: BLE001 - guarantee tool returns standard error contract
        return error_response(VisionError(ErrorCode.INVALID_IMAGE, str(e)))
