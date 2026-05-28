from __future__ import annotations

import base64

import cv2
import numpy as np

from vision_mcp.errors import ErrorCode, VisionError

_EXT = {"png": ".png", "jpg": ".jpg", "jpeg": ".jpg", "webp": ".webp",
        "bmp": ".bmp", "tiff": ".tiff"}
_MIME = {"png": "image/png", "jpg": "image/jpeg", "jpeg": "image/jpeg",
         "webp": "image/webp", "bmp": "image/bmp", "tiff": "image/tiff"}


def numpy_to_bytes(img: np.ndarray, fmt: str = "png", quality: int = 90) -> bytes:
    fmt = fmt.lower()
    if fmt not in _EXT:
        raise VisionError(ErrorCode.INVALID_IMAGE, f"Unsupported output format: {fmt}")
    params = []
    if fmt in ("jpg", "jpeg"):
        params = [cv2.IMWRITE_JPEG_QUALITY, quality]
    elif fmt == "webp":
        params = [cv2.IMWRITE_WEBP_QUALITY, quality]
    ok, buf = cv2.imencode(_EXT[fmt], img, params)
    if not ok:
        raise VisionError(ErrorCode.INVALID_IMAGE, f"Failed to encode as {fmt}")
    return buf.tobytes()


def encode_image_base64(
    img: np.ndarray, fmt: str = "png", quality: int = 90, as_data_uri: bool = False
) -> str:
    data = numpy_to_bytes(img, fmt, quality)
    b64 = base64.b64encode(data).decode("ascii")
    if as_data_uri:
        return f"data:{_MIME[fmt.lower()]};base64,{b64}"
    return b64
