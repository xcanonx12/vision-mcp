from __future__ import annotations

import numpy as np
import cv2
import httpx

from vision_mcp.config import Config
from vision_mcp.core import validation as v
from vision_mcp.core.ssrf import assert_url_safe
from vision_mcp.errors import ErrorCode, VisionError


def read_image(path: str, cfg: Config) -> np.ndarray:
    v.validate_file_exists(path)
    v.validate_extension(path)
    with open(path, "rb") as f:
        data = f.read()
    v.validate_size_bytes(data, cfg)
    v.validate_mime(data)
    arr = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if arr is None:
        raise VisionError(ErrorCode.INVALID_IMAGE, f"OpenCV could not decode: {path}")
    v.validate_image_dimensions(arr, cfg)
    return arr


def decode_base64_image(b64: str, cfg: Config) -> np.ndarray:
    data = v.validate_base64(b64)
    v.validate_size_bytes(data, cfg)
    v.validate_mime(data)
    arr = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if arr is None:
        raise VisionError(ErrorCode.INVALID_IMAGE, "OpenCV could not decode base64 image")
    v.validate_image_dimensions(arr, cfg)
    return arr


def download_image(url: str, cfg: Config) -> np.ndarray:
    assert_url_safe(url)
    try:
        with httpx.Client(timeout=cfg.request_timeout, follow_redirects=False) as c:
            r = c.get(url)
            r.raise_for_status()
    except httpx.HTTPError as exc:
        raise VisionError(ErrorCode.DOWNLOAD_FAILED, f"Download failed: {exc}") from exc
    data = r.content
    v.validate_size_bytes(data, cfg)
    v.validate_mime(data)
    arr = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if arr is None:
        raise VisionError(ErrorCode.INVALID_IMAGE, "Downloaded data is not a decodable image")
    v.validate_image_dimensions(arr, cfg)
    return arr
