from __future__ import annotations

import base64
import binascii
import os

import numpy as np

from vision_mcp.config import Config
from vision_mcp.errors import ErrorCode, VisionError

ALLOWED_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tiff"}

# magic-byte signatures for fallback MIME sniffing
_SIGNATURES = {
    b"\x89PNG\r\n\x1a\n": "image/png",
    b"\xff\xd8\xff": "image/jpeg",
    b"BM": "image/bmp",
    b"II*\x00": "image/tiff",
    b"MM\x00*": "image/tiff",
}

try:  # python-magic is optional; libmagic may be absent
    import magic as _magic  # type: ignore
    _HAVE_MAGIC = True
except Exception:  # noqa: BLE001
    _HAVE_MAGIC = False


def validate_file_exists(path: str) -> None:
    if not os.path.isfile(path):
        raise VisionError(ErrorCode.INVALID_IMAGE, f"File not found: {path}")
    if not os.access(path, os.R_OK):
        raise VisionError(ErrorCode.INVALID_IMAGE, f"File not readable: {path}")


def validate_extension(path: str) -> None:
    ext = os.path.splitext(path)[1].lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise VisionError(
            ErrorCode.INVALID_IMAGE,
            f"Unsupported extension {ext!r}; allowed: {sorted(ALLOWED_EXTENSIONS)}",
        )


def sniff_mime(data: bytes) -> str | None:
    if _HAVE_MAGIC:
        try:
            return _magic.from_buffer(data, mime=True)
        except Exception:  # noqa: BLE001
            pass
    for sig, mime in _SIGNATURES.items():
        if data.startswith(sig):
            return mime
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "image/webp"
    return None


def validate_mime(data: bytes) -> str:
    mime = sniff_mime(data)
    if mime is None or not mime.startswith("image/"):
        raise VisionError(ErrorCode.INVALID_IMAGE, f"Not a recognized image (mime={mime})")
    return mime


def validate_base64(s: str) -> bytes:
    if "," in s and s.strip().startswith("data:"):
        s = s.split(",", 1)[1]
    s = s.strip()
    try:
        return base64.b64decode(s, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise VisionError(ErrorCode.INVALID_BASE64, f"Invalid base64: {exc}") from exc


def validate_image_dimensions(arr: np.ndarray, cfg: Config) -> None:
    if arr is None or arr.size == 0:
        raise VisionError(ErrorCode.INVALID_IMAGE, "Empty/undecodable image")
    h, w = arr.shape[:2]
    if max(h, w) > cfg.max_dimension:
        raise VisionError(
            ErrorCode.IMAGE_TOO_LARGE,
            f"Dimension {max(h, w)} exceeds max {cfg.max_dimension}",
        )


def validate_size_bytes(data: bytes, cfg: Config) -> None:
    if len(data) > cfg.max_image_size_mb * 1024 * 1024:
        raise VisionError(
            ErrorCode.IMAGE_TOO_LARGE,
            f"Payload {len(data)} bytes exceeds {cfg.max_image_size_mb} MB",
        )
