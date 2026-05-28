from __future__ import annotations


class ErrorCode:
    INVALID_IMAGE = "INVALID_IMAGE"
    INVALID_BASE64 = "INVALID_BASE64"
    IMAGE_TOO_LARGE = "IMAGE_TOO_LARGE"
    DOWNLOAD_FAILED = "DOWNLOAD_FAILED"
    MODEL_UNAVAILABLE = "MODEL_UNAVAILABLE"
    OCR_FAILED = "OCR_FAILED"
    TIMEOUT = "TIMEOUT"
    SSRF_BLOCKED = "SSRF_BLOCKED"


class VisionError(Exception):
    def __init__(self, code: str, message: str):
        self.code = code
        self.message = message
        super().__init__(f"{code}: {message}")


def success_response(**fields) -> dict:
    return {"success": True, **fields}


def error_response(err: VisionError) -> dict:
    return {"success": False, "error": {"code": err.code, "message": err.message}}
