from vision_mcp import errors


def test_error_codes_present():
    for code in ["INVALID_IMAGE", "INVALID_BASE64", "IMAGE_TOO_LARGE",
                 "DOWNLOAD_FAILED", "MODEL_UNAVAILABLE", "OCR_FAILED",
                 "TIMEOUT", "SSRF_BLOCKED"]:
        assert getattr(errors.ErrorCode, code) == code


def test_success_response():
    assert errors.success_response(markdown="# hi") == {"success": True, "markdown": "# hi"}


def test_error_response_from_exception():
    err = errors.VisionError(errors.ErrorCode.INVALID_BASE64, "bad pad")
    assert errors.error_response(err) == {
        "success": False,
        "error": {"code": "INVALID_BASE64", "message": "bad pad"},
    }
