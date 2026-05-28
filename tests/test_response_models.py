from vision_mcp.schemas.response_models import OcrResponse, ImageOpResponse, ErrorResponse


def test_ocr_response_roundtrip():
    m = OcrResponse(success=True, markdown="# x")
    assert m.model_dump() == {"success": True, "markdown": "# x"}


def test_image_op_response():
    m = ImageOpResponse(success=True, image_base64="abc", format="png", width=10, height=20)
    d = m.model_dump()
    assert d["format"] == "png" and d["width"] == 10


def test_error_response_model():
    m = ErrorResponse(success=False, error={"code": "OCR_FAILED", "message": "boom"})
    assert m.error["code"] == "OCR_FAILED"
