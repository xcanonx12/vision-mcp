from vision_mcp.schemas.tool_schemas import TOOL_SCHEMAS, get_schema


def test_all_required_tools_present():
    names = {t["function"]["name"] for t in TOOL_SCHEMAS}
    assert {"ocr_from_path", "ocr_from_base64", "ocr_from_url",
            "resize", "grayscale", "convert_format", "encode_base64",
            "decode_base64", "list_directory_images", "health"} <= names


def test_schema_shape():
    s = get_schema("ocr_from_path")
    assert s["type"] == "function"
    assert "image_path" in s["function"]["parameters"]["properties"]
    assert s["function"]["parameters"]["required"] == ["image_path"]
