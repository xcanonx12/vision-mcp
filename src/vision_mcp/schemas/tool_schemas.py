from __future__ import annotations


def _fn(name, description, properties, required):
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {"type": "object", "properties": properties, "required": required},
        },
    }


_STR = {"type": "string"}
_INT = {"type": "integer"}
_OBJ = {"type": "object"}

TOOL_SCHEMAS = [
    _fn("ocr_from_path", "Run OCR on a local image file; returns markdown.",
        {"image_path": _STR}, ["image_path"]),
    _fn("ocr_from_base64", "Run OCR on a base64 image; returns markdown.",
        {"image_base64": _STR}, ["image_base64"]),
    _fn("ocr_from_url", "Download an image from a public URL and run OCR.",
        {"url": _STR}, ["url"]),
    _fn("resize", "Resize an image by width/height or max_dimension.",
        {"image_path": _STR, "image_base64": _STR, "width": _INT,
         "height": _INT, "max_dimension": _INT}, []),
    _fn("grayscale", "Convert an image to grayscale.",
        {"image_path": _STR, "image_base64": _STR}, []),
    _fn("convert_format", "Convert an image to a target format.",
        {"target_format": _STR, "image_path": _STR, "image_base64": _STR},
        ["target_format"]),
    _fn("encode_base64", "Read an image and return its base64.",
        {"image_path": _STR}, ["image_path"]),
    _fn("decode_base64", "Decode a base64 image to a file path.",
        {"image_base64": _STR, "output_path": _STR}, ["image_base64", "output_path"]),
    _fn("list_directory_images", "List supported images in a directory.",
        {"directory": _STR, "recursive": {"type": "boolean"}}, ["directory"]),
    _fn("health", "Check llama-server connectivity and model readiness.", {}, []),
]


def get_schema(name: str) -> dict:
    for s in TOOL_SCHEMAS:
        if s["function"]["name"] == name:
            return s
    raise KeyError(name)
