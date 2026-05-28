from __future__ import annotations

from mcp.server.fastmcp import FastMCP

from vision_mcp.config import load_config
from vision_mcp.tools.health import health_check as _health_check
from vision_mcp.tools import image_ops as _ops
from vision_mcp.tools.list_images import list_images as _list_images
from vision_mcp.tools import ocr as _ocr

mcp = FastMCP("vision-mcp")
_cfg = load_config()


@mcp.tool()
def health() -> dict:
    """Check llama-server connectivity and model readiness."""
    return _health_check(_cfg)


@mcp.tool()
def resize(image_path: str | None = None, image_base64: str | None = None,
           width: int | None = None, height: int | None = None,
           max_dimension: int | None = None, keep_aspect: bool = True,
           output_format: str = "png") -> dict:
    """Resize an image by width/height or capped to max_dimension. Returns base64."""
    return _ops.resize_tool(image_path, image_base64, width, height,
                            max_dimension, keep_aspect, output_format, _cfg)


@mcp.tool()
def grayscale(image_path: str | None = None, image_base64: str | None = None,
              output_format: str = "png") -> dict:
    """Convert an image to grayscale. Returns base64."""
    return _ops.grayscale_tool(image_path, image_base64, output_format, _cfg)


@mcp.tool()
def convert_format(target_format: str, image_path: str | None = None,
                   image_base64: str | None = None) -> dict:
    """Convert an image to target_format (png/jpeg/webp/bmp/tiff). Returns base64."""
    return _ops.convert_format_tool(target_format, image_path, image_base64, _cfg)


@mcp.tool()
def encode_base64(image_path: str, output_format: str = "png") -> dict:
    """Read an image from disk and return its base64 encoding."""
    return _ops.encode_base64_tool(image_path, output_format, _cfg)


@mcp.tool()
def decode_base64(image_base64: str, output_path: str) -> dict:
    """Decode a base64 image and write it to output_path."""
    return _ops.decode_base64_tool(image_base64, output_path, _cfg)


@mcp.tool()
def list_directory_images(directory: str, recursive: bool = False) -> dict:
    """List supported image files in a directory."""
    return _list_images(directory, recursive)


@mcp.tool()
def ocr_from_path(image_path: str, preprocess: dict | None = None,
                  max_tokens: int | None = None) -> dict:
    """Run OCR on a local image file. Returns markdown."""
    return _ocr.ocr_from_path(image_path, preprocess, max_tokens, _cfg)


@mcp.tool()
def ocr_from_base64(image_base64: str, preprocess: dict | None = None,
                    max_tokens: int | None = None) -> dict:
    """Run OCR on a base64-encoded image. Returns markdown."""
    return _ocr.ocr_from_base64(image_base64, preprocess, max_tokens, _cfg)


@mcp.tool()
def ocr_from_url(url: str, preprocess: dict | None = None,
                 max_tokens: int | None = None) -> dict:
    """Download an image from a public URL and run OCR. Returns markdown."""
    return _ocr.ocr_from_url(url, preprocess, max_tokens, _cfg)


def main() -> None:
    from vision_mcp import runtime

    transport = runtime.resolve_transport()
    if transport == "streamable-http":
        runtime.apply_bind(mcp.settings)
    mcp.run(transport=transport)


if __name__ == "__main__":
    main()
    
    


