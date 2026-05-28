from __future__ import annotations

import os

from vision_mcp.core.validation import ALLOWED_EXTENSIONS
from vision_mcp.errors import ErrorCode, VisionError, error_response, success_response


def list_images(directory: str, recursive: bool = False) -> dict:
    if not os.path.isdir(directory):
        return error_response(VisionError(ErrorCode.INVALID_IMAGE, f"Not a directory: {directory}"))
    found: list[str] = []
    try:
        if recursive:
            for root, _dirs, files in os.walk(directory):
                for name in files:
                    if os.path.splitext(name)[1].lower() in ALLOWED_EXTENSIONS:
                        found.append(os.path.join(root, name))
        else:
            for name in os.listdir(directory):
                full = os.path.join(directory, name)
                if os.path.isfile(full) and os.path.splitext(name)[1].lower() in ALLOWED_EXTENSIONS:
                    found.append(full)
    except OSError as e:
        return error_response(VisionError(ErrorCode.INVALID_IMAGE, f"Could not scan {directory}: {e}"))
    return success_response(images=sorted(found), count=len(found))
