import base64
import numpy as np
import pytest

from vision_mcp.config import load_config
from vision_mcp.core import validation as v
from vision_mcp.errors import VisionError, ErrorCode

CFG = load_config()


def test_validate_file_exists_ok(sample_image_path):
    v.validate_file_exists(sample_image_path)  # no raise


def test_validate_file_exists_missing():
    with pytest.raises(VisionError) as e:
        v.validate_file_exists("/no/such/file.png")
    assert e.value.code == ErrorCode.INVALID_IMAGE


def test_validate_extension_allowed():
    v.validate_extension("a.PNG")
    v.validate_extension("b.jpeg")


def test_validate_extension_rejected():
    with pytest.raises(VisionError) as e:
        v.validate_extension("a.gif")
    assert e.value.code == ErrorCode.INVALID_IMAGE


def test_validate_base64_ok():
    raw = base64.b64encode(b"hello").decode()
    assert v.validate_base64(raw) == b"hello"


def test_validate_base64_bad():
    with pytest.raises(VisionError) as e:
        v.validate_base64("not!!base64")
    assert e.value.code == ErrorCode.INVALID_BASE64


def test_validate_dimensions_ok():
    arr = np.zeros((100, 100, 3), dtype=np.uint8)
    v.validate_image_dimensions(arr, CFG)


def test_validate_dimensions_too_large():
    arr = np.zeros((10, 10, 3), dtype=np.uint8)
    big = load_config()
    object.__setattr__(big, "max_dimension", 5)
    with pytest.raises(VisionError) as e:
        v.validate_image_dimensions(arr, big)
    assert e.value.code == ErrorCode.IMAGE_TOO_LARGE
