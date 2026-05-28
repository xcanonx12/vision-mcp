import base64
import cv2
import numpy as np
import pytest

from vision_mcp.config import load_config
from vision_mcp.core import image_io as io
from vision_mcp.errors import VisionError, ErrorCode

CFG = load_config()


def test_read_image_ok(sample_image_path):
    arr = io.read_image(sample_image_path, CFG)
    assert arr.ndim == 3 and arr.shape[2] == 3


def test_read_image_missing():
    with pytest.raises(VisionError) as e:
        io.read_image("/no/file.png", CFG)
    assert e.value.code == ErrorCode.INVALID_IMAGE


def test_decode_base64_image(sample_image_path):
    raw = open(sample_image_path, "rb").read()
    b64 = base64.b64encode(raw).decode()
    arr = io.decode_base64_image(b64, CFG)
    assert arr.shape[0] == 40 and arr.shape[1] == 60


def test_decode_base64_bad():
    with pytest.raises(VisionError) as e:
        io.decode_base64_image("@@@@", CFG)
    assert e.value.code == ErrorCode.INVALID_BASE64
