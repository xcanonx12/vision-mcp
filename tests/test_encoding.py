import base64
import cv2
import numpy as np

from vision_mcp.core import encoding as enc


def _img():
    return np.full((20, 30, 3), 128, dtype=np.uint8)


def test_numpy_to_bytes_png():
    data = enc.numpy_to_bytes(_img(), "png")
    assert cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR) is not None


def test_encode_image_base64_roundtrip():
    b64 = enc.encode_image_base64(_img(), "png")
    raw = base64.b64decode(b64)
    assert cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR).shape == (20, 30, 3)


def test_data_uri():
    uri = enc.encode_image_base64(_img(), "jpeg", as_data_uri=True)
    assert uri.startswith("data:image/jpeg;base64,")
