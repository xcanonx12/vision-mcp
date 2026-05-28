import base64
import cv2
import numpy as np

from vision_mcp.config import load_config
from vision_mcp.core import encoding, preprocessing

CFG = load_config()


def test_large_image_downscaled_before_encode():
    big = np.zeros((6000, 8000, 3), dtype=np.uint8)
    small = preprocessing.resize(big, max_dimension=CFG.max_dimension)
    assert max(small.shape[:2]) <= CFG.max_dimension


def test_jpeg_smaller_than_png_for_photo():
    img = (np.random.rand(500, 500, 3) * 255).astype(np.uint8)
    png = len(encoding.numpy_to_bytes(img, "png"))
    jpg = len(encoding.numpy_to_bytes(img, "jpeg", quality=90))
    assert jpg < png
