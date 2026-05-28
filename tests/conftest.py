import cv2
import numpy as np
import pytest

from vision_mcp.config import load_config


@pytest.fixture
def cfg():
    return load_config()


@pytest.fixture
def sample_image_path(tmp_path):
    img = np.full((40, 60, 3), 255, dtype=np.uint8)
    cv2.putText(img, "Hi", (5, 28), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 0), 2)
    p = tmp_path / "sample.png"
    cv2.imwrite(str(p), img)
    return str(p)
