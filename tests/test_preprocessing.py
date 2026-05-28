import numpy as np

from vision_mcp.core import preprocessing as pp


def _img(h=100, w=120):
    return np.random.randint(0, 255, (h, w, 3), dtype=np.uint8)


def test_grayscale_returns_2d():
    out = pp.grayscale(_img())
    assert out.ndim == 2


def test_resize_caps_max_dimension():
    out = pp.resize(_img(200, 400), max_dimension=100)
    assert max(out.shape[:2]) == 100


def test_resize_explicit_wh():
    out = pp.resize(_img(), width=50, height=30)
    assert out.shape[0] == 30 and out.shape[1] == 50


def test_threshold_binary():
    out = pp.threshold(pp.grayscale(_img()))
    assert set(np.unique(out)).issubset({0, 255})


def test_pipeline_applies_steps():
    out = pp.preprocess_pipeline(_img(), {"grayscale": True, "threshold": True})
    assert out.ndim == 2


def test_pipeline_empty_is_identity():
    img = _img()
    out = pp.preprocess_pipeline(img, {})
    assert out.shape == img.shape
