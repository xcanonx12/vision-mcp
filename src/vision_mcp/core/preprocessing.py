from __future__ import annotations

import cv2
import numpy as np


def grayscale(img: np.ndarray) -> np.ndarray:
    if img.ndim == 2:
        return img
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


def denoise(img: np.ndarray) -> np.ndarray:
    if img.ndim == 2:
        return cv2.fastNlMeansDenoising(img, h=10)
    return cv2.fastNlMeansDenoisingColored(img, h=10)


def threshold(img: np.ndarray) -> np.ndarray:
    gray = grayscale(img)
    return cv2.adaptiveThreshold(
        gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 31, 10
    )


def deskew(img: np.ndarray) -> np.ndarray:
    gray = grayscale(img)
    inv = cv2.bitwise_not(gray)
    coords = np.column_stack(np.where(inv > 0))
    if coords.size == 0:
        return img
    angle = cv2.minAreaRect(coords)[-1]
    angle = -(90 + angle) if angle < -45 else -angle
    if abs(angle) < 0.5:
        return img
    h, w = img.shape[:2]
    m = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    return cv2.warpAffine(
        img, m, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE
    )


def resize(
    img: np.ndarray,
    width: int | None = None,
    height: int | None = None,
    max_dimension: int | None = None,
    keep_aspect: bool = True,
) -> np.ndarray:
    h, w = img.shape[:2]
    if max_dimension is not None:
        scale = max_dimension / max(h, w)
        if scale >= 1.0:
            return img
        return cv2.resize(img, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
    if width is None and height is None:
        return img
    if keep_aspect and (width is None or height is None):
        if width is not None:
            scale = width / w
        else:
            scale = height / h
        return cv2.resize(img, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
    new_w = width if width is not None else w
    new_h = height if height is not None else h
    return cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)


_STEPS = {
    "grayscale": lambda img: grayscale(img),
    "denoise": lambda img: denoise(img),
    "threshold": lambda img: threshold(img),
    "deskew": lambda img: deskew(img),
}


def preprocess_pipeline(img: np.ndarray, steps: dict | None) -> np.ndarray:
    out = img
    for name in ("deskew", "grayscale", "denoise", "threshold"):
        if steps and steps.get(name):
            out = _STEPS[name](out)
    return out
