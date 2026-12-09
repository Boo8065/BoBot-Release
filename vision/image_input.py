"""Shared image loader for in-memory frames and legacy screenshot paths."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np

ImageSource = np.ndarray | bytes | bytearray | memoryview | str | Path


def load_image(source: ImageSource, flags: int = cv2.IMREAD_COLOR) -> np.ndarray | None:
    """Load an image from RAM or disk without changing its pixel content."""
    if isinstance(source, np.ndarray):
        image = source
        if image.size == 0:
            return None
        if flags == cv2.IMREAD_GRAYSCALE and image.ndim == 3:
            if image.shape[2] == 4:
                return cv2.cvtColor(image, cv2.COLOR_BGRA2GRAY)
            return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        if flags == cv2.IMREAD_COLOR and image.ndim == 2:
            return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
        if flags == cv2.IMREAD_COLOR and image.ndim == 3 and image.shape[2] == 4:
            return cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
        return image
    if isinstance(source, (bytes, bytearray, memoryview)):
        encoded = np.frombuffer(source, dtype=np.uint8)
        if encoded.size == 0:
            return None
        return cv2.imdecode(encoded, flags)
    return cv2.imread(str(source), flags)


def is_image_frame(source: Any) -> bool:
    return isinstance(source, np.ndarray)
