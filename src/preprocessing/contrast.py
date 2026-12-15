"""Grayscale validation and contrast transforms for SEM frames."""

import cv2
import numpy as np
from numpy.typing import NDArray

GrayImage = NDArray[np.uint8] | NDArray[np.uint16]


def validate_image(image: GrayImage) -> None:
    """Reject missing, empty, color or unsupported arrays before calling OpenCV."""
    if not isinstance(image, np.ndarray) or image.ndim != 2 or not image.size:
        raise ValueError("Expected a non-empty 2-D grayscale image.")
    if image.dtype not in (np.uint8, np.uint16):
        raise ValueError("Expected uint8 or uint16 grayscale pixels.")


def normalize(image: GrayImage) -> NDArray[np.uint8]:
    """Stretch the observed range to 8 bits on a separate array."""
    validate_image(image)
    return cv2.normalize(image, None, 0, 255, cv2.NORM_MINMAX, dtype=cv2.CV_8U)


def clahe(image: GrayImage, clip_limit: float = 1.5) -> GrayImage:
    """Boost local contrast with limited amplification of background noise."""
    validate_image(image)
    if not np.isfinite(clip_limit) or clip_limit <= 0:
        raise ValueError("CLAHE clip limit must be finite and positive.")
    return cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(8, 8)).apply(image)
