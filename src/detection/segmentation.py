"""Foreground masks for bright structures on a darker background."""

import cv2
import numpy as np
from numpy.typing import NDArray

from src.preprocessing.contrast import validate_image

Image8 = NDArray[np.uint8]


def validate_view(image: Image8) -> None:
    """Require a prepared 8-bit view for binary OpenCV operations."""
    validate_image(image)
    if image.dtype != np.uint8:
        raise ValueError("Preprocess the frame to uint8 before detection.")


def otsu_threshold(image: Image8) -> Image8:
    """Choose a global split that minimizes within-class intensity variance."""
    validate_view(image)
    if image.min() == image.max():
        return np.zeros_like(image)
    _, mask = cv2.threshold(image, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    return mask


def clean_mask(mask: Image8) -> Image8:
    """Remove small speckles and seal small gaps with opening and closing."""
    validate_view(mask)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    opened = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    return cv2.morphologyEx(opened, cv2.MORPH_CLOSE, kernel)


def connected_components(
    mask: Image8,
) -> tuple[NDArray[np.int32], NDArray[np.int32], NDArray[np.float64]]:
    """Return labels, [left, top, width, height, area] and (x, y) centroids.

    Row zero is the background. Component area counts foreground pixels,
    including boundary pixels, so it is suitable for equivalent diameters.
    """
    validate_view(mask)
    _, labels, stats, centers = cv2.connectedComponentsWithStats(mask, connectivity=8)
    return labels, stats, centers
