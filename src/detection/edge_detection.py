"""Edge maps for inspecting the boundary quality of a prepared view."""

import cv2

from .segmentation import Image8, validate_view


def canny_edges(image: Image8, low: float = 50, high: float = 150) -> Image8:
    """Find strong edges and keep weaker edge pixels connected to them."""
    validate_view(image)
    if not 0 <= low < high <= 255:
        raise ValueError("Canny thresholds must satisfy 0 <= low < high <= 255.")
    return cv2.Canny(image, low, high, L2gradient=True)
