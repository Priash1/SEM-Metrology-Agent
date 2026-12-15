"""Relative sharpness metric for frames of the same scene."""

import cv2
import numpy as np

from .contrast import GrayImage, validate_image


def focus_score(image: GrayImage) -> float:
    """Return Laplacian variance in 8-bit intensity units squared.

    Compare like exposures and noise levels. Noise can raise this score, so it
    measures high-frequency content and does not establish measurement accuracy.
    """
    validate_image(image)
    scale = 255.0 / np.iinfo(image.dtype).max
    return float(cv2.Laplacian(image, cv2.CV_64F, scale=scale).var())
