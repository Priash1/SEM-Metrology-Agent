"""Non-destructive smoothing for noisy electron micrographs."""

import cv2
import numpy as np

from .contrast import GrayImage, validate_image


def median_filter(image: GrayImage, kernel_size: int = 3) -> GrayImage:
    """Suppress isolated bright or dark pixels with a local median."""
    validate_image(image)
    if kernel_size not in (3, 5):
        raise ValueError("Use a median kernel of 3 or 5 for 8/16-bit frames.")
    return cv2.medianBlur(image, kernel_size)


def gaussian_filter(image: GrayImage, sigma: float = 0.9) -> GrayImage:
    """Smooth high-frequency noise with a Gaussian of given sigma in pixels."""
    validate_image(image)
    if not np.isfinite(sigma) or sigma <= 0:
        raise ValueError("Gaussian sigma must be finite and positive.")
    return cv2.GaussianBlur(image, (0, 0), sigmaX=sigma)
