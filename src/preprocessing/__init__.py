"""Build a contrast-enhanced view without modifying the acquired frame."""

import numpy as np
from numpy.typing import NDArray

from .contrast import GrayImage, clahe, normalize
from .denoising import gaussian_filter, median_filter
from .focus import focus_score

__all__ = [
    "clahe",
    "focus_score",
    "gaussian_filter",
    "median_filter",
    "normalize",
    "preprocess",
]


def preprocess(image: GrayImage) -> NDArray[np.uint8]:
    """Denoise at native bit depth, then stretch and enhance local contrast."""
    smooth = gaussian_filter(median_filter(image))
    return clahe(normalize(smooth))
