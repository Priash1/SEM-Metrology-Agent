"""Robust electrode width from the central portions of its two long edges."""

from collections.abc import Sequence

import cv2
import numpy as np

from src.detection import Feature

from .geometry import Measurement


def _electrode_width(obj: Feature) -> Measurement:
    """Project boundary pixels onto the electrode's short axis."""
    rect = cv2.minAreaRect(obj.contour)
    short, long = sorted(rect[1])
    if short <= 0:
        raise ValueError("Degenerate electrode boundary.")

    # Two adjacent sides of the rotated box give both possible directions.
    sides = np.diff(cv2.boxPoints(rect).astype(float), axis=0)[:2]
    across = sides[np.argmin(np.linalg.norm(sides, axis=1))]
    across /= np.linalg.norm(across)
    along = np.array([-across[1], across[0]])
    center = np.asarray(obj.center)
    offsets = obj.contour.reshape(-1, 2) - center

    # Retain the middle 60% to suppress rounded ends. A median on each side
    # also tolerates isolated edge excursions caused by image noise.
    profile = offsets[np.abs(offsets @ along) <= 0.3 * long] @ across
    left, right = profile[profile < 0], profile[profile > 0]
    if not left.size or not right.size:
        raise ValueError("Could not locate both electrode edges.")

    # OpenCV traces pixel centers. Expand each edge by half a projected
    # sampling step, giving a width of N for a run of N axis-aligned pixels.
    half_step = np.max(np.abs(across)) / 2
    start = center + (np.median(left) - half_step) * across
    end = center + (np.median(right) + half_step) * across
    return Measurement(tuple(map(float, start)), tuple(map(float, end)), (obj,))


def measure_width(objects: Sequence[Feature]) -> Measurement:
    """Return the largest observed short-axis width among eligible electrodes."""
    electrodes = [obj for obj in objects if obj.kind == "electrode"]
    if not electrodes:
        raise ValueError("No complete rectangular electrode detected.")
    return max(map(_electrode_width, electrodes), key=lambda width: width.pixels)
