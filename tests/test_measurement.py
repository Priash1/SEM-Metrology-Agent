"""Geometry tests drawn independently of the mock instrument."""

from math import cos, radians, sin

import cv2
import numpy as np
import pytest

from src.detection import detect
from src.measurement import measure_diameter, measure_distance, measure_width
from src.preprocessing import preprocess


@pytest.mark.parametrize(("width", "angle"), [(32, 0), (43, 26), (24, 73), (38, 90)])
def test_electrode_width(width: int, angle: int) -> None:
    """Generate an ideal rotated strip analytically, then measure its short side."""
    y, x = np.mgrid[:256, :256] - 127.5
    theta = radians(angle)
    across = x * cos(theta) + y * sin(theta)
    along = y * cos(theta) - x * sin(theta)
    image = np.zeros((256, 256), np.uint8)
    image[(np.abs(across) < width / 2) & (np.abs(along) < 87)] = 220
    image[10:175, 6:20] = 185  # Narrower candidate.
    measurement = measure_width(detect(preprocess(image)).objects)
    assert measurement.pixels == pytest.approx(width, abs=0.6)
    assert len(measurement.targets) == 1


def test_area_equivalent_diameter() -> None:
    """Check the larger disk to within one pixel of its design diameter."""
    image = np.zeros((180, 240), np.uint8)
    cv2.circle(image, (62, 92), 42, 215, thickness=-1)
    cv2.circle(image, (192, 75), 19, 215, thickness=-1)
    result = measure_diameter(detect(preprocess(image)).objects)
    assert result.pixels == pytest.approx(84, abs=1)
    assert result.targets[0].center == pytest.approx((62, 92), abs=0.1)


def test_diagonal_distance_uses_two_largest_centroids() -> None:
    """The two largest centers differ by (120, 90), giving a 150-pixel segment."""
    image = np.zeros((220, 280), np.uint8)
    for x, y, radius in [(60, 55, 33), (180, 145, 26), (228, 51, 15)]:
        cv2.circle(image, (x, y), radius, 200, thickness=-1)
    result = measure_distance(detect(preprocess(image)).objects)
    assert result.pixels == pytest.approx(150, abs=0.1)
    assert result.start == pytest.approx((60, 55), abs=0.1)
    assert result.end == pytest.approx((180, 145), abs=0.1)


def test_insufficient_targets_fail_clearly() -> None:
    """One pillar cannot establish a separation, and lines are not electrodes."""
    image = np.zeros((120, 180), np.uint8)
    cv2.circle(image, (55, 43), 20, 200, thickness=-1)
    image[80:85, 8:164] = 180
    objects = detect(preprocess(image)).objects
    with pytest.raises(ValueError, match="2 complete pillar"):
        measure_distance(objects)
    with pytest.raises(ValueError, match="electrode"):
        measure_width(objects)
    with pytest.raises(ValueError, match="pillar"):
        measure_diameter([])
