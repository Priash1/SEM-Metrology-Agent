"""Identify fully visible bright circles and elongated rectangles."""

from dataclasses import dataclass
from math import pi
from typing import Literal

import cv2
import numpy as np
from numpy.typing import NDArray

from .segmentation import (
    Image8,
    clean_mask,
    connected_components,
    otsu_threshold,
    validate_view,
)

Contour = NDArray[np.int32]
Point = tuple[float, float]
Kind = Literal["pillar", "electrode", "line"]


@dataclass(frozen=True)
class Feature:
    """Geometry observed in the image. Coordinates are (x, y) in pixels."""

    kind: Kind
    center: Point
    area: int
    contour: Contour


@dataclass(frozen=True)
class Detection:
    """Segmentation and the subset of components with a recognized shape."""

    mask: Image8
    objects: tuple[Feature, ...]


def find_contours(mask: Image8) -> tuple[Contour, ...]:
    """Trace every exterior boundary pixel for subsequent width profiles."""
    validate_view(mask)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    return tuple(contours)


def is_circle(contour: Contour, area: int) -> bool:
    """Require a near-round perimeter and a substantially filled enclosing disk."""
    perimeter = cv2.arcLength(contour, True)
    _, radius = cv2.minEnclosingCircle(contour)
    if perimeter <= 0 or radius <= 0:
        return False
    circularity = 4 * pi * cv2.contourArea(contour) / perimeter**2
    disk_fill = area / (pi * radius**2)
    return circularity >= 0.79 and disk_fill >= 0.86


def _classify(contour: Contour, area: int) -> Kind | None:
    """Use shape ratios and the demo's minimum strip width to reject clutter."""
    if is_circle(contour, area):
        return "pillar"
    short, long = sorted(cv2.minAreaRect(contour)[1])
    if short <= 0 or long / short < 2:
        return None
    # Curved fragments, hollow shapes and merged regions underfill their box.
    if area / ((short + 1) * (long + 1)) < 0.85:
        return None
    return "line" if short + 1 < 10 else "electrode"


def detect(processed: Image8) -> Detection:
    """Segment bright objects and ignore small, clipped or irregular regions."""
    mask = clean_mask(otsu_threshold(processed))
    labels, stats, centers = connected_components(mask)
    height, width = mask.shape
    features = []
    for contour in find_contours(mask):
        # A boundary pixel links the traced shape to its component statistics.
        x, y = contour[0, 0]
        index = labels[y, x]
        left, top, w, h, area = stats[index]
        if (
            area < 100
            or left == 0
            or top == 0
            or left + w >= width
            or top + h >= height
        ):
            continue
        kind = _classify(contour, int(area))
        if kind is not None:
            cx, cy = centers[index]
            features.append(Feature(kind, (float(cx), float(cy)), int(area), contour))
    return Detection(mask, tuple(features))
