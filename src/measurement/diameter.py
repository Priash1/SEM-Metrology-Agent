"""Area-equivalent diameter of a circular foreground region."""

from collections.abc import Sequence
from math import pi, sqrt

from src.detection import Feature

from .geometry import Measurement, largest_pillars


def measure_diameter(objects: Sequence[Feature]) -> Measurement:
    """Measure the largest pillar using the diameter of an equal-area disk."""
    pillar = largest_pillars(objects, 1)[0]
    radius = sqrt(pillar.area / pi)
    x, y = pillar.center
    return Measurement((x - radius, y), (x + radius, y), (pillar,))
