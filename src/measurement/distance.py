"""Center-to-center distances in the image plane."""

from collections.abc import Sequence

from src.detection import Feature

from .geometry import Measurement, largest_pillars


def measure_distance(objects: Sequence[Feature]) -> Measurement:
    """Connect the foreground centroids of the two largest pillars."""
    first, second = largest_pillars(objects, 2)
    return Measurement(first.center, second.center, (first, second))
