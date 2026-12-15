"""Pixel-space geometry shared by all three offline measurement tasks."""

from collections.abc import Sequence
from dataclasses import dataclass
from math import dist, isfinite

from src.detection.object_detection import Feature, Point


@dataclass(frozen=True)
class Measurement:
    """A measured segment and the objects used to locate it."""

    start: Point
    end: Point
    targets: tuple[Feature, ...]

    def __post_init__(self) -> None:
        """Only finite, positive lengths represent a successful measurement."""
        if not self.targets or not isfinite(self.pixels) or self.pixels <= 0:
            raise ValueError("Invalid measurement geometry.")

    @property
    def pixels(self) -> float:
        """Use the same unrounded endpoints for the value and annotation."""
        return dist(self.start, self.end)


def largest_pillars(objects: Sequence[Feature], count: int) -> list[Feature]:
    """Select fully detected pillars by decreasing foreground area."""
    pillars = [obj for obj in objects if obj.kind == "pillar" and obj.area > 0]
    if len(pillars) < count:
        noun = "pillar" if count == 1 else "pillars"
        raise ValueError(f"Need {count} complete {noun}, detected {len(pillars)}.")
    return sorted(pillars, key=lambda obj: obj.area, reverse=True)[:count]
