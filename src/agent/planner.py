"""Choose a geometric operation independently of the image source."""

from collections.abc import Callable, Sequence

from src.agent.task_parser import Task
from src.detection import Feature
from src.measurement import (
    Measurement,
    measure_diameter,
    measure_distance,
    measure_width,
)


def select_algorithm(task: Task) -> Callable[[Sequence[Feature]], Measurement]:
    """Select the measurement rule for an already parsed task."""
    return {
        Task.WIDTH: measure_width,
        Task.DIAMETER: measure_diameter,
        Task.DISTANCE: measure_distance,
    }[task]
