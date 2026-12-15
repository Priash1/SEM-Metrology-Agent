"""Map short CLI names and explicit demo commands to one set of tasks."""

from enum import StrEnum


class Task(StrEnum):
    """Local examples only. Server challenge IDs are discovered separately."""

    WIDTH = "measure_electrode_width"
    DIAMETER = "measure_pillar_diameter"
    DISTANCE = "measure_object_distance"


def parse_task(command: str) -> Task:
    """Parse a short name such as 'width' or its full measurement command."""
    for task in Task:
        if command in (task.name.lower(), task.value):
            return task
    raise ValueError("Unknown demo task. Choose width, diameter or distance.")
