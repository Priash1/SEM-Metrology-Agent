"""Coordinate acquisition, analysis, validation and reporting for offline tasks."""

from dataclasses import dataclass
from math import hypot
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from config.settings import ROOT
from src.agent.planner import select_algorithm
from src.agent.task_parser import Task, parse_task
from src.detection import Detection, detect
from src.measurement import Measurement
from src.measurement.calibration import meters_to_nm, meters_to_um, pixels_to_meters
from src.microscope.image_acquisition import Frame, ImageSource
from src.preprocessing import focus_score, preprocess
from src.utils.storage import run_id, save_frame, save_png, save_result
from src.utils.visualization import save_visualization


@dataclass(frozen=True)
class Analysis:
    """Intermediate results for inspection, evaluation and plotting."""

    focus: float
    processed: NDArray[np.uint8]
    detection: Detection
    measurement: Measurement | None
    error: str | None = None


def analyze_frame(frame: Frame, task: Task) -> Analysis:
    """Analyze the observed pixels without needing a renderer or reference answer."""
    focus = focus_score(frame.image)
    processed = preprocess(frame.image)
    detection = detect(processed)
    try:
        measurement = select_algorithm(task)(detection.objects)
        # Measurement already requires finite, positive geometry.
        if measurement.pixels > hypot(*frame.image.shape):
            raise ValueError("The measured length exceeds the frame diagonal.")
    except ValueError as exc:
        return Analysis(focus, processed, detection, None, str(exc))
    return Analysis(focus, processed, detection, measurement)


def run_mock(command: str, source: ImageSource, *, root: Path = ROOT) -> dict[str, Any]:
    """Run one demo task and keep a diagnostic figure even when no target is found."""
    task = parse_task(command)
    name = run_id(task.name.lower())
    frame = source.acquire()
    analysis = analyze_frame(frame, task)
    pixels = analysis.measurement.pixels if analysis.measurement else None
    meters = (
        pixels_to_meters(pixels, frame.pixel_size_m) if pixels is not None else None
    )
    figure = Path("outputs") / "images" / f"{name}.png"
    record = {
        "task": task.value,
        "measurement_pixels": pixels,
        "pixel_size_m": frame.pixel_size_m,
        "measurement_m": meters,
        "measurement_nm": meters_to_nm(meters) if meters is not None else None,
        "measurement_um": meters_to_um(meters) if meters is not None else None,
        "status": "success" if analysis.measurement else "failure",
        "mode": "mock",
        "error": analysis.error,
        "focus_laplacian_variance": analysis.focus,
        "run_id": name,
        "visualization": figure.as_posix(),
    }
    save_frame(root / "data" / "synthetic" / f"{name}.png", frame)
    save_png(root / "data" / "processed" / f"{name}.png", analysis.processed)
    save_visualization(
        root / figure,
        original=frame.image,
        processed=analysis.processed,
        detection=analysis.detection,
        measurement=analysis.measurement,
        pixel_size_m=frame.pixel_size_m,
        task=task.value,
        focus=analysis.focus,
        error=analysis.error,
    )
    save_result(root, name, record)
    return record
