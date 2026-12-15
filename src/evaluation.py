"""Evaluate the offline agent against drawing geometry, outside the agent itself."""

from collections.abc import Iterable
from math import dist

import pandas as pd

from config.settings import ROOT
from src.agent.controller import analyze_frame
from src.agent.task_parser import Task
from src.measurement.calibration import pixels_to_meters
from src.microscope.mock_sem import MockSEM, make_specimen
from src.utils.storage import run_id


def reference_pixels(seed: int) -> dict[Task, float]:
    """Compute ideal dimensions analytically, without segmenting the rendered pixels."""
    specimen = make_specimen(seed)
    first, second, *_ = sorted(specimen.pillars, key=lambda p: p[2], reverse=True)
    return {
        Task.WIDTH: float(max(width for _, _, width, _ in specimen.electrodes)),
        Task.DIAMETER: float(2 * first[2]),
        Task.DISTANCE: dist(first[:2], second[:2]),
    }


def evaluate(seeds: Iterable[int]) -> pd.DataFrame:
    """Compare every demo measurement with its reference and retain failed cases."""
    rows = []
    for seed in seeds:
        frame = MockSEM(seed=seed).acquire()
        for task, expected in reference_pixels(seed).items():
            analysis = analyze_frame(frame, task)
            measured = analysis.measurement.pixels if analysis.measurement else None
            error = abs(measured - expected) if measured is not None else None
            rows.append(
                {
                    "seed": seed,
                    "task": task.value,
                    "status": "success" if measured is not None else "failure",
                    "error": analysis.error,
                    "reference_pixels": expected,
                    "measurement_pixels": measured,
                    "absolute_error_pixels": error,
                    "absolute_error_m": pixels_to_meters(error, frame.pixel_size_m)
                    if error is not None
                    else None,
                    "relative_error_pct": 100 * error / expected
                    if error is not None
                    else None,
                }
            )
    return pd.DataFrame(rows)


def main() -> int:
    """Run a repeatable 50-specimen benchmark and write each individual error."""
    results = evaluate(range(50))
    path = ROOT / "outputs" / "measurements" / f"{run_id('evaluation')}.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(path, index=False)
    summary = results.groupby("task").agg(
        trials=("status", "size"),
        successes=("measurement_pixels", "count"),
        mean_abs_px=("absolute_error_pixels", "mean"),
        max_abs_px=("absolute_error_pixels", "max"),
        max_error_pct=("relative_error_pct", "max"),
    )
    print(summary.to_string())
    print(f"Saved {path.relative_to(ROOT)}")
    return int(results["status"].ne("success").any())


if __name__ == "__main__":
    raise SystemExit(main())
