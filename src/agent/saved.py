"""Offline saved-image workflow, including an audit trail of rejected estimates."""

import csv
import json
from pathlib import Path
from typing import Any

from config.settings import ROOT
from src.detection.periodic_roi import Box
from src.measurement.calibration import pixels_to_meters
from src.measurement.periodic import METHODS, METRICS, analyze_periodic
from src.microscope.saved_frame import load_saved_frame
from src.periodic_sensitivity import evaluate_sensitivity
from src.utils.periodic_plots import save_periodic_plots
from src.utils.storage import run_id


def _write_rows(path: Path, rows: list[dict], columns: list[str] | None = None) -> None:
    """Persist rows with explicit headers even when no edge could be located."""
    with path.open("x", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=columns or list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _edge_rows(profiles: list[dict], pixel: float) -> list[dict]:
    """Translate each profile-local candidate position to native image coordinates."""
    rows = []
    for index, profile in enumerate(profiles, 1):
        x, y = profile["start"]
        x2, y2 = profile["end"]
        length = len(profile["values"]) - 1
        for method, pairs in profile["edges"].items():
            for band, pair in enumerate(pairs, 1):
                for edge, location in zip(("entry", "exit"), pair):
                    rows.append({
                        "profile": index, "method": method, "band": band, "edge": edge,
                        "offset_px": location, "offset_m": pixels_to_meters(location, pixel),
                        "x_px": x + (x2-x) * location / length,
                        "y_px": y + (y2-y) * location / length,
                    })
    return rows


def _rejected(reason: str) -> dict:
    """Represent a failed structure search without synthetic edges or lengths."""
    return {
        "regions": [], "profiles": [], "measurements": dict.fromkeys(METRICS),
        "reasons": dict.fromkeys(METRICS, reason),
        "methods": {m: dict.fromkeys(METRICS) for m in METHODS},
        "repeatability": {k: {} for k in METRICS}, "quality": {},
    }


def run_saved(
    image: Path,
    readouts: Path | None = None,
    *,
    root: Path = ROOT,
    roi: Box | None = None,
    polarity: str = "bright",
    sensitivity: bool = False,
) -> dict[str, Any]:
    """Measure one local frame. Never import or construct an instrument client."""
    frame = load_saved_frame(image, readouts)
    pixel = frame.pixel_size_m
    try:
        analysis = analyze_periodic(frame.image, roi, polarity=polarity)
    except ValueError as exc:
        analysis = _rejected(str(exc))
    name = run_id("saved")
    relative = Path("outputs") / "analysis" / name
    directory = root / relative
    directory.mkdir(parents=True, exist_ok=False)
    save_periodic_plots(directory, frame.image, pixel, analysis)
    metrics = {}
    for key in METRICS:
        px = analysis["measurements"][key]
        spread = analysis["repeatability"][key]
        sd = spread.get("sample_sd_px")
        metrics[key] = {
            "status": "accepted" if px is not None else "rejected",
            "value_px": px,
            "value_m": pixels_to_meters(px, pixel) if px is not None else None,
            "reason": analysis["reasons"][key],
            "strips": spread.get("strip_count", 0),
            "diagnostic_strip_sd_m": pixels_to_meters(sd, pixel) if sd is not None else None,
            **{f"diagnostic_{m}_px": analysis["methods"][m][key] for m in METHODS},
        }
    accepted = sum(row["status"] == "accepted" for row in metrics.values())
    status = "success" if accepted == len(metrics) else "partial" if accepted else "failure"
    selected = analysis["regions"][0] if analysis["regions"] else None
    summary = {
        "mode": "saved", "run_id": name, "status": status, "directory": relative.as_posix(),
        "pixel_size_m": pixel, "roi_mode": "manual" if roi is not None else "automatic",
        "selected_roi": selected, "polarity": polarity, "metrics": metrics,
        "accuracy_validated": False,
    }
    _write_rows(directory / "measurements.csv", [
        {"metric": k, "pixel_size_m": pixel, **row} for k, row in metrics.items()
    ])
    edges = _edge_rows(analysis["profiles"], pixel)
    _write_rows(directory / "edges.csv", edges,
                ["profile", "method", "band", "edge", "offset_px", "offset_m", "x_px", "y_px"])
    tests = []
    if sensitivity and selected:
        tests = evaluate_sensitivity(frame.image, pixel, selected["box"],
                                     reference=analysis, polarity=polarity)
        _write_rows(directory / "sensitivity.csv", tests)
    summary["sensitivity_cases"] = len({r["case"] for r in tests})
    report = {
        **summary,
        "image": image.name, "readouts": (readouts or image.with_suffix(".json")).name,
        "image_shape_yx": list(frame.image.shape), "dtype": str(frame.image.dtype),
        "hfw_m": frame.readouts.get("hfw"), "requested_roi": roi,
        "regions": analysis["regions"], "quality": analysis["quality"],
        "profiles": analysis["profiles"], "diagnostic_repeatability": analysis["repeatability"],
        "sensitivity": tests,
        "interpretation": [
            "Pitch is the apparent centre spacing of adjacent visible bands.",
            "Only accepted value_m fields are results. Method estimates and edges are diagnostic.",
            "Strip spread within one frame does not establish independent scan repeatability or uncertainty.",
            "The 2% accuracy requirement cannot be verified without a suitable reference.",
        ],
    }
    (directory / "report.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    return summary
