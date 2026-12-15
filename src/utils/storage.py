"""Save lossless frames, matching readouts and machine-readable results."""

import csv
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
from numpy.typing import NDArray

from src.microscope.image_acquisition import Frame


def run_id(label: str) -> str:
    """Use one UTC timestamp to associate artifacts without replacing earlier runs."""
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    return f"{label}_{stamp}"


def save_png(path: Path, image: NDArray) -> None:
    """Encode losslessly, including uint16 SEM data, on Unicode file paths."""
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, encoded = cv2.imencode(".png", image)
    if not ok:
        raise OSError("Could not encode the SEM image.")
    path.write_bytes(encoded.tobytes())


def save_frame(path: Path, frame: Frame) -> None:
    """Keep the original pixels and their matching instrument readouts together."""
    metadata = json.dumps(dict(frame.readouts), indent=2, allow_nan=False)
    # Write calibration first so a sidecar error cannot leave an uncalibrated image.
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.with_suffix(".json").open("x", encoding="utf-8") as file:
        file.write(metadata + "\n")
    save_png(path, frame.image)


def save_result(root: Path, name: str, record: dict[str, Any]) -> None:
    """Write the same fields as a JSON object and one CSV row."""
    directory = root / "outputs" / "measurements"
    directory.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(record, indent=2, allow_nan=False)
    (directory / f"{name}.json").write_text(payload + "\n", encoding="utf-8")
    with (directory / f"{name}.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(record))
        writer.writeheader()
        writer.writerow(record)
