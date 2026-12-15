"""Read a native, calibrated image pair without constructing a live client."""

import json
from math import isclose, isfinite
from pathlib import Path

import cv2
import numpy as np

from src.microscope.image_acquisition import Frame


def load_saved_frame(image_path: Path, readouts_path: Path | None = None) -> Frame:
    """Load a grayscale PNG and its same-stem JSON sidecar, both unchanged."""
    sidecar = readouts_path or image_path.with_suffix(".json")
    if image_path.suffix.lower() != ".png" or sidecar.suffix.lower() != ".json":
        raise ValueError("Provide a PNG image and JSON readouts.")
    if image_path.stem != sidecar.stem:
        raise ValueError("Image and readouts must have the same filename stem.")
    if not image_path.is_file() or not sidecar.is_file():
        raise ValueError("Could not find the saved PNG and its matching JSON readouts.")
    try:
        readouts = json.loads(sidecar.read_text(encoding="utf-8-sig"))
    except (UnicodeError, json.JSONDecodeError):
        raise ValueError("The readouts are not valid UTF-8 JSON.") from None
    data = image_path.read_bytes()
    if not data.startswith(b"\x89PNG\r\n\x1a\n"):
        raise ValueError("The image must be a PNG file.")
    image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_UNCHANGED)
    frame = Frame(image, readouts)
    height, width = frame.image.shape
    for name, actual in (("width", width), ("height", height)):
        if name in readouts and readouts[name] != actual:
            raise ValueError(f"Image {name} and readouts disagree.")
    # HFW is a consistency check only. Never infer a missing pitch from it.
    if "hfw" in readouts:
        hfw = readouts["hfw"]
        if (
            isinstance(hfw, bool)
            or not isinstance(hfw, (int, float))
            or not isfinite(hfw)
            or not isclose(hfw, width * frame.pixel_size_m, rel_tol=0.001)
        ):
            raise ValueError("HFW disagrees with image width times pixel pitch.")
    return frame
