"""Repeat periodic metrology on controlled perturbations of one acquired frame.

The unmodified ROI is the reference for each method, not ground truth. All
deltas are signed. Detector failures remain in the table with null estimates.
"""

from collections.abc import Iterator
from dataclasses import dataclass
from math import ceil, floor, isfinite
from numbers import Integral

import cv2
import numpy as np

from src.measurement.calibration import pixels_to_meters
from src.preprocessing.contrast import validate_image

ROI = tuple[int, int, int, int]  # x, y, width, height in the current image
METHODS = ("intensity", "gradient", "contour", "consensus")
METRICS = ("width", "gap", "pitch")


@dataclass(frozen=True)
class _Case:
    """One intervention, with its own image geometry and calibration."""

    perturbation: str
    setting: float
    unit: str
    image: np.ndarray
    roi: ROI
    pixel_size_m: float

    @property
    def name(self) -> str:
        if self.perturbation == "baseline":
            return "baseline"
        return f"{self.perturbation}_{self.setting:g}"


def _inset(roi: ROI, fraction: float) -> ROI:
    """Keep the original centre, rounding margins inward on both sides."""
    x, y, w, h = roi
    dx, dy = ceil(w * (1 - fraction) / 2), ceil(h * (1 - fraction) / 2)
    return x + dx, y + dy, w - 2 * dx, h - 2 * dy


def _cases(image: np.ndarray, pitch: float, roi: ROI) -> Iterator[_Case]:
    """Vary one factor at a time and keep all sampled pixels within the target."""
    yield _Case("baseline", 1.0, "original", image, roi, pitch)
    x, y, w, h = roi
    data = image.astype(np.float32)
    low, middle, high = np.percentile(data[y : y + h, x : x + w], (5, 50, 95))

    def native(values: np.ndarray) -> np.ndarray:
        # Round and saturate before the unsigned cast to prevent wrap-around.
        return np.clip(np.rint(values), 0, np.iinfo(image.dtype).max).astype(image.dtype)

    # The same realization isolates the effect of increasing the noise amplitude.
    noise = np.random.default_rng(2026).standard_normal(image.shape, dtype=np.float32)
    for level in (0.08, 0.20):
        noisy = data + noise * float(level * (high - low))
        yield _Case("noise", level, "sigma / ROI (p95 - p05)", native(noisy), roi, pitch)
    for sigma in (0.8, 2.0):
        blurred = cv2.GaussianBlur(data, (0, 0), sigmaX=sigma)
        yield _Case("blur", sigma, "sigma_px", native(blurred), roi, pitch)
    for factor in (0.65, 1.35):
        adjusted = float(middle) + (data - float(middle)) * factor
        yield _Case("contrast", factor, "gain about ROI median", native(adjusted), roi, pitch)

    centre = (x + (w - 1) / 2, y + (h - 1) / 2)
    for degrees in (-8.0, 8.0):
        matrix = cv2.getRotationMatrix2D(centre, degrees, 1.0)
        rotated = cv2.warpAffine(data, matrix, (image.shape[1], image.shape[0]))
        # A rotated rectangle's bounding box would admit neighbouring structures.
        # Inscribe a smaller, concentric ROI whose inverse map stays in the target.
        size = np.array([w, h])
        retained = float(np.min(size / (np.abs(matrix[:, :2]) @ size)))
        yield _Case("rotation", degrees, "degrees", native(rotated), _inset(roi, retained), pitch)

    for scale, divisor in ((0.75, 4), (0.5, 2)):
        # Pad only outside the field so odd dimensions cannot induce unequal x/y
        # scales. Round ROI edges inward to exclude any padded area from analysis.
        rows, cols = image.shape
        padded = cv2.copyMakeBorder(
            data, 0, -rows % divisor, 0, -cols % divisor, cv2.BORDER_REPLICATE
        )
        small = cv2.resize(padded, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        left, top = ceil(x * scale), ceil(y * scale)
        right, bottom = floor((x + w) * scale), floor((y + h) * scale)
        scaled_roi = left, top, right - left, bottom - top
        yield _Case("resolution", scale, "linear scale", native(small), scaled_roi, pitch / scale)

    for retained in (0.90, 0.75):
        yield _Case("roi", retained, "retained side fraction", image, _inset(roi, retained), pitch)


def _analyze(image: np.ndarray, roi: ROI) -> dict:
    """Re-estimate profile orientation and dimensions anew for every case."""
    from src.measurement.periodic import analyze_periodic

    return analyze_periodic(image, roi=roi)


def _estimates(case: _Case, *, baseline: dict | None = None, polarity: str = "bright") -> Iterator[tuple[str, str, float | None, str, str | None]]:
    """Separate individual method diagnostics from validated measurements."""
    try:
        if case.name == "baseline" and baseline is not None:
            result = baseline
        elif polarity == "dark":
            from src.measurement.periodic import analyze_periodic

            result = analyze_periodic(case.image, roi=case.roi, polarity=polarity)
        else:
            result = _analyze(case.image, case.roi)
    except ValueError as exc:
        for method in METHODS:
            for metric in METRICS:
                yield method, metric, None, "rejected", str(exc) or "No periodic profile."
        return

    for method in METHODS:
        consensus = method == "consensus"
        values = result["measurements"] if consensus else result["methods"][method]
        for metric in METRICS:
            value = values[metric]
            if value is not None and isfinite(value) and value > 0:
                yield method, metric, float(value), "accepted" if consensus else "diagnostic", None
            elif consensus:
                reason = result["reasons"][metric] or "No valid consensus measurement."
                yield method, metric, None, "rejected", reason
            else:
                yield method, metric, None, "unavailable", "No valid method estimate."


def evaluate_sensitivity(
    image: np.ndarray, pixel_size_m: float, roi: tuple[int, int, int, int],
    *, reference: dict | None = None, polarity: str = "bright"
) -> list[dict]:
    """Return one flat record per case, method and metric, ready for JSON or CSV.

    Each physical estimate uses the sampling pitch of its own transformed frame.
    Deltas compare like methods and metrics with their own unperturbed estimate.
    A missing estimate on either side leaves the change undefined.
    """
    validate_image(image)
    pitch = pixels_to_meters(1, pixel_size_m)
    if len(roi) != 4 or any(isinstance(v, bool) or not isinstance(v, Integral) for v in roi):
        raise ValueError("ROI must contain four integer values (x, y, width, height).")
    x, y, w, h = map(int, roi)
    if x < 0 or y < 0 or w < 4 or h < 4 or x + w > image.shape[1] or y + h > image.shape[0]:
        raise ValueError("Sensitivity requires an in-frame ROI at least 4 × 4 pixels in size.")

    references: dict[tuple[str, str], float | None] = {}
    rows = []
    for case in _cases(image, pitch, (x, y, w, h)):
        for method, metric, pixels, status, reason in _estimates(case, baseline=reference, polarity=polarity):
            metres = pixels_to_meters(pixels, case.pixel_size_m) if pixels is not None else None
            if case.name == "baseline":
                references[method, metric] = metres
            baseline = references[method, metric]
            delta = metres - baseline if metres is not None and baseline is not None else None
            if metres is not None and baseline is None:
                reason = "No unperturbed reference for this method and metric."
            rows.append(
                {
                    "case": case.name,
                    "perturbation": case.perturbation,
                    "setting": case.setting,
                    "unit": case.unit,
                    "roi_x": case.roi[0],
                    "roi_y": case.roi[1],
                    "roi_width": case.roi[2],
                    "roi_height": case.roi[3],
                    "pixel_size_m": case.pixel_size_m,
                    "method": method,
                    "metric": metric,
                    "value_px": pixels,
                    "value_m": metres,
                    "baseline_m": baseline,
                    "delta_m": delta,
                    "delta_pct": 100 * delta / baseline if delta is not None else None,
                    "status": status,
                    "reason": reason,
                }
            )
    return rows
