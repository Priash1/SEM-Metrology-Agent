"""Image-based focus and astigmatism optimisation using manual controls only.

No automatic instrument procedure (autoFocus, autoStig, ...) is used: these
are locked in scored runs and are not on the safety allowlist.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

import cv2
import numpy as np

from src.microscope.image_acquisition import Frame
from src.microscope.session import ManagedSession, acquire_frame


def sharpness(image: np.ndarray, roi: tuple[int, int, int, int] | None = None) -> float:
    """Contrast-normalised gradient energy (dimensionless, higher is sharper).

    A 3x3 median suppresses single-row scan streaks; normalising by the
    variance makes the score insensitive to brightness and contrast settings.
    """
    data = image.astype(np.float32)
    if roi is not None:
        x, y, w, h = roi
        data = data[y:y + h, x:x + w]
    data = cv2.medianBlur(data, 3)
    data = cv2.GaussianBlur(data, (0, 0), 1.0)
    gx = cv2.Sobel(data, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(data, cv2.CV_32F, 0, 1, ksize=3)
    var = float(data.var())
    if var <= 0:
        return 0.0
    return float(np.mean(gx * gx + gy * gy) / var)


def parse_dof_m(readouts: dict[str, Any]) -> float | None:
    """Read the depth of field from the lens panel text, if the instrument shows it."""
    text = str((readouts.get("panel") or {}).get("lensMeta", ""))
    match = re.search(r"DoF\s*[≈~=]\s*([\d.]+)\s*(nm|µm|um|mm)", text)
    if not match:
        return None
    scale = {"nm": 1e-9, "µm": 1e-6, "um": 1e-6, "mm": 1e-3}[match[2]]
    return float(match[1]) * scale


def _vertex(xs: np.ndarray, ys: np.ndarray) -> float | None:
    """Parabola vertex of log-score near the maximum (Gaussian peak model)."""
    order = np.argsort(xs)
    xs, ys = xs[order], np.log(np.maximum(ys[order], 1e-12))
    best = int(np.argmax(ys))
    lo, hi = max(0, best - 2), min(len(xs), best + 3)
    if hi - lo < 3:
        return None
    a, b, _ = np.polyfit(xs[lo:hi], ys[lo:hi], 2)
    if a >= 0:
        return None
    vertex = -b / (2 * a)
    return float(np.clip(vertex, xs[lo], xs[hi - 1]))


@dataclass
class SweepResult:
    control: str
    best: float
    history: list[dict[str, float]] = field(default_factory=list)
    fitted: bool = False
    score: float = 0.0


def sweep(
    session: ManagedSession, control: str, center: float, step: float, n: int = 7,
    roi: tuple[int, int, int, int] | None = None, max_extend: int = 2,
    lo: float | None = None, hi: float | None = None, label: str = "",
) -> SweepResult:
    """Evaluate ``control`` on a grid, extend if the peak is at an edge, fit, set."""
    spec = session.controls().get(control, {})
    lo = spec.get("min", -np.inf) if lo is None else lo
    hi = spec.get("max", np.inf) if hi is None else hi
    tried: dict[float, float] = {}
    history: list[dict[str, float]] = []

    def measure(value: float) -> float:
        value = float(np.clip(value, lo, hi))
        key = round(value, 12)
        if key in tried:
            return tried[key]
        session.set(**{control: value})
        frame = acquire_frame(session)
        score = sharpness(frame.image, roi)
        tried[key] = score
        history.append({control: value, "score": score, "stage": label})
        return score

    offsets = np.arange(n) - n // 2
    for v in center + step * offsets:
        measure(v)
    for _ in range(max_extend):
        xs = np.array(sorted(tried))
        best = xs[int(np.argmax([tried[x] for x in xs]))]
        if best == xs[0] and xs[0] > lo:
            for v in best - step * np.arange(1, 4):
                measure(v)
        elif best == xs[-1] and xs[-1] < hi:
            for v in best + step * np.arange(1, 4):
                measure(v)
        else:
            break
    xs = np.array(sorted(tried))
    ys = np.array([tried[x] for x in xs])
    vertex = _vertex(xs, ys)
    best = vertex if vertex is not None else float(xs[int(np.argmax(ys))])
    session.set(**{control: best})
    return SweepResult(control, best, history, vertex is not None, float(ys.max()))


def optimize_focus(
    session: ManagedSession, readouts: dict[str, Any], *, coarse: bool,
    roi: tuple[int, int, int, int] | None = None,
) -> SweepResult:
    """Focus sweep scaled by the depth of field at the current magnification."""
    dof = parse_dof_m(readouts)
    if dof is None:  # Fall back to a fraction of the field width.
        dof = 0.25 * float(readouts.get("hfw", 1e-4))
    center = float(readouts.get("focus", 0.01))
    if coarse:
        # Prior: the specimen working distance readout, if present.
        wd = (readouts.get("stage") or {}).get("wd")
        if isinstance(wd, (int, float)) and wd > 0:
            center = float(wd)
        step, n = float(np.clip(dof, 5e-6, 300e-6)), 7
    else:
        step, n = float(np.clip(dof / 2, 1e-6, 100e-6)), 5
    return sweep(session, "focus", center, step, n=n, roi=roi, label="coarse" if coarse else "fine")


def optimize_stigmation(
    session: ManagedSession, roi: tuple[int, int, int, int] | None = None, min_gain: float = 0.01,
) -> list[dict[str, Any]]:
    """Coordinate search on stigX/stigY, skipped per axis when not needed."""
    results = []
    controls = session.controls()
    for axis in ("stigX", "stigY"):
        spec = controls.get(axis)
        if spec is None:
            results.append({"axis": axis, "skipped": "not offered by the instrument"})
            continue
        lo, hi = spec.get("min", -1.0), spec.get("max", 1.0)
        delta = 0.08 * (hi - lo) / 2
        current = float(session.state()["controls"].get(axis, 0.0))
        probe = sweep(session, axis, current, delta, n=3, roi=roi, max_extend=3, label=axis)
        base = min(probe.history, key=lambda h: abs(h[axis] - current))["score"]
        gain = probe.score / max(base, 1e-12) - 1
        if gain < min_gain and abs(probe.best - current) <= delta / 2:
            session.set(**{axis: current})
            results.append({"axis": axis, "skipped": "no significant gain", "gain": gain,
                            "history": probe.history})
            continue
        fine = sweep(session, axis, probe.best, delta / 2, n=5, roi=roi, max_extend=1, label=axis)
        results.append({"axis": axis, "best": fine.best, "gain": fine.score / max(base, 1e-12) - 1,
                        "history": probe.history + fine.history})
    return results


def stage_delta(frame: Frame, u: float, v: float, signs: tuple[int, int]) -> tuple[float, float]:
    """Stage move (m) that brings image point (u, v) to the frame centre."""
    h, w = frame.image.shape
    p = frame.pixel_size_m
    return signs[0] * (u - (w - 1) / 2) * p, signs[1] * (v - (h - 1) / 2) * p
