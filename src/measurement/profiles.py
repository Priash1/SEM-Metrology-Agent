"""Rectify periodic structure and localize both edges of bright bands."""

from collections.abc import Iterator
from math import ceil, cos, hypot, radians, sin

import cv2
import numpy as np
from numpy.typing import NDArray
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks

Box = tuple[int, int, int, int]
Edges = list[tuple[float, float]]


def normal_strips(
    image: NDArray, box: Box, angle_deg: float
) -> Iterator[tuple[list[float], list[float], NDArray]]:
    """Yield disjoint strips normal to the bars and their image-space centrelines.

    Rows are unit steps across the pattern. Columns lie along its long axis.
    Use only the common valid row range, without padded or extrapolated pixels.
    """
    x, y, w, h = box
    theta = radians(angle_deg)
    along = np.array([cos(theta), sin(theta)])
    normal = np.array([-along[1], along[0]])
    center = np.array([x + (w - 1) / 2, y + (h - 1) / 2])
    span = min((w - 1) / max(abs(along[0]), 1e-8), (h - 1) / max(abs(along[1]), 1e-8))
    # Stay away from finger ends and neighbouring structures at the ROI sides.
    count = int(0.78 * span)
    if count < 15:
        raise ValueError("ROI has too little support along the bars for five strips.")
    offsets = np.arange(count) - (count - 1) / 2
    radius = ceil(hypot(w, h) / 2)
    rows = np.arange(-radius, radius + 1)
    native = image.astype(np.float32, copy=False)
    for columns in np.array_split(offsets, 5):
        grid = (center + rows[:, None, None] * normal
                + columns[None, :, None] * along)
        inside = ((grid >= [x, y]) & (grid <= [x + w - 1, y + h - 1])).all(axis=(1, 2))
        if not inside.any():
            continue
        coords = grid[inside].astype(np.float32)
        strip = cv2.remap(native, coords, None, cv2.INTER_LINEAR)
        start, end = center + columns.mean() * along + rows[inside][[0, -1], None] * normal
        yield start.tolist(), end.tolist(), strip


def _crossing(values: NDArray, low: int, high: int, fraction: float) -> float | None:
    """Interpolate a crossing walking from a trough to a crest in either direction."""
    step = 1 if high > low else -1
    level = values[low] + fraction * (values[high] - values[low])
    if values[high] <= values[low]:
        return None
    for i in range(low, high, step):
        slope = values[i + step] - values[i]
        if values[i] <= level <= values[i + step] and slope > 0:
            return float(i + step * (level - values[i]) / slope)
    return None


def _gradient_peak(derivative: NDArray, low: int, high: int, sign: int) -> float | None:
    """Fit a parabola about the signed derivative maximum for a subpixel peak."""
    peak = low + int(np.argmax(sign * derivative[low : high + 1]))
    if peak == 0 or peak == len(derivative) - 1:
        return None
    a, b, c = sign * derivative[peak - 1 : peak + 2]
    curvature = a - 2 * b + c
    if b <= 0 or curvature >= 0 or b < max(a, c):
        return None
    return float(peak + 0.5 * (a - c) / curvature)


def profile_edges(values: NDArray, period: float) -> tuple[Edges, Edges, list[float]]:
    """Locate local half-height crossings and independently fit gradient extrema.

    Coarse smoothing groups each crest with neighbouring troughs. Finer smoothing
    retains the edge shape. The 10–90% transition width tracks unresolved blur.
    """
    raw = np.asarray(values, dtype=float)
    fine = gaussian_filter1d(raw, 0.8, mode="nearest")
    coarse = gaussian_filter1d(raw, max(1.0, period * 0.075), mode="nearest")
    derivative = gaussian_filter1d(raw, np.clip(period * 0.04, 1, 2), order=1)
    contrast = float(np.percentile(coarse, 90) - np.percentile(coarse, 10))
    if contrast <= 0:
        return [], [], []
    peaks, _ = find_peaks(coarse, prominence=0.4 * contrast, distance=max(1, 0.65 * period))
    intensity, gradient, transitions = [], [], []
    for peak in peaks:
        # The adjacent minima must be found in this cycle, not at another band.
        radius = int(0.82 * period)
        first, last = max(0, peak - radius), min(len(raw), peak + radius + 1)
        left = first + int(np.argmin(coarse[first : peak + 1]))
        right = peak + int(np.argmin(coarse[peak:last]))
        if min(peak - left, right - peak) < 0.17 * period:
            continue
        if min(fine[peak] - fine[left], fine[peak] - fine[right]) < 0.45 * contrast:
            continue
        a, b = (_crossing(fine, t, peak, 0.5) for t in (left, right))
        if a is None or b is None or a < 1 or b > len(raw) - 2:
            continue
        intensity.append((a, b))
        for trough in (left, right):
            p10 = _crossing(fine, trough, peak, 0.10)
            p90 = _crossing(fine, trough, peak, 0.90)
            if p10 is not None and p90 is not None:
                transitions.append(abs(p90 - p10))
        u = _gradient_peak(derivative, left, peak, 1)
        v = _gradient_peak(derivative, peak, right, -1)
        if u is not None and v is not None and u < v:
            gradient.append((u, v))
    return intensity, gradient, transitions


def contour_edges(strip: NDArray) -> Edges:
    """Use 2-D Otsu foreground contours, independent of the 1-D peak detector."""
    # Smooth much more along a finger than across its edges.
    view = cv2.GaussianBlur(strip.astype(np.float32), (0, 0), sigmaX=3.0, sigmaY=0.85)
    low, high = np.percentile(view, (1, 99))
    if high <= low:
        return []
    scaled = np.clip((view - low) * 255 / (high - low), 0, 255).astype(np.uint8)
    _, mask = cv2.threshold(scaled, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    edges = []
    for contour in contours:
        _, top, width, height = cv2.boundingRect(contour)
        if width < 0.65 * strip.shape[1] or top == 0 or top + height >= len(strip):
            continue
        # The contour runs through boundary pixel centres, hence the half-pixel correction.
        xs, ys = contour[:, 0].T
        minima = np.full(strip.shape[1], np.inf)
        maxima = np.full(strip.shape[1], -np.inf)
        np.minimum.at(minima, xs, ys)
        np.maximum.at(maxima, xs, ys)
        valid = np.isfinite(minima)
        edges.append((float(np.median(minima[valid]) - 0.5),
                      float(np.median(maxima[valid]) + 0.5)))
    return sorted(edges)
