"""Find bright or dark line gratings using spatially localized Fourier peaks.

The spectrum supplies a candidate pitch and orientation. A second check asks
whether that oscillation persists over several periods in the image itself.
Neither stage needs calibration, ground truth or instrument-specific metadata.
"""

from dataclasses import dataclass
from math import atan2, ceil, cos, degrees, hypot, radians, sin, sqrt
from numbers import Integral

import cv2
import numpy as np
from scipy.fft import fft2

Box = tuple[int, int, int, int]


@dataclass(frozen=True)
class Region:
    """Image-space candidate with an (x, y, width, height) box.

    The angle follows the bars, clockwise from +x in image coordinates,
    modulo 180 degrees. The period is the coarse spacing perpendicular to
    them. Score is normalized peak power times the square root of the number
    of cycles across the window. It ranks candidates and is not a probability.
    """

    box: Box
    angle_deg: float
    period_px: float
    score: float


def _smooth(image: np.ndarray, sigma: float) -> np.ndarray:
    """Approximate broad Gaussian smoothing with two constant-cost box means."""
    side = 2 * round(sigma * sqrt(6) / 2) + 1
    kernel = (side, side)
    return cv2.blur(cv2.blur(image, kernel), kernel)


def _offset(left: float, peak: float, right: float) -> float:
    """Interpolate a Hann-windowed spectral peak between adjacent FFT bins."""
    a, b, c = np.log(np.maximum([left, peak, right], 1e-20))
    curvature = a - 2 * b + c
    if curvature >= -1e-8:
        return 0.0
    return float(np.clip(0.5 * (a - c) / curvature, -0.5, 0.5))


def _estimate(signal: np.ndarray, box: Box, window: np.ndarray) -> Region | None:
    """Find a dominant non-DC spatial frequency and convert its normal to a tangent."""
    x, y, w, h = box
    patch = signal[y : y + h, x : x + w]
    area = float(window.sum())
    centered = patch - np.sum(patch * window) / area
    variance = float(np.sum(centered**2 * window)) / area
    if variance < 1e-8:
        return None

    amplitude = np.abs(fft2(centered * window))
    # Ignore slow shading and structures spanning only one or two cycles.
    # Negative indices address the wrapped negative-frequency bins.
    low_y, low_x = np.mgrid[-3:4, -3:4]
    low = low_x**2 + low_y**2 < 16
    amplitude[low_y[low], low_x[low]] = 0
    v, u = np.unravel_index(amplitude.argmax(), amplitude.shape)
    peak = float(amplitude[v, u])
    power = 2 * (peak / area) ** 2 / variance
    if power < 0.15:
        return None

    dx = _offset(amplitude[v, u - 1], peak, amplitude[v, (u + 1) % w])
    dy = _offset(amplitude[v - 1, u], peak, amplitude[(v + 1) % h, u])
    fx = (u if u <= w / 2 else u - w) + dx
    fy = (v if v <= h / 2 else v - h) + dy
    cycles = hypot(fx, fy)
    fx, fy = fx / w, fy / h
    period = 1 / hypot(fx, fy)
    if period < 4:
        return None
    angle = (degrees(atan2(-fx, fy)) + 90) % 180 - 90
    return Region(box, angle, period, power * sqrt(cycles))


def _window(w: int, h: int) -> np.ndarray:
    """Taper a tile's edges to avoid spurious peaks from the crop boundary."""
    return np.outer(np.hanning(h), np.hanning(w)).astype(np.float32)


def _scan(image: np.ndarray) -> list[Region]:
    """Use overlapping windows at several scales so the pattern need not fill the frame."""
    height, width = image.shape
    candidates = []
    for fraction in (0.25, 0.375, 0.5, 0.75, 1.0):
        size = round(min(height, width) * fraction)
        if size < 40:
            continue
        window = _window(size, size)
        signal = image - _smooth(image, 0.045 * size)
        xs = np.linspace(0, width - size, 1 + ceil(3 * (width - size) / size), dtype=int)
        ys = np.linspace(0, height - size, 1 + ceil(3 * (height - size) / size), dtype=int)
        for y in ys:
            for x in xs:
                region = _estimate(signal, (int(x), int(y), size, size), window)
                if region:
                    candidates.append(region)
    return sorted(candidates, key=lambda r: r.score, reverse=True)


def _support(image: np.ndarray, seed: Region) -> Box | None:
    """Locate the connected, phase-consistent part of the predicted grating.

    Multiplying by the predicted wave and averaging over a period makes
    matching stripes bright. An isolated step may have a Fourier peak, but
    cannot sustain this response across four perpendicular repeats.
    """
    x, y, w, h = seed.box
    pitch = seed.period_px
    theta = radians(seed.angle_deg)
    yy, xx = np.ogrid[: image.shape[0], : image.shape[1]]
    normal = (yy * np.cos(theta) - xx * np.sin(theta)).astype(np.float32)
    phase = normal * (2 * np.pi / pitch)
    signal = image - _smooth(image, 0.35 * pitch)
    tile = np.s_[y : y + h, x : x + w]
    reference = np.angle(np.sum(signal[tile] * _window(w, h) * np.exp(1j * phase[tile])))
    response = 2 * _smooth(signal * np.cos(phase - reference), 0.52 * pitch)
    rms = np.sqrt(np.maximum(_smooth(signal**2, 0.52 * pitch), 0))
    # Require both strong local modulation and agreement with the seed phase.
    cutoff = 0.65 * np.percentile(response[tile], 95)
    mask = (response > cutoff) & (response > 0.55 * rms)
    _, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8))
    overlap = np.bincount(labels[tile].ravel())
    if len(overlap) <= 1:
        return None
    index = 1 + int(overlap[1:].argmax())
    if np.ptp(normal[labels == index]) < 4 * pitch:
        return None
    left, top, width, height = stats[index, :4]
    return int(left), int(top), int(width), int(height)


def _in_box(region: Region, box: Box) -> bool:
    """Suppress duplicate search windows centered on an accepted pattern."""
    x, y, w, h = region.box
    left, top, width, height = box
    return left <= x + w / 2 < left + width and top <= y + h / 2 < top + height


def normal_cycles(region: Region) -> float:
    """Number of repeats across the bars inside the region's box."""
    _, _, w, h = region.box
    theta = radians(region.angle_deg)
    extent = abs(sin(theta)) * w + abs(cos(theta)) * h
    return extent / region.period_px


def _merge_tiles(tiles: list[Region]) -> list[Region]:
    """Union overlapping or touching tiles that share orientation and period."""
    groups: list[list[Region]] = []
    for tile in sorted(tiles, key=lambda r: r.score, reverse=True):
        for group in groups:
            ref = group[0]
            dang = abs((tile.angle_deg - ref.angle_deg + 90) % 180 - 90)
            close = any(
                t.box[0] <= tile.box[0] + tile.box[2] and tile.box[0] <= t.box[0] + t.box[2]
                and t.box[1] <= tile.box[1] + tile.box[3] and tile.box[1] <= t.box[1] + t.box[3]
                for t in group
            )
            if dang < 3 and abs(tile.period_px / ref.period_px - 1) < 0.1 and close:
                group.append(tile)
                break
        else:
            groups.append([tile])
    merged = []
    for group in groups:
        if len(group) < 2:
            continue  # a single tile is too weak evidence on its own
        x0 = min(t.box[0] for t in group)
        y0 = min(t.box[1] for t in group)
        x1 = max(t.box[0] + t.box[2] for t in group)
        y1 = max(t.box[1] + t.box[3] for t in group)
        merged.append(Region(
            (x0, y0, x1 - x0, y1 - y0),
            float(np.median([t.angle_deg for t in group])),
            float(np.median([t.period_px for t in group])),
            float(np.median([t.score for t in group])),
        ))
    return merged


def find_regions(image: np.ndarray, roi: Box | None = None) -> list[Region]:
    """Return repeated-line candidates in descending score order.

    A supplied box is analyzed in isolation and preserved exactly. Raise
    ValueError for invalid inputs or an absence of sustained periodicity.
    """
    if (
        not isinstance(image, np.ndarray)
        or image.ndim != 2
        or min(image.shape) < 16
        or image.dtype.kind not in "uif"
        or not np.isfinite(image).all()
    ):
        raise ValueError("Expected a finite 2-D grayscale image of at least 16 × 16 pixels.")
    height, width = image.shape
    if roi is not None:
        if len(roi) != 4 or any(not isinstance(n, Integral) for n in roi):
            raise ValueError("ROI must contain integer x, y, width and height.")
        x, y, w, h = map(int, roi)
        if min(x, y) < 0 or min(w, h) < 16 or x + w > width or y + h > height:
            raise ValueError("ROI must fit the image and be at least 16 × 16 pixels.")
        image = image[y : y + h, x : x + w]

    low, high = np.percentile(image, (0.25, 99.75))
    if high <= low:
        raise ValueError("No periodic structure in a flat image.")
    view = np.clip((image.astype(np.float32) - float(low)) / float(high - low), 0, 1)
    view = cv2.GaussianBlur(view, (0, 0), sigmaX=1.1)
    if roi is not None:
        signal = view - _smooth(view, 0.045 * max(w, h))
        seed = _estimate(signal, (0, 0, w, h), _window(w, h))
        if seed and _support(view, seed):
            return [Region(roi, seed.angle_deg, seed.period_px, seed.score)]
        raise ValueError("No sustained periodic lines in the selected ROI.")

    found, tried, tiles = [], [], []
    for seed in _scan(view)[:40]:
        # Skip near-duplicate windows of a structure that was already examined.
        if any(_in_box(seed, box) for box in tried) or any(_in_box(seed, r.box) for r in found):
            continue
        box = _support(view, seed)
        if box is None:
            # Interdigitated combs with unequal gaps repeat every two bands; the
            # strongest peak is then a harmonic whose phase drifts. Retry at the
            # sub-harmonic, which is the true repeat unit.
            double = Region(seed.box, seed.angle_deg, 2 * seed.period_px, seed.score)
            box = _support(view, double)
        if box is None:
            tried.append(seed.box)
            # Sparse thin lines (e.g. comb fingers at survey magnification) may
            # fail the connectivity test yet repeat many times inside the tile.
            if normal_cycles(seed) >= 8:
                tiles.append(seed)
            continue
        tried.append(box)
        # Re-estimate on the supported footprint to use as many bars as possible.
        _, _, w, h = box
        if min(w, h) < 16:
            continue
        signal = view - _smooth(view, 0.045 * max(w, h))
        refined = _estimate(signal, box, _window(w, h))
        if refined and not any(_in_box(refined, region.box) for region in found):
            found.append(refined)
    for merged in _merge_tiles(tiles):
        if not any(_in_box(merged, r.box) for r in found):
            found.append(merged)
    if not found:
        raise ValueError("No sustained periodic lines detected.")
    return sorted(found, key=lambda r: r.score, reverse=True)
