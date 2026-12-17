"""Offline metrology of repeated bands with separate decisions for each metric."""

from dataclasses import asdict
from typing import Any

import numpy as np
from numpy.typing import NDArray

from src.detection.periodic_roi import Box, find_regions
from src.measurement.profiles import Edges, contour_edges, normal_strips, profile_edges

METHODS = ("intensity", "gradient", "contour")
METRICS = ("width", "gap", "pitch")


def _median(values: list[float]) -> float | None:
    return float(np.median(values)) if values else None


def _strip_metrics(edges: Edges, period: float) -> dict[str, float] | None:
    """Use complete adjacent pairs. Do not bridge a missing or merged band."""
    if len(edges) < 4:
        return None
    pairs = np.asarray(edges)
    centers = pairs.mean(axis=1)
    delta = np.diff(centers)
    clear = pairs[1:, 0] - pairs[:-1, 1]
    good = (clear > 0) & (delta > 0.65 * period) & (delta < 1.35 * period)
    if good.sum() < max(3, 0.7 * len(delta)):
        return None
    used = np.r_[good, False] | np.r_[False, good]
    widths = pairs[used, 1] - pairs[used, 0]
    # The median of pairwise slopes estimates the centre spacing over several
    # cycles, without giving a missed band a fictional centre.
    slopes = []
    for group in np.split(centers, np.flatnonzero(~good) + 1):
        for lag in range(1, len(group)):
            slopes.extend((group[lag:] - group[:-lag]) / lag)
    pitch = float(np.median(slopes))
    return {
        "width": float(np.median(widths)),
        "gap": float(np.median(clear[good])),
        "pitch": pitch,
        "spacing_deviation_px": float(np.median(np.abs(delta[good] - pitch))),
        "width_deviation_px": float(np.median(np.abs(widths - np.median(widths)))),
        "gap_deviation_px": float(np.median(np.abs(clear[good] - np.median(clear[good])))),
        "bands": int(used.sum()),
    }


def _repeatability(values: list[float]) -> dict[str, Any]:
    """Describe spatial variation across strips, without treating them as new scans."""
    center = _median(values)
    return {
        "strip_count": len(values),
        "strip_values_px": values,
        "mad_px": float(np.median(np.abs(np.asarray(values) - center))) if values else None,
        "sample_sd_px": float(np.std(values, ddof=1)) if len(values) >= 2 else None,
        "range_px": float(np.ptp(values)) if values else None,
    }


def _decide(
    methods: dict, repeatability: dict, quality: dict, period: float
) -> tuple[dict, dict]:
    """Apply conservative internal checks. These are not metrological tolerances."""
    reasons: dict[str, str | None] = dict.fromkeys(METRICS)
    chosen = methods["intensity"]
    pitch = chosen["pitch"]
    if pitch is None or any(methods[m]["pitch"] is None for m in METHODS):
        reasons["pitch"] = "Too few consistent strips or bands."
    elif abs(pitch - period) > 0.08 * period:
        reasons["pitch"] = "Spectral and spatial periods disagree."
    elif max(abs(methods[m]["pitch"] - pitch) for m in METHODS) > 0.035 * pitch:
        reasons["pitch"] = "Pitch estimates disagree across methods."
    elif repeatability["pitch"]["sample_sd_px"] > 0.025 * pitch:
        reasons["pitch"] = "Pitch changes between strips."
    elif quality["spacing_deviation_px"] > 0.08 * pitch:
        reasons["pitch"] = "Irregular spacing or alternating gaps."

    for metric in ("width", "gap"):
        v = chosen[metric]
        if reasons["pitch"]:
            reasons[metric] = "No reliable periodic reference."
        elif min(chosen["width"], chosen["gap"]) < 4:
            reasons[metric] = "Insufficient pixels across a band or gap."
        elif quality["edge_10_90_px"] is None or quality["edge_10_90_px"] > 0.5 * min(
            chosen["width"], chosen["gap"]
        ):
            reasons[metric] = "Edges too broad to resolve band boundaries."
        elif quality[f"{metric}_deviation_px"] > 0.07 * v:
            reasons[metric] = "Different bands give inconsistent sizes."
        elif abs(methods["gradient"][metric] - v) > 0.02 * v:
            reasons[metric] = "Subpixel methods disagree by over 2%."
        elif abs(methods["contour"][metric] - v) > max(1.0, 0.05 * v):
            reasons[metric] = "Contour estimates disagree with profiles."
        elif repeatability[metric]["sample_sd_px"] > 0.02 * v:
            reasons[metric] = "Excessive variation across strips."
        elif abs(chosen["width"] + chosen["gap"] - pitch) > 0.035 * pitch:
            reasons[metric] = "Width and gap do not add up to pitch."
    return {k: chosen[k] if reasons[k] is None else None for k in METRICS}, reasons


def analyze_periodic(
    image: NDArray, roi: Box | None = None, *, polarity: str = "bright"
) -> dict[str, Any]:
    """Estimate apparent band width, clear gap and adjacent centre pitch in pixels.

    The reported estimator uses local half-height crossings. Gradient and contour
    results are cross-checks, never independent samples for reducing uncertainty.
    """
    if polarity not in ("bright", "dark"):
        raise ValueError("Choose bright or dark foreground.")
    regions = find_regions(image, roi)
    selected = regions[0]
    period = selected.period_px
    profiles, transitions = [], []
    by_method = {name: [] for name in METHODS}
    for start, end, strip in normal_strips(image, selected.box, selected.angle_deg):
        if len(strip) < 3.5 * period:
            continue
        signal = strip.mean(axis=1, dtype=np.float64)
        signed = strip if polarity == "bright" else -strip
        intensity, gradient, spread = profile_edges(signal if polarity == "bright" else -signal, period)
        edges = {"intensity": intensity, "gradient": gradient, "contour": contour_edges(signed)}
        estimates = {name: _strip_metrics(pairs, period) for name, pairs in edges.items()}
        for name, stats in estimates.items():
            if stats is not None:
                by_method[name].append(stats)
        if estimates["intensity"] is not None:
            transitions.extend(spread)
        profiles.append({
            "start": start, "end": end, "values": signal.tolist(), "edges": edges,
            "estimates_px": estimates, "strip_width_px": int(strip.shape[1]),
        })
    if not profiles:
        raise ValueError("Too few complete cycles across this ROI.")

    methods = {
        name: {k: _median([s[k] for s in strips]) if len(strips) >= 3 else None
               for k in METRICS}
        for name, strips in by_method.items()
    }
    reference = by_method["intensity"]
    repeatability = {k: _repeatability([s[k] for s in reference]) for k in METRICS}
    quality = {
        "edge_10_90_px": _median(transitions),
        "valid_strips": {name: len(strips) for name, strips in by_method.items()},
        **{k: _median([s[k] for s in reference])
           for k in ("spacing_deviation_px", "width_deviation_px", "gap_deviation_px")},
    }
    measurements, reasons = _decide(methods, repeatability, quality, period)
    return {
        "regions": [asdict(r) for r in regions],
        "profiles": profiles,
        "polarity": polarity,
        "methods": methods,
        "measurements": measurements,
        "reasons": reasons,
        "repeatability": repeatability,
        "quality": quality,
    }
