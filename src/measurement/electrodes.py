"""Universal metrology of repeated bands (electrodes, lines, fingers).

Unlike ``periodic.py`` this does not assume one band per spectral period, or
equal widths or gaps. Bands are segmented on a robust, rectified profile;
each edge is located by three independent subpixel estimators; the repeat
unit (bands per period) is inferred from the width/gap sequence itself, so
alternating gaps, two electrode populations and spectral harmonics are
handled explicitly.

Definitions (all in pixels here, converted to metres by the caller):

* width            edge-to-edge extent of one bright (or dark) band
* gap              edge-to-edge clearance between adjacent bands
* adjacent_spacing centre-to-centre distance of neighbouring bands
* unit_period      centre distance between equivalent bands one repeat apart
                   (same-type pitch); equals adjacent_spacing when k = 1
"""

from __future__ import annotations

from math import cos, radians, sin
from typing import Any

import cv2
import numpy as np
from numpy.typing import NDArray
from scipy.ndimage import gaussian_filter1d
import warnings

from scipy.optimize import OptimizeWarning, curve_fit
from scipy.special import erf

from src.measurement.profiles import contour_edges

EDGE_METHODS = ("threshold", "gradient", "erf")
PRIMARY = "gradient"
ALL_METHODS = EDGE_METHODS + ("contour",)
SIGMA_TO_10_90 = 2.5631  # 10-90 % width of an error-function edge, in sigma


def _trimmed_mean(values: NDArray, axis: int, valid: NDArray, trim: float = 0.2) -> NDArray:
    """Row-wise trimmed mean ignoring invalid samples (dust, spikes)."""
    data = np.where(valid, values, np.nan)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        lo = np.nanquantile(data, trim, axis=axis, keepdims=True)
        hi = np.nanquantile(data, 1 - trim, axis=axis, keepdims=True)
    keep = valid & (data >= lo) & (data <= hi)
    with np.errstate(invalid="ignore"):
        return np.nansum(np.where(keep, data, 0), axis=axis) / np.maximum(keep.sum(axis=axis), 1)


def sample_profiles(
    image: NDArray, box: tuple[int, int, int, int], angle_deg: float,
    n_strips: int = 5, along_fraction: float = 0.78,
) -> dict[str, Any]:
    """Rectify the ROI into strips on one common normal coordinate.

    Returns s (normal offsets in px, unit step), profiles (strips x len(s)),
    rectified strip images and their image-space geometry.
    """
    x, y, w, h = box
    theta = radians(angle_deg)
    along = np.array([cos(theta), sin(theta)])
    normal = np.array([-along[1], along[0]])
    center = np.array([x + (w - 1) / 2, y + (h - 1) / 2])
    span = min((w - 1) / max(abs(along[0]), 1e-8), (h - 1) / max(abs(along[1]), 1e-8))
    count = int(along_fraction * span)
    if count < 5 * n_strips:
        raise ValueError("ROI has too little support along the bands.")
    reach = min((w - 1) / max(abs(normal[0]), 1e-8), (h - 1) / max(abs(normal[1]), 1e-8)) / 2
    s = np.arange(-int(reach), int(reach) + 1, dtype=float)
    t_all = np.arange(count) - (count - 1) / 2
    native = image.astype(np.float32, copy=False)
    profiles, strips, geometry = [], [], []
    for t in np.array_split(t_all, n_strips):
        grid = center + s[:, None, None] * normal + t[None, :, None] * along
        valid = ((grid >= [x, y]) & (grid <= [x + w - 1, y + h - 1])).all(axis=2)
        strip = cv2.remap(native, grid.astype(np.float32), None, cv2.INTER_LINEAR)
        rows_ok = valid.mean(axis=1) >= 0.6
        profile = _trimmed_mean(strip, 1, valid)
        profile[~rows_ok] = np.nan
        profiles.append(profile)
        strips.append(strip)
        geometry.append({"t_center": float(t.mean()), "t_halfwidth": float((t[-1] - t[0]) / 2)})
    profiles_arr = np.asarray(profiles)
    ok = np.isfinite(profiles_arr).all(axis=0)
    if ok.sum() < 20:
        raise ValueError("Too few valid samples across the bands.")
    first, last = np.flatnonzero(ok)[[0, -1]]
    sl = slice(first, last + 1)
    return {
        "s": s[sl], "profiles": profiles_arr[:, sl], "strips": [st[sl] for st in strips],
        "geometry": geometry, "center": center.tolist(), "along": along.tolist(),
        "normal": normal.tolist(),
    }


def _otsu_levels(values: NDArray) -> tuple[float, float]:
    """Robust background and band plateau levels, insensitive to edge rims."""
    v = np.asarray(values, float)
    lo, hi = np.percentile(v, (1, 99))
    if hi <= lo:
        return float(lo), float(hi)
    scaled = np.clip((v - lo) / (hi - lo) * 255, 0, 255).astype(np.uint8)
    t, _ = cv2.threshold(scaled.reshape(1, -1), 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    thr = lo + t / 255 * (hi - lo)
    return float(np.median(v[v <= thr])), float(np.median(v[v > thr]))


def segment_bands(profile: NDArray, smooth_px: float = 1.5) -> tuple[list[tuple[int, int]], float, float]:
    """Hysteresis segmentation into complete bright bands (index ranges)."""
    p = gaussian_filter1d(np.asarray(profile, float), smooth_px, mode="nearest")
    low, high = _otsu_levels(p)
    if high - low <= 0:
        return [], low, high
    t_lo, t_hi = low + 0.35 * (high - low), low + 0.65 * (high - low)
    above = p > t_lo
    bands, i, n = [], 0, len(p)
    while i < n:
        if above[i]:
            j = i
            while j + 1 < n and above[j + 1]:
                j += 1
            if p[i:j + 1].max() >= t_hi and i > 0 and j < n - 1 and j - i >= 2:
                bands.append((i, j))
            i = j + 1
        else:
            i += 1
    return bands, low, high


def _crossing(p: NDArray, a: int, b: int, level: float) -> float | None:
    """Subpixel crossing of ``level`` between indices a and b, nearest to b."""
    step = 1 if b > a else -1
    best = None
    for i in range(a, b, step):
        v0, v1 = p[i], p[i + step]
        if (v0 - level) * (v1 - level) <= 0 and v0 != v1:
            best = i + step * (level - v0) / (v1 - v0)
    return None if best is None else float(best)


def _gradient_peak(d: NDArray, a: int, b: int, sign: int) -> float | None:
    lo, hi = sorted((a, b))
    lo, hi = max(lo, 1), min(hi, len(d) - 2)
    if hi <= lo:
        return None
    k = lo + int(np.argmax(sign * d[lo:hi + 1]))
    y0, y1, y2 = sign * d[k - 1:k + 2]
    curv = y0 - 2 * y1 + y2
    if y1 <= 0 or curv >= 0:
        return None
    return float(k + 0.5 * (y0 - y2) / curv)


def _erf_model(x, base, amp, x0, sigma):
    return base + amp * 0.5 * (1 + erf((x - x0) / (np.sqrt(2) * np.abs(sigma) + 1e-9)))


def _erf_fit(p: NDArray, x0: float, half: float, rising: bool) -> tuple[float, float] | None:
    lo, hi = int(max(0, np.floor(x0 - half))), int(min(len(p) - 1, np.ceil(x0 + half)))
    if hi - lo < 5:
        return None
    xs = np.arange(lo, hi + 1, dtype=float)
    ys = p[lo:hi + 1]
    base, top = (ys[0], ys[-1]) if rising else (ys[-1], ys[0])
    amp = (top - base) if rising else (base - top)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", OptimizeWarning)
            params, _ = curve_fit(
                _erf_model, xs, ys,
                p0=(ys[0], ys[-1] - ys[0], x0, max(half / 3, 0.7)), maxfev=4000,
            )
    except (RuntimeError, ValueError, OptimizeWarning):
        return None
    _, fit_amp, fit_x0, fit_sigma = params
    if not (lo <= fit_x0 <= hi) or (fit_amp > 0) != rising or abs(fit_sigma) > half or amp == 0:
        return None
    return float(fit_x0), float(abs(fit_sigma))


def locate_edges(profile: NDArray, bands: list[tuple[int, int]], low: float, high: float) -> dict[str, Any]:
    """Three independent subpixel estimates of both edges of every band."""
    p = gaussian_filter1d(np.asarray(profile, float), 0.7, mode="nearest")
    d = gaussian_filter1d(np.asarray(profile, float), 1.0, order=1, mode="nearest")
    n = len(p)
    out = {m: [] for m in EDGE_METHODS}
    sigmas = []
    for j, (i0, i1) in enumerate(bands):
        left_lim = (bands[j - 1][1] + i0) // 2 if j > 0 else max(0, i0 - (i1 - i0))
        right_lim = (i1 + bands[j + 1][0]) // 2 if j + 1 < len(bands) else min(n - 1, i1 + (i1 - i0))
        mid = (i0 + i1) // 2
        core = p[i0 + (i1 - i0) // 4: i1 - (i1 - i0) // 4 + 1]
        plateau = float(np.median(core)) if len(core) else high
        trough_l = float(np.min(p[left_lim:i0 + 1])) if i0 > left_lim else low
        trough_r = float(np.min(p[i1:right_lim + 1])) if right_lim > i1 else low
        res = {}
        for side, (a, b, trough, sign) in {
            "L": (left_lim, mid, trough_l, 1), "R": (right_lim, mid, trough_r, -1),
        }.items():
            level = 0.5 * (trough + plateau)
            # Walk from the trough toward the band centre; the last crossing is the edge.
            x50 = _crossing(p, a, b, level)
            xg = _gradient_peak(d, a, b, sign)
            half = max(3.0, 0.45 * min(abs(b - a), (i1 - i0)))
            fit = _erf_fit(p, x50, half, rising=sign > 0) if x50 is not None else None
            res[side] = (x50, xg, fit)
            if fit is not None:
                sigmas.append(fit[1])
        for k, m in enumerate(EDGE_METHODS):
            lv, rv = res["L"][k], res["R"][k]
            if m == "erf":
                lv = lv[0] if lv else None
                rv = rv[0] if rv else None
            out[m].append((lv, rv) if lv is not None and rv is not None and lv < rv else None)
    return {"edges": out, "erf_sigmas": sigmas}


def _contour_bands(strip: NDArray, polarity: str) -> list[tuple[float, float]]:
    """2-D Otsu contours on the rectified strip (independent of 1-D profiles)."""
    view = strip if polarity == "bright" else -strip
    # contour_edges expects bands spanning the strip horizontally: rows = normal.
    return contour_edges(view)


def _per_band(values: list[list[float | None]]) -> NDArray:
    """Median over strips for each band/gap; NaN when too few strips agree."""
    arr = np.array([[np.nan if v is None else v for v in row] for row in values], float)
    good = np.isfinite(arr).sum(axis=0) >= max(2, int(np.ceil(0.6 * arr.shape[0])))
    med = np.full(arr.shape[1], np.nan)
    if good.any():
        med[good] = np.nanmedian(arr[:, good], axis=0)
    return med


def _unit_cell(widths: NDArray, gaps: NDArray, tol: float = 0.04) -> tuple[int | None, float]:
    """Smallest k such that the width/gap sequence repeats with period k."""
    best = (None, float("inf"))
    for k in range(1, 5):
        if len(widths) < 2 * k + 1 or len(gaps) < k + 1:
            break
        rw = np.abs(widths[k:] - widths[:-k]) / np.nanmedian(widths)
        rg = np.abs(gaps[k:] - gaps[:-k]) / np.nanmedian(gaps)
        # Both sequences must repeat: equal widths must not mask alternating gaps.
        score = float(max(np.nanmedian(rw), np.nanmedian(rg)))
        if score <= tol:
            return k, score
        if score < best[1]:
            best = (None, score)
    return best


def _populations(values: NDArray, k: int, merge_rel: float = 0.03) -> list[dict[str, Any]]:
    """Group a sequence by phase within the unit cell and merge equal groups."""
    groups = []
    for phase in range(k):
        v = values[phase::k]
        v = v[np.isfinite(v)]
        if len(v):
            groups.append(list(v))
    groups.sort(key=lambda g: np.median(g))
    merged: list[list[float]] = []
    for g in groups:
        if merged and abs(np.median(g) - np.median(merged[-1])) <= merge_rel * np.median(merged[-1]):
            merged[-1].extend(g)
        else:
            merged.append(list(g))
    return [
        {"median_px": float(np.median(g)), "n": len(g),
         "sd_px": float(np.std(g, ddof=1)) if len(g) > 1 else None}
        for g in merged
    ]


def _quantities(edges: list[tuple[float, float] | None]) -> dict[str, Any] | None:
    pairs = [e for e in edges if e is not None]
    if len(edges) < 3 or len(pairs) < 0.7 * len(edges):
        return None
    arr = np.array([(np.nan, np.nan) if e is None else e for e in edges], float)
    widths = arr[:, 1] - arr[:, 0]
    gaps = arr[1:, 0] - arr[:-1, 1]
    centers = arr.mean(axis=1)
    return {"widths": widths, "gaps": gaps, "centers": centers}


def analyze_bands(
    image: NDArray, box: tuple[int, int, int, int], angle_deg: float, *,
    polarity: str = "bright", n_strips: int = 5,
) -> dict[str, Any]:
    """Measure every band and gap across ``n_strips`` strips with all methods."""
    if polarity not in ("bright", "dark"):
        raise ValueError("polarity must be bright or dark")
    sampled = sample_profiles(image, box, angle_deg, n_strips=n_strips)
    sign = 1.0 if polarity == "bright" else -1.0
    profiles = sign * sampled["profiles"]
    pooled = profiles.mean(axis=0)
    bands, low, high = segment_bands(pooled)
    if len(bands) < 3:
        raise ValueError("Fewer than three complete bands were resolved.")
    s0 = float(sampled["s"][0])

    per_strip = {m: [] for m in ALL_METHODS}
    sigmas: list[float] = []
    for strip_profile, strip_img in zip(profiles, sampled["strips"]):
        located = locate_edges(strip_profile, bands, low, high)
        sigmas.extend(located["erf_sigmas"])
        for m in EDGE_METHODS:
            per_strip[m].append(located["edges"][m])
        contours = _contour_bands(sign * strip_img, "bright")
        matched = []
        for i0, i1 in bands:
            c = 0.5 * (i0 + i1)
            hit = [e for e in contours if e[0] - 1 <= c <= e[1] + 1]
            matched.append(hit[0] if len(hit) == 1 else None)
        per_strip["contour"].append(matched)

    methods: dict[str, Any] = {}
    for m in ALL_METHODS:
        strips_q = [_quantities(e) for e in per_strip[m]]
        usable = [q for q in strips_q if q is not None]
        if len(usable) < max(2, int(np.ceil(0.6 * n_strips))):
            methods[m] = None
            continue
        widths = _per_band([list(q["widths"]) for q in usable])
        gaps = _per_band([list(q["gaps"]) for q in usable])
        centers = _per_band([list(q["centers"]) for q in usable])
        methods[m] = {"widths": widths, "gaps": gaps, "centers": centers,
                      "strip_values": usable}

    # Maximum gradient is the primary edge definition: it does not depend on
    # plateau level or SE edge-brightening amplitude, and had the lowest bias
    # on undersampled synthetic edges. Threshold and erf are cross-checks.
    primary = methods.get(PRIMARY) or methods.get("threshold")
    if primary is None:
        raise ValueError("Edges could not be located consistently across strips.")
    k, cell_score = _unit_cell(primary["widths"], primary["gaps"])

    summary = {m: _summarize(methods[m], k) if methods[m] else None for m in ALL_METHODS}
    repeat = _strip_repeatability(primary["strip_values"], k)
    sigma = float(np.median(sigmas)) if sigmas else None
    min_feature = float(np.nanmin(np.r_[primary["widths"], primary["gaps"]]))
    return {
        "polarity": polarity,
        "primary_method": PRIMARY if methods.get(PRIMARY) else "threshold",
        "n_bands": len(bands),
        "bands_index": [list(b) for b in bands],
        "s0": s0,
        "unit_cell": {"bands_per_unit": k, "consistency": cell_score},
        "methods": summary,
        "per_band_px": {
            m: {kk: [None if not np.isfinite(v) else float(v) for v in methods[m][kk]]
                for kk in ("widths", "gaps", "centers")}
            for m in ALL_METHODS if methods[m]
        },
        "strip_repeatability": repeat,
        "quality": {
            "edge_sigma_px": sigma,
            "edge_10_90_px": sigma * SIGMA_TO_10_90 if sigma is not None else None,
            "min_feature_px": min_feature,
            "profile_contrast": float(high - low),
            "noise_px_level": float(np.median(np.abs(np.diff(pooled, 2))) / 1.4826 / np.sqrt(6)),
            "strips": n_strips,
        },
        "sampling": {k2: v for k2, v in sampled.items() if k2 in ("center", "along", "normal", "geometry")},
        "profiles": {"s": sampled["s"].tolist(), "pooled": (sign * pooled).tolist(),
                     "strips": (sign * profiles).tolist()},
    }


def _summarize(data: dict[str, Any], k: int | None) -> dict[str, Any]:
    widths, gaps, centers = data["widths"], data["gaps"], data["centers"]
    out: dict[str, Any] = {
        "width_px": float(np.nanmedian(widths)),
        "gap_px": float(np.nanmedian(gaps)),
        "adjacent_spacing_px": float(np.nanmedian(np.diff(centers))),
        "n_widths": int(np.isfinite(widths).sum()),
        "n_gaps": int(np.isfinite(gaps).sum()),
    }
    unit = k or 1
    out["width_populations"] = _populations(widths, unit)
    out["gap_populations"] = _populations(gaps, unit)
    lag = centers[unit:] - centers[:-unit]
    out["unit_period_px"] = float(np.nanmedian(lag)) if np.isfinite(lag).any() else None
    out["width_band_cv"] = _cv(widths, unit)
    out["gap_band_cv"] = _cv(gaps, unit)
    return out


def _cv(values: NDArray, k: int) -> float | None:
    """Band-to-band coefficient of variation within each population."""
    cvs = []
    for phase in range(k):
        v = values[phase::k]
        v = v[np.isfinite(v)]
        if len(v) >= 2:
            cvs.append(np.std(v, ddof=1) / np.mean(v))
    return float(np.max(cvs)) if cvs else None


def _strip_repeatability(strips: list[dict[str, Any]], k: int | None) -> dict[str, Any]:
    """Spread of per-strip summaries (spatial, same frame: not independent scans)."""
    unit = k or 1
    rows = []
    for q in strips:
        w, g, c = q["widths"], q["gaps"], q["centers"]
        lag = c[unit:] - c[:-unit]
        rows.append({
            "width_px": float(np.nanmedian(w)),
            "gap_min_px": float(min(p["median_px"] for p in _populations(g, unit))),
            "gap_max_px": float(max(p["median_px"] for p in _populations(g, unit))),
            "gap_px": float(np.nanmedian(g)),
            "adjacent_spacing_px": float(np.nanmedian(np.diff(c))),
            "unit_period_px": float(np.nanmedian(lag)),
        })
    keys = rows[0].keys() if rows else []
    return {
        key: {
            "values": [r[key] for r in rows],
            "sd_px": float(np.std([r[key] for r in rows], ddof=1)) if len(rows) > 1 else None,
            "n": len(rows),
        }
        for key in keys
    }
