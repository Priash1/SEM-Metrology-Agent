"""Interdigitated-comb geometry from physical connectivity.

A MEMS comb drive has two finger populations: fingers anchored on one side
(fixed) and fingers attached to the shuttle on the other side (moving). The
two only alternate inside the *overlap* region, where both are present.
Outside it the profile across the fingers shows one population only (or the
anchor bar, the shuttle plate or its etch holes). Periodicity alone cannot
tell these apart, and a measurement box that spans them mixes structures.

This module works on a rectified view of the region (rows = normal offset
across the fingers, columns = position along them):

1. a material mask (trench = darkest intensity mode);
2. the overlap = the longest run of columns whose binary cross-section is
   constant and contains the most material runs;
3. each material row in the overlap is labelled by where its material
   continues beyond the overlap: to the left end ("L"), the right end ("R"),
   both or neither. Adjacent rows with one label form one finger, so a
   moving/fixed pair whose narrow gap is unresolved is still split into its
   two fingers, and their order identifies the repeat unit physically.

Nothing here depends on nominal dimensions; all lengths are derived from
the image.
"""

from __future__ import annotations

from math import cos, radians, sin
from typing import Any

import cv2
import numpy as np
from numpy.typing import NDArray
from scipy.ndimage import binary_opening, find_objects, gaussian_filter, median_filter
from scipy.ndimage import label as nd_label


def rectify(image: NDArray, box: tuple[int, int, int, int], angle_deg: float) -> dict[str, Any]:
    """Resample the box into (normal offset s) x (along offset t), unit steps.

    Same geometry convention as ``electrodes.sample_profiles`` (centre of
    the box, ``along`` at ``angle_deg``), but covering the full span.
    """
    x, y, w, h = box
    theta = radians(angle_deg)
    along = np.array([cos(theta), sin(theta)])
    normal = np.array([-along[1], along[0]])
    center = np.array([x + (w - 1) / 2, y + (h - 1) / 2])
    span = min((w - 1) / max(abs(along[0]), 1e-8), (h - 1) / max(abs(along[1]), 1e-8))
    reach = min((w - 1) / max(abs(normal[0]), 1e-8), (h - 1) / max(abs(normal[1]), 1e-8)) / 2
    s = np.arange(-int(reach), int(reach) + 1, dtype=float)
    t = np.arange(-int(span / 2), int(span / 2) + 1, dtype=float)
    grid = center + s[:, None, None] * normal + t[None, :, None] * along
    img = cv2.remap(image.astype(np.float32, copy=False), grid.astype(np.float32), None,
                    cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    valid = ((grid >= [0, 0]) & (grid <= [image.shape[1] - 1, image.shape[0] - 1])).all(axis=2)
    return {"image": img, "s": s, "t": t, "valid": valid}


def material_threshold(values: NDArray) -> tuple[float, float, float]:
    """(threshold, trench level, material level) from the intensity histogram.

    The trench is the darkest intensity mode; SE edge rims are much brighter
    than the material interior, so the threshold is placed relative to a
    middle percentile, not to the (rim-dominated) maximum.
    """
    v = np.asarray(values, float).ravel()
    lo, top = np.percentile(v, (0.5, 70))
    core = v[(v >= lo) & (v <= top)]
    if top <= lo or core.size < 10:
        return float(top), float(lo), float(top)
    scaled = np.clip((core - lo) / (top - lo) * 255, 0, 255).astype(np.uint8)
    t, _ = cv2.threshold(scaled.reshape(1, -1), 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    thr = float(lo + t / 255 * (top - lo))
    trench = float(np.median(core[core <= thr])) if (core <= thr).any() else float(lo)
    material = float(np.median(core[core > thr])) if (core > thr).any() else float(top)
    return thr, trench, material


def _runs(mask: NDArray, min_len: int = 2) -> list[tuple[int, int]]:
    """Inclusive index ranges of True runs of at least ``min_len``."""
    m = np.r_[False, np.asarray(mask, bool), False]
    d = np.diff(m.astype(np.int8))
    starts, ends = np.flatnonzero(d == 1), np.flatnonzero(d == -1) - 1
    return [(int(a), int(b)) for a, b in zip(starts, ends) if b - a + 1 >= min_len]


def _segments(binary: NDArray, change: float = 0.04, lag: int = 3) -> list[tuple[int, int]]:
    """Split columns where the binary cross-section changes (change points)."""
    n = binary.shape[1]
    if n < 2 * lag + 2:
        return [(0, n - 1)]
    d = np.zeros(n)
    d[lag:n - lag] = np.mean(binary[:, 2 * lag:] != binary[:, :-2 * lag], axis=0)
    cuts = [0]
    for i in _runs(d > change, min_len=1):
        cuts.append(int(np.argmax(d[i[0]:i[1] + 1])) + i[0])
    cuts.append(n - 1)
    return [(a, b) for a, b in zip(cuts, cuts[1:]) if b - a >= 1]


def _clean_binary(img: NDArray, thr: float) -> NDArray:
    """Material mask: light smoothing across fingers (keeps narrow gaps),
    stronger along them; thin streaks (scan noise) removed by opening."""
    sm = gaussian_filter(img, (0.6, 2.5))
    b = median_filter(sm > thr, size=(1, 9))
    return binary_opening(b, structure=np.ones((3, 1), bool))


def _fingers_in(binary: NDArray, a: int, b: int, min_width: int = 3) -> list[tuple[int, int]]:
    length = b - a + 1
    core = binary[:, a + length // 4: b - length // 4 + 1] if length >= 8 else binary[:, a:b + 1]
    rows = core.mean(axis=1) > 0.5
    n_s = binary.shape[0]
    return [f for f in _runs(rows, min_width) if f[0] > 0 and f[1] < n_s - 1]


def _row_extent(row: NDArray, c: int) -> tuple[int, int] | None:
    """[start, end] of the material run of ``row`` containing column ``c``."""
    if not row[c]:
        return None
    off = np.flatnonzero(~row[:c])
    start = int(off[-1]) + 1 if len(off) else 0
    off = np.flatnonzero(~row[c:])
    end = c + int(off[0]) - 1 if len(off) else len(row) - 1
    return start, end


def _split_by_label(runs: list[tuple[int, int]], labels: NDArray, s: NDArray) -> list[dict[str, Any]]:
    """Split material runs where the attachment label changes (a moving/fixed
    pair whose narrow gap is unresolved becomes two fingers); slivers of one
    row are boundary blur and are dropped."""
    fingers: list[dict[str, Any]] = []
    for f0, f1 in runs:
        seg = labels[f0:f1 + 1]
        vals, counts = np.unique(seg, return_counts=True)
        major = [v for v, c in zip(vals, counts) if c >= max(2, 0.2 * len(seg))]
        if len(major) <= 1:
            fingers.append({"s0": float(s[f0]), "s1": float(s[f1]),
                            "label": str(major[0] if major else "?"), "merged": False})
            continue
        start = f0
        for i in range(f0 + 1, f1 + 2):
            if i == f1 + 1 or labels[i] != labels[start]:
                if i - start >= 2 and labels[start] in major:
                    fingers.append({"s0": float(s[start]), "s1": float(s[i - 1]),
                                    "label": str(labels[start]), "merged": True})
                start = i
    return fingers


def _alternating_run(fingers: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Longest run of consecutive fingers alternating between L and R."""
    best: tuple[int, int] = (0, -1)
    i = 0
    while i < len(fingers):
        if fingers[i]["label"] not in "LR":
            i += 1
            continue
        j = i
        while (j + 1 < len(fingers) and fingers[j + 1]["label"] in "LR"
               and fingers[j + 1]["label"] != fingers[j]["label"]):
            j += 1
        if j - i > best[1] - best[0]:
            best = (i, j)
        i = j + 1
    return fingers[best[0]:best[1] + 1]


def _evaluate(binary: NDArray, s: NDArray, a0: int, b0: int, min_fingers: int) -> dict[str, Any] | None:
    """Overlap and attachment labels starting from the seed columns [a0, b0].

    Overlap = intersection of the fingers' own material extents along their
    length (fixed fingers run anchor -> tip, moving fingers tip -> shuttle),
    so noise elsewhere in the field cannot cut or extend it.
    """
    n_s, n_t = binary.shape
    a, b = a0, b0
    runs: list[tuple[int, int]] = []
    ext: dict[tuple[int, int], tuple[float, float]] = {}
    width = 0.0
    for _ in range(3):  # seed -> overlap -> fingers re-derived over the overlap
        runs = _fingers_in(binary, a, b)
        if len(runs) < min_fingers:
            return None
        width = float(np.median([f1 - f0 + 1 for f0, f1 in runs]))
        c = (a + b) // 2
        # Row-level extents: each row belongs to one finger even where a
        # moving/fixed pair is merged in the mask (unresolved narrow gap).
        ext = {}
        row_spans = []
        for f0, f1 in runs:
            inner = range(f0 + 1, f1) if f1 - f0 >= 2 else range(f0, f1 + 1)
            spans = [e for e in (_row_extent(binary[r], c) for r in inner) if e is not None]
            long = [e for e in spans if e[1] - e[0] >= 4 * width]  # fingers, not scan streaks
            if len(long) >= 0.5 * max(1, len(inner)):
                ext[(f0, f1)] = True
                row_spans.extend(long)
        if len(ext) < min_fingers:
            return None
        starts = np.sort([e[0] for e in row_spans])
        ends = np.sort([e[1] for e in row_spans])
        half = len(starts) // 2
        new_a = int(np.ceil(np.median(starts[half:])))   # tips of one population
        new_b = int(np.floor(np.median(ends[:len(ends) - half])))  # tips of the other
        if new_b - new_a < 2 * width:
            return None
        if (new_a, new_b) == (a, b):
            break
        a, b = new_a, new_b
    runs = [f for f in runs if f in ext]
    min_reach = max(4.0, width)
    labels = np.full(n_s, "-", dtype="<U1")
    c = (a + b) // 2
    for f0, f1 in runs:
        for r in range(f0, f1 + 1):
            e = _row_extent(binary[r], c)
            if e is None:
                labels[r] = "?"
                continue
            lab_l, lab_r = e[0] <= a - min_reach, e[1] >= b + min_reach
            labels[r] = "B" if lab_l and lab_r else "L" if lab_l else "R" if lab_r else "?"
    fingers = _split_by_label(runs, labels, s)
    return {"a": a, "b": b, "fingers": fingers, "comb": _alternating_run(fingers), "width": width}


def _etch_holes(binary: NDArray, rows: slice, cols: slice, width: float) -> int:
    """Compact closed trench blobs (etch holes of a perforated shuttle plate)."""
    win = ~binary[rows, cols]
    if win.size == 0 or min(win.shape) < 3:
        return 0
    lab, n = nd_label(win)
    if n == 0:
        return 0
    border = set(np.unique(np.r_[lab[0], lab[-1], lab[:, 0], lab[:, -1]]))
    areas = []
    for i, sl in enumerate(find_objects(lab), start=1):
        if i in border or sl is None:
            continue
        h, w = sl[0].stop - sl[0].start, sl[1].stop - sl[1].start
        area = int((lab[sl] == i).sum())
        if area >= max(9.0, 0.25 * width ** 2) and max(h, w) <= 1.5 * min(h, w) \
                and area >= 0.6 * h * w:
            areas.append(area)
    if len(areas) < 2:
        return 0
    med = np.median(areas)
    return int(sum(0.5 * med <= x <= 2 * med for x in areas))


def find_comb(image: NDArray, box: tuple[int, int, int, int], angle_deg: float,
              polarity: str = "bright", min_fingers: int = 4) -> dict[str, Any] | None:
    """Locate the finger overlap and label fingers by attachment side.

    Returns None when no interdigitated overlap is found (e.g. a single
    population structure such as a folded spring or a line grating).
    """
    r = rectify(image, box, angle_deg)
    img = r["image"] if polarity == "bright" else -r["image"]
    thr, trench, material = material_threshold(gaussian_filter(img, 1.0)[r["valid"]])
    binary = _clean_binary(img, thr)
    n_s, n_t = binary.shape

    # Seeds: column segments with a constant cross-section.
    best = None
    for a0, b0 in _segments(binary):
        if b0 - a0 < 4:
            continue
        ev = _evaluate(binary, r["s"], a0, b0, min_fingers)
        if ev is None:
            continue
        key = (len(ev["comb"]), ev["b"] - ev["a"])
        if best is None or key > best[0]:
            best = (key, ev)
    if best is None:
        return None
    ev = best[1]
    a, b, fingers, comb = ev["a"], ev["b"], ev["fingers"], ev["comb"]
    # Which attachment side is the shuttle? The shuttle of a comb drive is
    # a perforated plate (closed etch holes); the anchor is solid.
    s_idx = np.flatnonzero((r["s"] >= (comb[0]["s0"] if comb else 0))
                           & (r["s"] <= (comb[-1]["s1"] if comb else 0)))
    holes = {"L": 0, "R": 0}
    if len(s_idx):
        rows = slice(int(s_idx[0]), int(s_idx[-1]) + 1)
        holes = {"L": _etch_holes(binary, rows, slice(0, max(0, a - 1)), ev["width"]),
                 "R": _etch_holes(binary, rows, slice(min(n_t, b + 2), n_t), ev["width"])}
    shuttle = ("L" if holes["L"] >= 2 and holes["R"] == 0 else
               "R" if holes["R"] >= 2 and holes["L"] == 0 else None)
    lr = [f["label"] for f in comb]
    interdigitated = len(comb) >= min_fingers and lr.count("L") >= 2 and lr.count("R") >= 2
    t0, t1 = float(r["t"][a]), float(r["t"][b])
    return {
        "overlap_along_px": [t0, t1],
        "overlap_length_px": t1 - t0,
        "comb_normal_px": [comb[0]["s0"], comb[-1]["s1"]] if comb else None,
        "fingers": comb,
        "all_labels": "".join(f["label"] for f in fingers),
        "labels": "".join(lr),
        "n_left": lr.count("L"),
        "n_right": lr.count("R"),
        "interdigitated": bool(interdigitated),
        "merged_pairs": int(sum(f["merged"] for f in comb) // 2),
        "bands_per_unit": 2 if interdigitated else None,
        "etch_holes_beyond": holes,
        "moving_label": shuttle,  # fingers attached to the perforated shuttle

        "threshold": {"material": thr, "trench": trench, "level": material},
    }


def label_bands(comb: dict[str, Any], centers_s: list[float]) -> list[str]:
    """Attachment label of each measured band (by its centre's normal offset)."""
    out = []
    for c in centers_s:
        hit = [f["label"] for f in comb["fingers"] if f["s0"] - 1 <= c <= f["s1"] + 1]
        out.append(hit[0] if len(hit) == 1 else "?")
    return out


def autocorrelation_period(profile: NDArray, guess: float, window: float = 0.25) -> float | None:
    """ACF peak of a profile near ``guess`` (parabolic subpixel refinement)."""
    p = np.asarray(profile, float)
    p = p[np.isfinite(p)]
    n = len(p)
    if n < 3 * guess or guess < 4:
        return None
    p = p - p.mean()
    acf = np.correlate(p, p, mode="full")[n - 1:] / np.arange(n, 0, -1)
    lo, hi = int(np.floor((1 - window) * guess)), int(np.ceil((1 + window) * guess))
    hi = min(hi, n // 2)
    if hi - lo < 3:
        return None
    k = lo + int(np.argmax(acf[lo:hi + 1]))
    if k <= lo or k >= hi:
        return None
    y0, y1, y2 = acf[k - 1:k + 2]
    den = y0 - 2 * y1 + y2
    return float(k + (0.5 * (y0 - y2) / den if den < 0 else 0.0))


def frame_box(shape: tuple[int, int], margin: float = 0.02) -> tuple[int, int, int, int]:
    h, w = shape
    mx, my = int(margin * w), int(margin * h)
    return mx, my, w - 2 * mx, h - 2 * my


def analyze_comb(image: NDArray, angle_deg: float, polarity: str = "bright",
                 box: tuple[int, int, int, int] | None = None, n_strips: int = 7,
                 inset: float = 0.1) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    """Measure an interdigitated comb inside its finger overlap only.

    Returns (analysis, comb). ``analysis`` is None when no interdigitated
    overlap is resolved (``comb`` then explains why, or is None).

    * sampling: overlap columns shrunk by ``inset`` at both ends (finger
      tips and roots excluded) and the normal extent of the alternating
      finger stack plus half a gap;
    * repeat unit: 2, imposed by connectivity, then verified: the measured
      bands must alternate between the two attachment sides;
    * same-type pitch from each finger population separately, plus the
      autocorrelation and Fourier periods of the overlap profile.
    """
    from src.measurement.electrodes import analyze_bands, unit_period_fit  # local: avoid cycle

    box = box or frame_box(image.shape)
    comb = find_comb(image, box, angle_deg, polarity)
    if comb is None or not comb["interdigitated"]:
        return None, comb
    t0, t1 = comb["overlap_along_px"]
    trim = inset * (t1 - t0)
    fingers = comb["fingers"]
    gaps = [q["s0"] - p["s1"] for p, q in zip(fingers, fingers[1:])]
    pad = 0.45 * float(np.max(gaps)) if gaps else 3.0
    s_lo, s_hi = comb["comb_normal_px"]
    try:
        a = analyze_bands(image, box, angle_deg, polarity=polarity, n_strips=n_strips,
                          along_range=(t0 + trim, t1 - trim),
                          normal_range=(s_lo - pad, s_hi + pad), bands_per_unit=2,
                          bands_s=[(f["s0"], f["s1"]) for f in fingers])
    except ValueError as exc:
        comb["error"] = str(exc)
        return None, comb
    method = a["primary_method"]
    centers = [c for c in a["per_band_px"][method]["centers"]]
    cs = [None if c is None else a["s0"] + c for c in centers]
    labels = label_bands(comb, [c if c is not None else float("nan") for c in cs])
    pairs = [(x, y) for x, y in zip(labels, labels[1:])]
    known = [(x, y) for x, y in pairs if x in "LR" and y in "LR"]
    alternation = (sum(x != y for x, y in known) / len(known)) if known else 0.0
    unlabeled = labels.count("?") / max(1, len(labels))
    consistent = alternation >= 0.8 and unlabeled <= 0.2
    if not consistent:
        a["unit_cell"]["bands_per_unit"] = None
        a["unit_cell"]["source"] = "connectivity labels inconsistent with measured bands"
    else:
        a["unit_cell"]["source"] = "connectivity (alternating attachment sides)"

    # Same-type pitch, each population on its own (physically identified).
    same_type = {}
    for side in "LR":
        c = np.array([np.nan if (x is None or lab != side) else x for x, lab in zip(cs, labels)], float)
        same_type[side] = unit_period_fit(c, 2) if np.isfinite(c).sum() >= 2 else None
    summary = a["methods"][method]
    unit = summary.get("unit_period_px")
    acf = autocorrelation_period(np.asarray(a["profiles"]["pooled"], float), unit) if unit else None
    fourier = a.get("fourier_period_px")
    harmonic = max(1, round(unit / fourier)) if unit and fourier else None
    a["comb"] = {k: comb[k] for k in ("overlap_along_px", "overlap_length_px", "comb_normal_px",
                                      "labels", "all_labels", "n_left", "n_right", "merged_pairs",
                                      "etch_holes_beyond", "moving_label")}
    a["comb"].update({
        "sampled_along_px": [t0 + trim, t1 - trim],
        "band_labels": "".join(labels),
        "alternation": alternation,
        "unlabeled_fraction": unlabeled,
        "labels_consistent": consistent,
        "same_type_pitch_px": same_type,
        "note": ("L/R = finger attached beyond the left/right end of the overlap "
                 "(one side is the anchor, the other the shuttle)."),
    })
    a["pitch_cross_check"] = {
        "centre_lag_px": unit,
        "same_type_L_px": same_type["L"],
        "moving_label": comb["moving_label"],
        "same_type_moving_px": same_type.get(comb["moving_label"]) if comb["moving_label"] else None,
        "same_type_R_px": same_type["R"],
        "autocorrelation_px": acf,
        "fourier_px": fourier,
        "fourier_harmonic": harmonic,
        "acf_rel_diff": None if not (acf and unit) else (acf - unit) / unit,
        "fourier_rel_diff": None if not (fourier and unit and harmonic)
        else (fourier * harmonic - unit) / unit,
        "L_vs_R_rel_diff": None if not (unit and same_type["L"] and same_type["R"])
        else (same_type["L"] - same_type["R"]) / unit,
    }
    return a, comb


def refine_angle(image: NDArray, angle_deg: float, span: float = 3.0, box=None) -> float:
    """Band orientation by projection sharpness (no edges, no periodicity).

    Profiles across the bands are sharpest when the projection direction is
    exactly along them. Coarse grid over +-``span`` degrees, then a fine
    grid and a parabolic refinement. Needed after a scan rotation (slanted-
    edge dithering) and to remove small detector angle errors.
    """
    box = box or frame_box(image.shape, 0.08)
    small = cv2.resize(image.astype(np.float32), None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
    sbox = tuple(int(v * 0.5) for v in box)

    def score(a: float) -> float:
        r = rectify(small, sbox, a)
        prof = np.where(r["valid"], r["image"], np.nan)
        prof = np.nanmean(prof, axis=1)
        prof = prof[np.isfinite(prof)]
        return float(np.sum(np.diff(prof) ** 2)) if len(prof) > 8 else 0.0

    best = angle_deg
    for step, width in ((0.25, span), (0.025, 0.3)):
        grid = best + np.arange(-width, width + 1e-9, step)
        vals = np.array([score(a) for a in grid])
        k = int(np.argmax(vals))
        best = float(grid[k])
        if 0 < k < len(grid) - 1:
            y0, y1, y2 = vals[k - 1:k + 2]
            den = y0 - 2 * y1 + y2
            if den < 0:
                best += float(0.5 * (y0 - y2) / den * step)
    return best
