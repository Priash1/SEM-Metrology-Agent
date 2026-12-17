"""Regression tests for the seed-101 live failures (comb identification).

Live runs measured boxes spanning the anchor, the comb and the perforated
shuttle, and intensity segmentation merged each moving/fixed finger pair
(the rim-to-rim narrow gap looks like a finger's dim interior). These tests
build synthetic SE-like scenes from first principles (no live geometry is
used) and check the connectivity-based identification.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from scipy.ndimage import distance_transform_edt, gaussian_filter

from src.agent.workflow import plan_zoom
from src.measurement.comb import analyze_comb, find_comb, frame_box
from src.measurement.decision import decide
from src.measurement.electrodes import segment_bands, unit_period_fit

H, W = 768, 1024


def _render(material: np.ndarray, seed: int, streaks: bool = True) -> np.ndarray:
    """SE-like rendering: dim interiors, bright edge rims, blur, noise."""
    rng = np.random.default_rng(seed)
    d = distance_transform_edt(material)
    img = np.where(material, 70.0, 20.0) + np.where(material, 110.0 * np.exp(-(d - 1) / 1.3), 0.0)
    if streaks:  # scan-noise dashes in the dark field (seen in live frames)
        for _ in range(60):
            y, x = rng.integers(0, 120), rng.integers(0, W - 30)
            img[y, x:x + rng.integers(8, 25)] = 160.0
    img = gaussian_filter(img, 1.0) + rng.normal(0, 4.0, img.shape)
    return np.clip(img * 256, 0, 65535)


def _comb(seed: int = 0, width: int = 18, narrow: int = 4, wide: int = 34, y0: int = 140,
          shuttle_right: bool = True, n_units: int = 8):
    """Anchor bar + fixed fingers on one side, perforated shuttle + moving
    fingers on the other. Returns image, true unit period, overlap [x0, x1]."""
    m = np.zeros((H, W), bool)
    unit = width + narrow + width + wide
    anchor, shuttle = (slice(150, 210), slice(760, 1000)) if shuttle_right else (slice(814, 874), slice(24, 264))
    top, bot = y0 - 20, y0 + n_units * unit
    m[top:bot, anchor] = True
    m[top:bot, shuttle] = True
    for yy in range(top + 20, bot - 10, 48):  # etch holes in the shuttle
        for xx in range(shuttle.start + 20, shuttle.stop - 20, 48):
            m[yy:yy + 16, xx:xx + 16] = False
    fx = (210, 700) if shuttle_right else (324, 814)   # fixed: anchor -> tip
    mx = (260, 760) if shuttle_right else (264, 764)   # moving: tip -> shuttle
    for k in range(n_units):
        yf = y0 + k * unit
        ym = yf + width + narrow
        m[yf:yf + width, fx[0]:fx[1]] = True
        m[ym:ym + width, mx[0]:mx[1]] = True
    overlap = (max(fx[0], mx[0]), min(fx[1], mx[1]))
    return _render(m, seed), float(unit), overlap


def _spring(seed: int = 0) -> np.ndarray:
    """Folded spring: parallel beams joined alternately at both ends."""
    m = np.zeros((H, W), bool)
    beam, pitch = 14, 44
    ys = [160 + k * pitch for k in range(10)]
    for k, y in enumerate(ys):
        m[y:y + beam, 300:700] = True
        if k + 1 < len(ys):
            x = slice(700, 714) if k % 2 == 0 else slice(286, 300)
            m[y:ys[k + 1] + beam, x] = True
    return _render(m, seed)


@pytest.mark.parametrize("seed,shuttle_right", [(0, True), (1, False), (2, True)])
def test_comb_overlap_and_attachment_labels(seed, shuttle_right):
    img, unit, (x0, x1) = _comb(seed, shuttle_right=shuttle_right)
    box = frame_box(img.shape)
    comb = find_comb(img, box, 0.0)
    assert comb is not None and comb["interdigitated"]
    assert set(comb["labels"]) == {"L", "R"} and len(comb["labels"]) >= 14
    cx = box[0] + (box[2] - 1) / 2
    t0, t1 = comb["overlap_along_px"]
    assert abs((cx + t0) - x0) <= 4 and abs((cx + t1) - x1) <= 4
    # Moving fingers are the ones attached to the perforated shuttle.
    assert comb["moving_label"] == ("R" if shuttle_right else "L")


def test_comb_pitch_from_connectivity_matches_truth_and_cross_checks():
    img, unit, _ = _comb(3)
    a, comb = analyze_comb(img, 0.0)
    assert a is not None
    assert a["unit_cell"]["bands_per_unit"] == 2
    assert a["comb"]["labels_consistent"]
    pcc = a["pitch_cross_check"]
    assert abs(pcc["centre_lag_px"] - unit) / unit < 0.002
    assert abs(pcc["acf_rel_diff"]) < 0.005 and abs(pcc["L_vs_R_rel_diff"]) < 0.005
    d = decide(a, "unit_period", "auto", 0.01, 1e-7, spectral_period_px=a["fourier_period_px"],
               expected_bands_per_unit=2)
    assert d["status"] == "accepted", d["reasons"]
    assert abs(d["value_px"] - unit) / unit < 0.002


def test_rimmed_narrow_gap_is_merged_by_intensity_but_split_by_connectivity():
    """The mechanism behind 'k=1 / irregular' on the seed-101 comb frames."""
    img, unit, (x0, x1) = _comb(4, narrow=3)
    profile = img[:, x0 + 40:x1 - 40].mean(axis=1)
    bands, _, _ = segment_bands(profile)
    widths = np.array([b - a for a, b in bands])
    assert np.median(widths) > 30  # pairs (2 x 18 + 3) merged into one band
    a, _ = analyze_comb(img, 0.0)
    assert a is not None and a["comb"]["labels_consistent"]
    pops = [p["median_px"] for p in a["methods"]["gradient"]["width_populations"]]
    assert all(12 < w < 24 for w in pops)  # single fingers


def test_folded_spring_is_not_an_interdigitated_comb():
    comb = find_comb(_spring(5), frame_box((H, W)), 0.0)
    assert comb is None or not comb["interdigitated"]
    a, _ = analyze_comb(_spring(6), 0.0)
    assert a is None


def test_quantised_centres_do_not_snap_the_pitch():
    rng = np.random.default_rng(7)
    true = 74.62
    centers = np.round(12.3 + true * np.arange(9) + rng.normal(0, 0.15, 9))
    lag_median = float(np.median(np.diff(centers)))
    assert abs(lag_median - true) > 0.3  # snaps to an integer lag
    assert abs(unit_period_fit(centers, 1) - true) < 0.1


def test_plan_zooms_in_when_comb_fingers_are_not_separated():
    img, unit, _ = _comb(8)
    a, _ = analyze_comb(img, 0.0)
    generic = {k: v for k, v in a.items() if k not in ("comb", "pitch_cross_check")}
    f, why = plan_zoom(generic, img.shape, 0.0, "unit_period", 3.0, expected_k=2)
    assert f is not None and f > 1.15 and "not separated" in why
    f2, why2 = plan_zoom(a, img.shape, 0.0, "unit_period", 3.0, expected_k=2)
    assert f2 is not None and f2 >= 1.0


def test_population_disagreement_rejects_pitch():
    img, unit, _ = _comb(9)
    a, _ = analyze_comb(img, 0.0)
    a["pitch_cross_check"]["L_vs_R_rel_diff"] = 0.02
    d = decide(a, "unit_period", "auto", 0.01, 1e-7, spectral_period_px=a["fourier_period_px"],
               expected_bands_per_unit=2)
    assert d["status"] == "rejected"
    assert any("populations" in r for r in d["reasons"])


LIVE = Path("outputs/runs/sandbox_run_20261217T160019_498766Z/frames")
LIVE_GAP = Path("outputs/runs/sandbox_run_20261217T160202_427510Z/frames")


@pytest.mark.skipif(not (LIVE.exists() and LIVE_GAP.exists()), reason="saved live frames not present")
def test_saved_live_comb_frames_consistent_across_magnification():
    """Saved seed-101 frames (no values pinned): the pitch measured on the
    right comb at ~397x and on both combs at ~545x must agree, and gap/width
    at ~545x must stay rejected (narrow gap only a few pixels)."""
    import json

    import cv2

    def load(p):
        return (cv2.imread(str(p), cv2.IMREAD_UNCHANGED).astype(float),
                json.loads(p.with_suffix(".json").read_text())["pixel"])

    values = []
    for p in [LIVE / "10_final_a1_f0.png", LIVE_GAP / "10_final_a0_f0.png", LIVE_GAP / "10_final_t1_a0_f0.png"]:
        img, px = load(p)
        a, comb = analyze_comb(img, 0.0)
        assert a is not None and a["comb"]["labels_consistent"]
        assert comb["moving_label"] in ("L", "R")
        d = decide(a, "unit_period", "auto", 0.01, px, spectral_period_px=a["fourier_period_px"],
                   expected_bands_per_unit=2)
        values.append(d["candidate_value_m"])
        if "a1" in p.name:
            assert d["status"] == "accepted", d["reasons"]
        g = decide(a, "gap", "min", 0.03, px, expected_bands_per_unit=2)
        assert g["status"] == "rejected"
    assert (max(values) - min(values)) / np.mean(values) < 0.005
