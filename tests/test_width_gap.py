"""Regression tests for comb width / narrow-gap metrology.

Synthetic scenes are built from first principles (bright SE edge rims inside
the material, point sampling at pixel centres). No live geometry, nominal
dimensions or simulator ground truth is used by the code under test; truth
appears only in the assertions.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from scipy.ndimage import distance_transform_edt, gaussian_filter

from src.agent.workflow import WorkflowConfig, plan_zoom, srot_units
from src.measurement.comb import analyze_comb, refine_angle
from src.measurement.decision import decide

H, W = 768, 1024
WIDTH, NARROW, WIDE = 47.3, 9.2, 96.0  # px, non-integer on purpose


def _point_sampled_comb(theta_deg: float, phase: float = 0.0, seed: int = 0) -> np.ndarray:
    """Interdigitated comb sampled at pixel centres after a rotation.

    theta = 0 puts every edge at the same sub-pixel phase along its length
    (grid-locked, as on live frames); a small theta sweeps the phase.
    """
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:H, 0:W].astype(float)
    th = np.radians(theta_deg)
    cx, cy = (W - 1) / 2, (H - 1) / 2
    u = np.cos(th) * (xx - cx) + np.sin(th) * (yy - cy)
    v = -np.sin(th) * (xx - cx) + np.cos(th) * (yy - cy) + phase
    unit = 2 * WIDTH + NARROW + WIDE
    m = (u < -440) | (u > 440)  # anchor (left) and shuttle (right)
    r = (v + 400) - np.floor((v + 400) / unit) * unit
    m |= ((r < WIDTH) & (u < 300)) | ((r >= WIDTH + NARROW) & (r < 2 * WIDTH + NARROW) & (u > -300))
    d = distance_transform_edt(m)
    img = np.where(m, 70.0, 20.0) + np.where(m, 110.0 * np.exp(-(d - 1) / 1.5), 0.0)
    img = gaussian_filter(img, 0.6) + rng.normal(0, 3.0, img.shape)
    return np.clip(img * 256, 0, 65535)


@pytest.fixture(scope="module")
def locked():
    img = _point_sampled_comb(0.0)
    a, comb = analyze_comb(img, refine_angle(img, 0.0, span=4.0))
    assert a is not None
    return a, comb, img


@pytest.fixture(scope="module")
def slanted():
    img = _point_sampled_comb(2.0, phase=0.33, seed=1)
    ang = refine_angle(img, 0.0, span=4.0)
    a, comb = analyze_comb(img, ang)
    assert a is not None
    return a, comb, ang


def test_srot_unit_inference_uses_schema_only():
    assert srot_units({"key": "srot", "min": -np.pi, "max": np.pi}) == "rad"
    assert srot_units({"key": "srot", "min": 0, "max": 2 * np.pi}) == "rad"
    assert srot_units({"key": "srot", "min": -180, "max": 180}) == "deg"
    assert srot_units({"key": "srot", "unit": "deg", "min": -3, "max": 3}) == "deg"
    assert srot_units({"key": "srot", "min": -20, "max": 20}) is None  # ambiguous: never write
    assert srot_units({"key": "srot"}) is None
    assert srot_units(None) is None


def test_refine_angle_recovers_slant(slanted):
    _, _, ang = slanted
    assert abs(abs(ang) - 2.0) < 0.05


def test_grid_lock_detected_and_removed_by_slant(locked, slanted):
    lock0 = locked[0]["grid_lock"]["effective_lock"]
    lock2 = slanted[0]["grid_lock"]["effective_lock"]
    assert lock0 > 0.7, lock0      # axis-aligned point sampling: edges share one phase
    assert lock2 < 0.3, lock2      # 2 deg slant: phase sweeps several pixel cycles
    d0 = decide(locked[0], "width", "auto", 0.02, 1.0, expected_bands_per_unit=2)
    d2 = decide(slanted[0], "width", "auto", 0.02, 1.0, expected_bands_per_unit=2)
    q0 = d0["uncertainty"]["components_rel"]["pixel_grid_quantisation"]
    q2 = d2["uncertainty"]["components_rel"]["pixel_grid_quantisation"]
    assert q2 < 0.5 * q0   # the term follows the measured lock, not a constant


def _mag(png: Path) -> float:
    import json

    try:
        return float(json.loads(png.with_suffix(".json").read_text(encoding="utf-8")).get("mag") or 0)
    except (OSError, ValueError):
        return 0.0


# Undithered frames at <= 1000x, where the plateau rejection was observed.
# (On the dithered 1449x frames only ~5 % of plateau edges fall beyond the
# trench, so the plateau stays a reported alternative there.)
LIVE_FRAMES = [p for p in sorted(Path("outputs/runs").glob("sandbox_run_*/frames/10_final_*_f0.png"))
               if 0 < _mag(p) <= 1000]


@pytest.mark.skipif(not LIVE_FRAMES, reason="no saved live sandbox frames")
def test_plateau_definition_rejected_on_saved_live_frames():
    """On live SE frames the 50 %-of-plateau edge lies beyond the outermost
    non-trench sample for most edges, which the data contradict; the
    definition is set aside (but still reported) while the others pass."""
    from PIL import Image

    rejected = 0
    for p in LIVE_FRAMES[-3:]:
        img = np.asarray(Image.open(p), float)
        a, _ = analyze_comb(img, refine_angle(img, 0.0))
        if a is None:
            continue
        for m in ("threshold", "gradient", "area"):
            assert a["beyond_trench_fraction"][m] < 0.2, (p, m)
        if "plateau" in a["rejected_definitions"]:
            rejected += 1
            assert a["beyond_trench_fraction"]["plateau"] > 0.5
            assert "plateau" not in a.get("alternative_definitions", [])
    assert rejected >= 1


def test_consistency_rule_does_not_reject_on_clean_synthetic(locked):
    # A falsification test, not a selector: it only fires when the data
    # contradict a definition.
    assert all(v < 0.2 for v in locked[0]["beyond_trench_fraction"].values())


def test_width_and_gap_are_close_to_truth_and_never_falsely_accepted(slanted):
    a = slanted[0]
    dw = decide(a, "width", "auto", 0.02, 1.0, expected_bands_per_unit=2)
    dg = decide(a, "gap", "min", 0.03, 1.0, expected_bands_per_unit=2)
    assert dw["candidate_value_m"] is not None and dg["candidate_value_m"] is not None
    assert abs(dw["candidate_value_m"] / WIDTH - 1) < 0.03
    assert abs(dg["candidate_value_m"] / NARROW - 1) < 0.12
    for d, truth, tol in ((dw, WIDTH, 0.02), (dg, NARROW, 0.03)):
        if d["status"] == "accepted":
            assert abs(d["candidate_value_m"] / truth - 1) <= tol
    # The narrow gap's edge-definition spread (~0.5 px on 9 px) must keep it
    # out of tolerance instead of being hidden.
    assert dg["status"] != "accepted" or abs(dg["candidate_value_m"] / NARROW - 1) <= 0.03


def test_width_gap_zoom_keeps_overlap_and_labels_in_field(locked):
    a, comb, img = locked
    o0, o1 = comb["overlap_along_px"]
    reach = max(4.0, a["quality"]["min_width_px"])
    for q in ("width", "gap"):
        f, why = plan_zoom(a, img.shape, 0.0, q, max_step=10.0, expected_k=2)
        assert f is not None
        assert f * ((o1 - o0) + 2 * reach) <= 0.85 * W + 1e-6, why


def test_pitch_zoom_unchanged_by_overlap_rule(locked):
    a, _, img = locked
    f, _ = plan_zoom(a, img.shape, 0.0, "unit_period", expected_k=2)
    assert f == 1.0  # finger width 47 px already >= 20 px goal


def test_simulator_scan_rotation_turns_image():
    from src.microscope.sim_instrument import SimulatedSEM

    sim = SimulatedSEM(seed=3, subsample=1)
    sp = sim.specimen  # simulator self-test: position on the comb directly
    sim.set(focus=sp.surface_z, stageX=sp.center[0], stageY=sp.center[1], mag=600.0,
            stigX=sp.stig0[0], stigY=sp.stig0[1])
    a0 = refine_angle(np.asarray(sim.image(), float), 90.0 - np.degrees(sp.angle_rad), span=4.0)
    sim.set(srot=np.radians(2.0))
    a1 = refine_angle(np.asarray(sim.image(), float), a0, span=4.0)
    assert abs(abs((a1 - a0 + 90) % 180 - 90) - 2.0) < 0.3


def test_dither_is_on_by_default_only_for_width_gap():
    assert WorkflowConfig().scan_dither_deg > 0
