"""Regression tests for failure modes observed in the live sandbox runs of 2026-12-17.

Runs: sandbox_run_20261217T130921_053095Z (width), ...131044_284565Z (gap),
...131150_954469Z (pitch). All three measured the folded spring instead of a
comb. The numbers below (candidate boxes, periods, scores) are copied from
those runs' result.json; no live image is needed.
"""

from __future__ import annotations

import numpy as np
import pytest

from src.agent.llm import StubAdvisor
from src.agent.spec import default_mems_spec, spec_from_challenge
from src.agent.workflow import Workflow, WorkflowConfig, plan_zoom
from src.detection.periodic_roi import Region
from src.measurement.decision import decide
from src.measurement.electrodes import analyze_bands, segment_bands

# Survey candidates of the live runs (302 x 1024 survey, 300x).
LIVE_SPRING = Region((406, 58, 339, 110), -0.049, 21.97, 1.6134)
LIVE_RIGHT_COMB = Region((832, 192, 192, 448), 0.024, 14.48, 1.1118)
LIVE_LEFT_COMB = Region((128, 192, 192, 512), -0.012, 14.50, 0.9749)


class _Ev:
    def candidates(self, *a, **k):
        pass


def _selector(llm) -> Workflow:
    wf = Workflow.__new__(Workflow)
    wf.cfg, wf.llm, wf.spec, wf.ev, wf.advice = WorkflowConfig(), llm, default_mems_spec(), _Ev(), []
    wf.phase = lambda *a, **k: None
    return wf


class _Frame:
    image = np.zeros((768, 1024), np.uint16)


@pytest.mark.parametrize("llm", [None, StubAdvisor()])
def test_tied_combs_do_not_hand_selection_to_the_higher_scoring_spring(llm):
    """Live root cause: two combs tied in rank, the advisor was consulted with
    every candidate and the stub picked the spring by raw score."""
    regions = [LIVE_SPRING, LIVE_RIGHT_COMB, LIVE_LEFT_COMB]
    wf = _selector(llm)
    choice = Workflow.select(wf, _Frame(), regions)
    assert choice in (1, 2)
    if llm is not None:
        assert wf.advice and 0 not in wf.advice[0]["offered"]


def test_excluded_candidate_is_never_reselected():
    regions = [LIVE_SPRING, LIVE_RIGHT_COMB, LIVE_LEFT_COMB]
    wf = _selector(StubAdvisor())
    assert Workflow.select(wf, _Frame(), regions, excluded=[1]) == 2


def _beams(n: int, width: int, gaps: list[int], rim: int = 4, interior: float = 0.3) -> np.ndarray:
    """Rendered rim-type beams (bright rims, dim interior), horizontal bands."""
    rows, y = [], 30
    image = np.full((60 + n * width + sum(gaps[i % len(gaps)] for i in range(n)), 400), 0.05)
    for i in range(n):
        image[y:y + width] = interior
        image[y:y + rim] = image[y + width - rim:y + width] = 1.0
        rows.append(y)
        y += width + gaps[i % len(gaps)]
    rng = np.random.default_rng(0)
    image = image + rng.normal(0, 0.01, image.shape)
    return np.clip(image * 40000 + 2000, 0, 65535).astype(np.uint16)


def test_single_population_spring_is_rejected_for_comb_tasks():
    """Live: equal beams (k=1). Width + gap = pitch exactly. The MEMS definitions
    (moving/fixed fingers, two gaps) require k=2, so this must not be accepted."""
    image = _beams(5, 31, [78])
    a = analyze_bands(image, (20, 10, 360, image.shape[0] - 20), 0.0)
    assert a["unit_cell"]["bands_per_unit"] == 1
    g = a["methods"]["gradient"]
    assert g["unit_period_px"] == pytest.approx(g["width_px"] + g["gap_px"], rel=0.01)
    for quantity, selector, tol in (("width", "auto", 0.02), ("gap", "min", 0.03), ("unit_period", "auto", 0.01)):
        d = decide(a, quantity, selector, tol, 82.5e-9, spectral_period_px=a["fourier_period_px"],
                   expected_bands_per_unit=2)
        assert d["status"] == "rejected"
        assert any("band type" in r for r in d["reasons"])


def test_interdigitated_comb_pitch_is_same_type_and_gap_is_the_narrower():
    """Live comb geometry (scaled): finger 30, narrow gap 18, wide gap 80 px."""
    image = _beams(9, 30, [18, 80])
    a = analyze_bands(image, (20, 10, 360, image.shape[0] - 20), 0.0)
    assert a["unit_cell"]["bands_per_unit"] == 2
    g = a["methods"]["gradient"]
    assert g["unit_period_px"] == pytest.approx(30 + 18 + 30 + 80, abs=1.0)
    gap = decide(a, "gap", "min", 0.03, 1e-7, spectral_period_px=a["fourier_period_px"],
                 expected_bands_per_unit=2)
    assert gap["value_px"] == pytest.approx(18, abs=0.7)


def test_robust_min_feature_ignores_a_single_junction_band():
    """Live: one irregular band at a spring junction set min_feature to 1.7 px."""
    image = _beams(7, 30, [70])
    image[int(30 + 3 * 100 + 12):int(30 + 3 * 100 + 18), :] = 2000  # split one band
    a = analyze_bands(image, (20, 10, 360, image.shape[0] - 20), 0.0)
    assert a["quality"]["min_feature_px"] > 20
    assert a["quality"]["min_feature_raw_px"] < a["quality"]["min_feature_px"]


def test_survey_merged_pairs_request_zoom_not_acceptance():
    """At 300x the live 2 um narrow gap (~5 px) is blurred above the floor and
    finger pairs merge; a repeat with more types than the task defines must
    trigger zooming, and the plan must zoom."""
    p = np.full(400, 0.05)
    for y in range(20, 380, 43):  # pair: finger 8, gap 5 (not to floor), finger 8
        p[y:y + 8] = 0.6
        p[y + 8:y + 13] = 0.25
        p[y + 13:y + 21] = 0.6
    bands, _, _ = segment_bands(p)
    assert all(b - a > 15 for a, b in bands)  # merged at this sampling
    analysis = {"methods": {"gradient": {"unit_period_px": 43.0, "adjacent_spacing_px": 43.0}},
                "primary_method": "gradient", "unit_cell": {"bands_per_unit": 1},
                "quality": {"min_feature_px": 5.0}}
    factor, why = plan_zoom(analysis, (768, 1024), 0.0, "gap")
    assert factor is not None and factor > 2


def test_official_mems_specs_require_two_finger_types():
    brief = ("Use one metrology algorithm across all 16 tasks. Measure the width of one electrode "
             "finger on the MEMS comb. Report the value in metres. The relative error must be at most 2%.")
    assert spec_from_challenge({"id": "w", "brief": brief}).bands_per_unit == 2
    grating = ("Measure the centre-to-centre pitch of adjacent teeth on a photonic grating coupler. "
               "The relative error must be at most 1%.")
    assert spec_from_challenge({"id": "g", "brief": grating}).bands_per_unit is None
