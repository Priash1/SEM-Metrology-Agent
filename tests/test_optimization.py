"""Regression tests for the action-budget optimisation of the live workflow."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from src.agent.spec import load_challenges, spec_for_task, spec_from_challenge
from src.agent.workflow import Workflow
from src.control.optics import _vertex, coarse_focus, peak_search, sharpness
from src.detection.periodic_roi import Region, normal_cycles
from src.measurement.electrodes import locate_edges, segment_bands
from src.microscope.budget import BudgetExceeded, BudgetGuard, BudgetLimits
from src.microscope.session import ManagedSession
from src.microscope.sim_instrument import SimulatedSEM

ROOT = Path(__file__).resolve().parents[1]
OFFICIAL = ROOT / "official_challenges.json"


def _session(seed: int = 1, accounting: str = "conservative", actions: int = 180) -> tuple[ManagedSession, SimulatedSEM]:
    sim = SimulatedSEM(seed=seed)
    budget = BudgetGuard(BudgetLimits(actions=actions, accounting=accounting))
    return ManagedSession(sim, budget, None), sim


# ----- accounting ----------------------------------------------------------
def test_documented_accounting_charges_writes_per_key_and_no_wait_actions():
    g = BudgetGuard(BudgetLimits(accounting="documented"))
    g.charge_write(2)
    g.charge_wait(1.6)
    assert g.actions == 2 and g.waits == 1
    assert g.eval_cost(1) == 1
    c = BudgetGuard(BudgetLimits())
    assert c.limits.accounting == "conservative" and c.eval_cost(1) == 2
    with pytest.raises(ValueError):
        BudgetLimits(accounting="free")


def test_server_counter_still_wins_over_documented_local_count():
    g = BudgetGuard(BudgetLimits(accounting="documented", actions=100, reserve_fraction=0.1))
    g.note_server({"actions_used": 95})
    assert g.effective_actions() == 95
    with pytest.raises(BudgetExceeded):
        g.charge_write(1)


# ----- optimiser -------------------------------------------------------------
def test_vertex_uses_only_bracketing_points():
    xs = np.array([0.0098, 0.0100, 0.0102, 0.0112])
    ys = np.exp(-((xs - 0.01001) / 1e-4) ** 2)
    ys[-1] = 0.6  # far point (initial setting) off the Gaussian core
    assert abs(_vertex(xs, ys) - 0.01001) < 3e-6
    assert _vertex(np.array([1.0, 2.0, 3.0]), np.array([1.0, 2.0, 3.0])) is None


def test_sharpness_decreases_monotonically_away_from_focus():
    sim = SimulatedSEM(seed=1)
    sp = sim.specimen
    sim.set(stageX=sp.center[0], stageY=sp.center[1], mag=1400, stigX=sp.stig0[0], stigY=sp.stig0[1])
    scores = []
    for dz in (0, 20e-6, 60e-6, 150e-6, 300e-6, 600e-6):
        sim.set(focus=sp.surface_z + dz)
        scores.append(sharpness(sim.image()))
    assert all(a >= b * 0.98 for a, b in zip(scores, scores[1:])), scores


def test_peak_search_is_bounded_and_reuses_base_frame():
    session, sim = _session(2)
    sp = sim.specimen
    sim.set(stageX=sp.center[0], stageY=sp.center[1], mag=1400, stigX=sp.stig0[0], stigY=sp.stig0[1],
            focus=sp.surface_z + 30e-6)
    base = sharpness(sim.image())
    before = session.budget.actions
    r = peak_search(session, "focus", sp.surface_z + 30e-6, 40e-6, base_score=base, max_evals=4)
    assert r.evaluations <= 4
    assert session.budget.actions - before <= 4 * 2 + 1
    assert abs(r.best - sp.surface_z) < 15e-6


def test_peak_search_respects_reserve_before_each_evaluation():
    session, sim = _session(2, actions=20)
    usable = session.budget.remaining()["actions"]
    r = peak_search(session, "focus", 0.0100, 40e-6, base_score=1.0, max_evals=10,
                    reserve_actions=int(usable) - 3)
    assert r.evaluations <= 1 and r.stopped in ("budget_reserve", "converged", "max_evals")


def test_coarse_focus_from_far_start_with_prior():
    session, sim = _session(4)
    sp = sim.specimen
    sim.set(stageX=sp.center[0], stageY=sp.center[1])
    first = sim.image()
    ro = sim.readouts()
    r = coarse_focus(session, ro, float(sim.values["focus"]), sharpness(first), max_evals=7)
    assert r.evaluations <= 7
    assert abs(r.best - sp.surface_z) < 0.5 * 2 * ro["pixel"] / 4e-3 + 60e-6


# ----- segmentation and selection ----------------------------------------------
def test_twin_rim_beams_segment_as_whole_bands():
    x = np.arange(400, dtype=float)
    p = np.zeros_like(x)
    for start in (40, 140, 240):  # beam 60 px wide, gaps 40 px
        p[start:start + 60] = 0.35  # dim interior
        p[start:start + 4] = p[start + 56:start + 60] = 1.0  # bright rims
    bands, low, high = segment_bands(p)
    assert len(bands) == 3
    assert all(50 <= b - a <= 66 for a, b in bands)
    edges = locate_edges(p, bands, low, high)
    widths = [r - l for l, r in edges["edges"]["gradient"]]
    assert np.allclose(widths, 60, atol=1.5)


def test_selection_prefers_many_repeats_over_short_strong_pattern():
    spring = Region((400, 60, 340, 110), 0.0, 22.0, 0.70)  # ~5 periods along the normal
    comb = Region((830, 190, 190, 510), 0.0, 14.5, 0.55)  # ~35 periods
    assert normal_cycles(comb) > 6 * normal_cycles(spring)
    wf = Workflow.__new__(Workflow)
    assert Workflow.rank(wf, comb) > Workflow.rank(wf, spring)


def test_sim_stage_convention_matches_official_documentation():
    sim = SimulatedSEM(seed=1)
    sp = sim.specimen
    sim.set(stageX=sp.center[0], stageY=sp.center[1], focus=sp.surface_z, mag=600)
    a = sim.image().astype(float)
    p = sim.readouts()["pixel"]
    sim.set(stageX=sp.center[0] + 20 * p, stageY=sp.center[1] + 10 * p)
    b = sim.image().astype(float)
    # Increasing stageX moves content right, increasing stageY moves it down.
    best = max(((dx, dy) for dx in (-20, 20) for dy in (-10, 10)),
               key=lambda d: np.corrcoef(np.roll(a, d, axis=(1, 0))[40:-40, 40:-40].ravel(),
                                         b[40:-40, 40:-40].ravel())[0, 1])
    assert best == (20, 10)


# ----- official specifications -----------------------------------------------
@pytest.mark.skipif(not OFFICIAL.exists(), reason="official challenge listing not present")
def test_official_mems_specs_parse_with_correct_definitions():
    width = spec_for_task(str(OFFICIAL), "um-mems-width")
    pitch = spec_for_task(str(OFFICIAL), "um-mems-pitch")
    gap = spec_for_task(str(OFFICIAL), "um-mems-gap")
    assert (width.quantity, width.tolerance_rel, width.specimen) == ("width", 0.02, "soimems")
    assert (pitch.quantity, pitch.tolerance_rel) == ("unit_period", 0.01)
    assert (gap.quantity, gap.selector, gap.tolerance_rel) == ("gap", "min", 0.03)
    for s in (width, pitch, gap):
        assert s.executable and s.budget.actions == 180 and s.budget.wall_s == 600
    entries = load_challenges(str(OFFICIAL))
    assert len(entries) == 16
    blocked = {e["id"] for e in entries if not spec_from_challenge(e).executable}
    assert {"um-tilt-height", "um-pic-grating-duty", "um-pic-cladding", "um-asic-pad",
            "um-lens-diameter", "um-asic-m1-width"} <= blocked


def test_brief_tolerance_and_wording_without_listing():
    entry = {"id": "x", "specimen": "soimems", "budget": {"time": 600, "actions": 180},
             "brief": "Use one metrology algorithm across all 16 tasks. Measure the narrower of the "
                      "two gaps beside a moving MEMS electrode finger. Report the value in metres. "
                      "The relative error must be at most 3%. The microscope starts far from the "
                      "stage centre with severe column misalignment, defocus, tilt and scan rotation."}
    s = spec_from_challenge(entry)
    assert (s.quantity, s.selector, s.tolerance_rel, s.executable) == ("gap", "min", 0.03, True)


def test_worst_case_action_bound_below_target_and_reserve():
    from src.agent.workflow import WorkflowConfig, worst_case_actions

    cfg = WorkflowConfig()
    conservative = worst_case_actions(cfg, eval_cost=2, write_cost_1=1, wait_cost=1)
    documented = worst_case_actions(cfg, eval_cost=1, write_cost_1=1, wait_cost=0)
    usable = 180 * (1 - BudgetLimits().reserve_fraction)
    # Structural bound from the caps stays inside the guard's usable budget;
    # optional phases additionally stop at the soft cap (~100-120 actions).
    assert conservative["total"] < usable
    assert cfg.soft_action_cap <= 120 < usable
    assert documented["total"] < conservative["total"]
