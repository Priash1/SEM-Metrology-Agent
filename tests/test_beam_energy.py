"""Regression tests for the narrow-gap beam-energy step and the reacquire stop.

The beam-energy change is sandbox-only, opt-in for the comb narrow-gap task,
bounded by the guard, verified against the control's own schema, and kept
only when the measured edge blur drops without charging or saturation.
"""

from __future__ import annotations

import functools

import pytest

import src.agent.autonomous as au
from src.agent.spec import default_mems_spec
from src.agent.workflow import WorkflowConfig, definition_limited_stop, hv_plan
from src.microscope.guard import (
    DEFAULT_CONTROLS, SafetyViolation, SandboxPolicy, SessionRegistry, beam_energy_policy,
)
from src.microscope.sim_instrument import SimulatedSEM

V_SCHEMA = {"key": "hv", "min": 200.0, "max": 30000.0, "unit": "V"}


# ----- schema verification -------------------------------------------------
def test_hv_plan_accepts_volt_schema_and_only_decreases():
    p = hv_plan(V_SCHEMA, 15000.0, 15000.0, 5.0)
    assert p == {"unit": "V", "start": 15000.0, "target": 5000.0, "min": 200.0, "max": 30000.0}
    assert "skip" not in hv_plan({"key": "hv", "min": 200, "max": 30000}, 15000, None, 5.0)


@pytest.mark.parametrize("spec,current,readout,why", [
    (None, 15000, 15000, "no hv control"),
    ({"key": "hv"}, 15000, 15000, "numeric range"),
    ({"key": "hv", "min": 0.2, "max": 30, "unit": "kV"}, 15, 15000, "not volts"),
    ({"key": "hv", "min": 0.2, "max": 30}, 15, 15000, "not volts"),          # ambiguous range
    ({"key": "hv", "min": 8000, "max": 30000, "unit": "V"}, 15000, 15000, "outside schema"),
    (V_SCHEMA, 15000, 10000, "inconsistent with readout"),
    (V_SCHEMA, 4000, 4000, "not below current"),
    (V_SCHEMA, None, 15000, "unknown"),
])
def test_hv_plan_skips_unless_schema_is_unambiguous(spec, current, readout, why):
    p = hv_plan(spec, current, readout, 5.0)
    assert "skip" in p and why in p["skip"]


def test_hv_plan_respects_guard_range():
    assert "guard range" in hv_plan(V_SCHEMA, 15000, 15000, 2.0)["skip"]


# ----- guard ---------------------------------------------------------------
def _registry():
    reg = SessionRegistry()
    reg.owned.add("sbx1")
    return reg


def test_default_guard_still_refuses_hv():
    assert "hv" not in DEFAULT_CONTROLS
    with pytest.raises(SafetyViolation):
        SandboxPolicy().check("POST", "/v1/sessions/sbx1/controls", {"values": {"hv": 5000.0}}, _registry())


def test_beam_energy_policy_is_bounded_and_keeps_every_other_rule():
    pol, reg = beam_energy_policy(), _registry()
    for ok in (5000.0, 3000.0, 15000.0):  # lower, and restore to the start
        assert pol.check("POST", "/v1/sessions/sbx1/controls", {"values": {"hv": ok}}, reg) == "write_controls"
    for bad in (30000.0, 15001.0, 2000.0, float("nan")):
        with pytest.raises(SafetyViolation):
            pol.check("POST", "/v1/sessions/sbx1/controls", {"values": {"hv": bad}}, reg)
    with pytest.raises(SafetyViolation):  # other controls are still denied
        pol.check("POST", "/v1/sessions/sbx1/controls", {"values": {"spot": 1.0}}, reg)
    with pytest.raises(SafetyViolation):  # automatic procedures still denied
        pol.check("POST", "/v1/sessions/sbx1/actions", {"name": "autoFocus"}, reg)
    with pytest.raises(SafetyViolation):  # foreign sessions still denied
        pol.check("POST", "/v1/sessions/other/controls", {"values": {"hv": 5000.0}}, reg)
    for path in ("/v1/runs", "/v1/runs/r1/submit", "/v1/challenges/c1/start"):
        with pytest.raises(SafetyViolation):  # scored operations unreachable
            pol.check("POST", path, {}, reg)


# ----- redundant reacquisition ----------------------------------------------
def _decision(failed, comps):
    checks = [{"check": c, "pass": False} for c in failed] + [{"check": "sampling_min_feature_px", "pass": True}]
    return {"checks": checks, "uncertainty": {"components_rel": comps}}


LIVE_GAP_COMPS = {"within_frame_precision": 0.0016, "edge_definition": 0.0208,
                  "subpixel_floor_assumed": 0.0098, "pixel_grid_quantisation": 0.0019,
                  "between_frame_repeatability": 0.0013}


def test_definition_limited_stop_matches_live_gap_case():
    d = _decision(["edge_definition_agreement_rel", "expanded_internal_uncertainty_rel"], LIVE_GAP_COMPS)
    assert definition_limited_stop(d, 1.027)        # live run: factor 1.03 -> stop
    assert not definition_limited_stop(d, 1.6)      # magnification can still improve


def test_definition_limited_stop_does_not_fire_for_other_failures():
    assert not definition_limited_stop(_decision(["sampling_min_feature_px"], LIVE_GAP_COMPS), 1.0)
    assert not definition_limited_stop(
        _decision(["edge_definition_agreement_rel", "within_frame_precision_rel"], LIVE_GAP_COMPS), 1.0)
    noisy = dict(LIVE_GAP_COMPS, between_frame_repeatability=0.03)  # repeatability dominates
    assert not definition_limited_stop(_decision(["expanded_internal_uncertainty_rel"], noisy), 1.0)
    assert not definition_limited_stop(_decision([], LIVE_GAP_COMPS), 1.0)


# ----- offline end-to-end ----------------------------------------------------
def _run(tmp_path, monkeypatch, quantity, selector, **sim_kwargs):
    made = []

    def factory(seed):
        sim = SimulatedSEM(seed=seed, subsample=1, **sim_kwargs)
        made.append(sim)
        return sim

    monkeypatch.setattr(au, "SimulatedSEM", factory)
    spec = default_mems_spec(quantity, selector)
    out = au.run_offline_demo(seed=3, spec=spec, root=tmp_path)
    import json
    result = json.loads((tmp_path / out["directory"] / "result.json").read_text(encoding="utf-8"))
    return result, made[0]


def _phase(result, name):
    return [p for p in result["phases"] if p["phase"] == name]


@pytest.mark.slow
def test_gap_beam_step_kept_when_blur_drops(tmp_path, monkeypatch):
    result, sim = _run(tmp_path, monkeypatch, "gap", "min", interaction_sigma_15kv_m=100e-9)
    (beam,) = _phase(result, "beam_energy")
    assert beam["kept"] and beam["hv_to"] == 5000.0
    assert beam["edge_sigma_after_px"] <= 0.9 * beam["edge_sigma_before_px"]
    assert sim.values["hv"] == 5000.0
    assert result["inspect"]["hv_schema"]["unit"] == "V"


@pytest.mark.slow
def test_gap_beam_step_reverted_on_charging(tmp_path, monkeypatch):
    result, sim = _run(tmp_path, monkeypatch, "gap", "min",
                       interaction_sigma_15kv_m=100e-9, charging_below_v=8000.0)
    (beam,) = _phase(result, "beam_energy")
    assert not beam["kept"] and "charging" in beam["problems"]
    assert sim.values["hv"] == 15000.0  # restored


@pytest.mark.slow
def test_width_task_never_touches_hv(tmp_path, monkeypatch):
    result, sim = _run(tmp_path, monkeypatch, "width", "auto", interaction_sigma_15kv_m=100e-9)
    assert not _phase(result, "beam_energy")
    assert sim.values["hv"] == 15000.0


def test_beam_step_defaults():
    assert WorkflowConfig().gap_beam_kv == 5.0
