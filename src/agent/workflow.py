"""Autonomous sandbox-only measurement workflow (one recipe for all tasks).

survey -> candidates -> select -> centre -> magnification -> focus ->
stigmation -> fresh frames -> quality/calibration -> geometry -> edges ->
multi-method measurement -> validation -> SI result -> evidence.

Every numerical step is deterministic. An optional LLM advisor may pick
between ambiguous candidates and review evidence, but it cannot change any
number, override a rejection, or issue instrument commands.
"""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass, replace
from math import hypot, isclose
from pathlib import Path
from typing import Any

import numpy as np

from src.agent.spec import TaskSpec
from src.control.optics import coarse_focus, fine_focus, optimize_stigmation, sharpness, stage_delta
from src.detection.periodic_roi import Region, find_regions, normal_cycles
from src.measurement.comb import analyze_comb, frame_box, refine_angle
from src.measurement.decision import decide
from src.measurement.electrodes import analyze_bands
from src.microscope.budget import BudgetExceeded
from src.microscope.guard import BEAM_ENERGY_BOUNDS_V, SafetyViolation
from src.microscope.image_acquisition import Frame
from src.microscope.session import InstrumentError, ManagedSession, acquire_frame
from src.utils.evidence import Evidence

REQUIRED_CONTROLS = ("mag", "focus", "stageX", "stageY")


@dataclass(frozen=True)
class WorkflowConfig:
    target_period_px: float = 110.0  # legacy single-step zoom target (unused by run())
    intermediate_period_px: float = 40.0  # first zoom: dominant Fourier period -> ~40 px
    min_feature_goal_px: float = 20.0
    max_reacquire: int = 2
    final_frames: int = 3  # fresh frames per measurement attempt (2 when budget is tight)
    stigmation: bool = True
    ambiguity_ratio: float = 0.8  # second/first candidate rank triggering advice
    max_reacquire_zoom: float = 2.0  # never jump magnification by more than this on a retry
    max_zoom_step: float = 3.0  # planned zoom step limit (target tracking stays reliable)
    plan_steps: int = 2  # quality-driven zoom steps after the intermediate zoom
    coarse_focus_evals: int = 7
    fine_focus_evals: int = 4
    stig_evals_per_axis: int = 4
    refocus_after_stig_gain: float = 0.10  # refocus only if stigmation gained more
    max_recoveries: int = 1  # zoom-out recoveries when the target leaves the field
    soft_action_cap: int = 120  # optional phases (planned zoom, reacquire) stop here;
    #                             the BudgetGuard reserve remains the hard limit
    scan_dither_deg: float = 2.0  # comb width/gap: slanted-edge scan rotation (0 = off)
    gap_beam_kv: float = 5.0  # comb narrow gap: lower beam energy to shrink SE edge spread (0 = off)


# Quantity-specific acquisition goals. Period-type quantities need many repeat
# units (precision of the repeat, unit-cell identification); width and gap need
# pixels across the feature (edge-location precision relative to tolerance).
ACQUISITION_GOALS = {
    "unit_period": {"min_units": 3.5, "feature_px": 20.0},
    "adjacent_spacing": {"min_units": 3.5, "feature_px": 20.0},
    "width": {"min_units": 3.2, "feature_px": 35.0},  # >= 6 complete bands for k = 2
    "gap": {"min_units": 3.2, "feature_px": 35.0},
}


def normal_extent_px(shape: tuple[int, int], angle_deg: float, margin: float = 0.9) -> float:
    """Usable field extent along the band normal (same convention as normal_cycles)."""
    h, w = shape
    a = np.radians(angle_deg)
    return margin * (abs(np.sin(a)) * w + abs(np.cos(a)) * h)


def srot_units(spec: dict[str, Any] | None) -> str | None:
    """Angular unit of the scan-rotation control, from its own schema only.

    An explicit unit field wins. Otherwise the range decides: a maximum of
    at most 2 pi + slack is radians, at least 90 is degrees. Anything else is
    ambiguous and the caller must not write the control.
    """
    if not spec:
        return None
    unit = str(spec.get("unit") or spec.get("units") or "").strip().lower()
    if unit in ("rad", "radian", "radians"):
        return "rad"
    if unit in ("deg", "degree", "degrees", "\u00b0"):
        return "deg"
    hi, lo = spec.get("max"), spec.get("min")
    span = max(abs(v) for v in (hi, lo) if isinstance(v, (int, float))) if any(
        isinstance(v, (int, float)) for v in (hi, lo)) else None
    if span is None:
        return None
    if span <= 2 * np.pi + 0.05:
        return "rad"
    if span >= 90:
        return "deg"
    return None


HV_GUARD_RANGE_V = BEAM_ENERGY_BOUNDS_V


def hv_plan(spec: dict[str, Any] | None, current: Any, readout_v: Any, target_kv: float) -> dict[str, Any]:
    """Validate a beam-energy change against the control's own schema.

    Returns {"skip": reason} unless every condition holds: numeric range,
    unit volts (explicit, or a range reaching >= 1000), current setting
    consistent with the hv readout, target inside the schema range and the
    guard range, and the target below the current energy (only decreases).
    """
    if not spec:
        return {"skip": "no hv control in schema"}
    lo, hi = spec.get("min"), spec.get("max")
    if not all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in (lo, hi)):
        return {"skip": "hv schema has no numeric range"}
    unit = str(spec.get("unit") or spec.get("units") or "").strip().lower()
    if unit not in ("v", "volt", "volts") and not (unit == "" and hi >= 1000):
        return {"skip": f"hv unit not volts (unit={unit!r}, max={hi})"}
    try:
        current = float(current)
    except (TypeError, ValueError):
        return {"skip": "current hv setting unknown"}
    if isinstance(readout_v, (int, float)) and not isclose(float(readout_v), current, rel_tol=0.02):
        return {"skip": f"hv setting {current} inconsistent with readout {readout_v}"}
    target = 1000.0 * float(target_kv)
    if not (lo <= target <= hi):
        return {"skip": f"target {target} V outside schema range [{lo}, {hi}]"}
    if not (HV_GUARD_RANGE_V[0] <= target <= HV_GUARD_RANGE_V[1]):
        return {"skip": f"target {target} V outside guard range {HV_GUARD_RANGE_V}"}
    if target >= current:
        return {"skip": f"target {target} V not below current {current} V"}
    return {"unit": "V", "start": current, "target": target, "min": lo, "max": hi}


def definition_limited_stop(decision: dict[str, Any], factor: float | None) -> bool:
    """True when reacquiring at the same conditions cannot change the verdict.

    All failed checks are the edge-definition agreement and/or the expanded
    uncertainty, the edge-definition term is the largest uncertainty
    component, and the zoom plan cannot change the magnification.
    """
    failed = {c["check"] for c in decision.get("checks", []) if not c["pass"]}
    if not failed or not failed <= {"edge_definition_agreement_rel", "expanded_internal_uncertainty_rel"}:
        return False
    comps = (decision.get("uncertainty") or {}).get("components_rel") or {}
    comps = {k: v for k, v in comps.items() if isinstance(v, (int, float))}
    if not comps or max(comps, key=comps.get) != "edge_definition":
        return False
    return factor is None or 0.87 < factor < 1.15


def plan_zoom(analysis: dict[str, Any] | None, shape: tuple[int, int], angle_deg: float,
              quantity: str, max_step: float = 3.0,
              expected_k: int | None = None) -> tuple[float | None, str]:
    """Magnification factor from the measured geometry of the current frame.

    Keeps at least ``min_units`` repeat units across the field and aims for
    ``feature_px`` pixels across the narrowest population. Returns None when
    the geometry is unknown. For a comb task (``expected_k`` = 2) whose
    fingers are not yet separated by connectivity, zoom in as far as the
    repeat-count limit and the step limit allow.
    """
    if not analysis:
        return None, "no analysis"
    goals = ACQUISITION_GOALS.get(quantity, ACQUISITION_GOALS["width"])
    summary = analysis["methods"].get(analysis["primary_method"]) or {}
    k = analysis["unit_cell"].get("bands_per_unit")
    unit = summary.get("unit_period_px") if k else None
    if not unit:  # repeat unit unknown: bound it from the spacing (assume up to 2 types)
        spacing = summary.get("adjacent_spacing_px") or analysis.get("fourier_period_px")
        if not spacing:
            return None, "no period estimate"
        unit = 2 * spacing
    feature = analysis["quality"]["min_feature_px"]
    extent = normal_extent_px(shape, angle_deg)
    max_factor = extent / (goals["min_units"] * unit)  # keep enough repeats
    comb = analysis.get("comb")
    if expected_k == 2 and comb is None:
        if max_factor < 1.15:
            return 1.0, f"comb not resolved, but no zoom room ({extent / unit:.1f} repeats)"
        return (float(np.clip(max_factor, 1.0, max_step)),
                "comb fingers not separated by connectivity yet -> zoom in "
                f"(repeats {extent / unit:.1f}, keep >= {goals['min_units']})")
    if comb is not None and quantity == "unit_period" and analysis["quality"].get("min_width_px"):
        feature = analysis["quality"]["min_width_px"]  # centres: finger width matters
    elif comb is not None and comb.get("merged_pairs"):
        feature = min(feature, 2.0)  # fingers split only by connectivity: gap unresolved
    if comb is not None and quantity in ("width", "gap"):
        # Width/gap are measured only inside the overlap, and the moving/fixed
        # labels need the fingers to visibly continue past both overlap ends.
        # Keep (overlap + 2 * reach) inside 85 % of the field along the fingers.
        o0, o1 = comb["overlap_along_px"]
        reach = max(4.0, float(analysis["quality"].get("min_width_px") or 0.0))
        h, w = shape
        a = np.radians(angle_deg)
        along_extent = abs(np.cos(a)) * w + abs(np.sin(a)) * h
        need = (o1 - o0) + 2 * reach
        if need > 0:
            max_factor = min(max_factor, 0.85 * along_extent / need)
    want = goals["feature_px"] / max(feature, 1e-6)
    if max_factor < 0.87:
        factor, why = max_factor, f"too few repeats ({extent / unit:.1f} < {goals['min_units']})"
    elif want <= 1.0:
        return 1.0, f"resolution goal met ({feature:.1f} px >= {goals['feature_px']:.0f})"
    else:
        factor = min(want, max_factor)
        why = (f"feature {feature:.1f} px -> goal {goals['feature_px']:.0f} px, "
               f"repeats {extent / unit:.1f} (keep >= {goals['min_units']})")
    return float(np.clip(factor, 1 / max_step, max_step)), why


def worst_case_actions(cfg: "WorkflowConfig", eval_cost: int, write_cost_1: int, wait_cost: int) -> dict[str, int]:
    """Upper bound on locally counted actions implied by the optimiser caps.

    Every optimiser step is one write plus one fresh frame (``eval_cost``);
    each search may end with one extra write to the fitted value. Coarse
    focus may also widen twice on a flat score floor, which is included in
    its evaluation cap.
    """
    move = 2 * write_cost_1 + wait_cost  # stageX + stageY, one frame
    zoom = write_cost_1 + wait_cost
    search = lambda n: n * eval_cost + write_cost_1  # noqa: E731
    fine = search(cfg.fine_focus_evals) + wait_cost
    stig = 2 * search(cfg.stig_evals_per_axis) + wait_cost
    refocus = search(3) + wait_cost
    zoom_step = zoom + move + fine
    retry = max(zoom_step, fine + refocus)  # retries never repeat stigmation
    parts = {
        "survey_frame": wait_cost,
        "coarse_focus": search(cfg.coarse_focus_evals) + wait_cost,
        "centre": 2 * move,
        "intermediate_zoom": zoom_step - fine,
        "optimise": fine + stig + refocus,
        "planned_zoom": cfg.plan_steps * zoom_step,
        "recovery": cfg.max_recoveries * (2 * zoom + move),
        "final_frames": cfg.final_frames * wait_cost,
        "scan_dither": (2 * write_cost_1 + wait_cost) if cfg.scan_dither_deg else 0,
        # A gap beam-energy step replaces all reacquisitions (never both):
        # hv write + frame, 3-eval refocus, 2 x 3-eval stigmation, refocus,
        # probe frames, one restoring write.
        "reacquire_or_beam": max(
            cfg.max_reacquire * (retry + cfg.final_frames * wait_cost),
            (2 * write_cost_1 + 3 * wait_cost + 4 * search(3)) if cfg.gap_beam_kv else 0),
    }
    parts["total"] = sum(parts.values())
    return parts


class WorkflowAbort(RuntimeError):
    pass


def b_eval(wf: "Workflow") -> int:
    return wf.s.budget.eval_cost(1)


def _regions(image: np.ndarray) -> list[Region]:
    try:
        return find_regions(image)
    except ValueError:
        return []


def _in_box_pt(pt: tuple[float, float], box: tuple[int, int, int, int]) -> bool:
    x, y, w, h = box
    return x <= pt[0] <= x + w and y <= pt[1] <= y + h


def _center_of(region: Region) -> tuple[float, float]:
    x, y, w, h = region.box
    return x + (w - 1) / 2, y + (h - 1) / 2


def _match(regions: list[Region], ref: Region, predictions: list[tuple[float, float]], scale: float = 1.0) -> Region | None:
    """Re-identify the target: similar orientation/period, nearest a prediction."""
    best, best_d = None, float("inf")
    for r in regions:
        dang = abs((r.angle_deg - ref.angle_deg + 90) % 180 - 90)
        if dang > 12 or not 0.6 < r.period_px / (ref.period_px * scale) < 1.6:
            continue
        cx, cy = _center_of(r)
        d = min(hypot(cx - px, cy - py) for px, py in predictions)
        if d < best_d:
            best, best_d = r, d
    return best


def _full_field(shape: tuple[int, int], ref: Region, scale: float) -> Region:
    h, w = shape
    mx, my = int(0.05 * w), int(0.05 * h)
    return Region((mx, my, w - 2 * mx, h - 2 * my), ref.angle_deg, ref.period_px * scale, 0.0)


def choose_analysis(image: np.ndarray, regions: list[Region], ref: Region | None,
                    polarity: str = "bright", expected_k: int | None = None) -> tuple[dict[str, Any], Region]:
    """Analyse candidate boxes and keep the one resolving the most bands.

    Candidates: detected regions (largest repeat count first), then the
    central full field at the reference orientation. Rim-dominated SE
    contrast can make the detector return small harmonic tiles; the full
    field of a centred target is then the better measurement box.

    Comb tasks (``expected_k`` = 2) first try the connectivity analysis:
    the finger overlap is located and moving/fixed fingers are identified by
    their attachment side; only that overlap is measured.
    """
    if expected_k == 2:
        angle_src = ref if ref is not None else (max(regions, key=lambda r: r.score) if regions else None)
        if angle_src is not None:
            comb_a, _ = analyze_comb(image, angle_src.angle_deg, polarity)
            if comb_a is not None:
                unit = comb_a["methods"][comb_a["primary_method"]].get("unit_period_px") or angle_src.period_px
                return comb_a, Region(frame_box(image.shape), angle_src.angle_deg, float(unit), angle_src.score)
    if ref is not None:
        # The target is centred and its orientation is known: only regions
        # with the same orientation that cover the field centre qualify
        # (otherwise a neighbouring structure, e.g. the spring, could be
        # measured instead).
        h, w = image.shape
        regions = [r for r in regions
                   if abs((r.angle_deg - ref.angle_deg + 90) % 180 - 90) <= 12
                   and _in_box_pt(((w - 1) / 2, (h - 1) / 2), r.box)]
    ordered = sorted(regions, key=lambda r: r.score * np.sqrt(max(normal_cycles(r), 1.0)), reverse=True)
    angle_ref = ref if ref is not None else (ordered[0] if ordered else None)
    if angle_ref is None:
        raise WorkflowAbort("No orientation available for measurement.")
    candidates = ordered[:3] + [_full_field(image.shape, angle_ref, 1.0)]
    best, best_region, errors = None, None, []
    for region in candidates:
        try:
            a = analyze_bands(image, region.box, region.angle_deg, polarity=polarity)
        except ValueError as exc:
            errors.append(str(exc))
            continue
        def key(x):  # matching repeat structure first, then more bands
            return (expected_k is None or x["unit_cell"]["bands_per_unit"] == expected_k, x["n_bands"])
        if best is None or key(a) > key(best):
            best, best_region = a, region
        if key(a) >= (True, 6) and region is not candidates[-1]:
            break
    if best is None:
        raise WorkflowAbort(f"Measurement failed: {errors[0] if errors else 'no candidate'}")
    return best, best_region


class Workflow:
    def __init__(self, session: ManagedSession, spec: TaskSpec, out_dir: Path,
                 llm: Any = None, config: WorkflowConfig | None = None) -> None:
        self.s = session
        self.spec = spec
        self.ev = Evidence(out_dir)
        self.llm = llm
        self.cfg = config or WorkflowConfig()
        self.phases: list[dict[str, Any]] = []
        self.focus_history: list[dict[str, Any]] = []
        # Official semtwin docs: increasing stageX moves content right and
        # stageY moves it down, so centring uses -(u - cx) * pixel on both
        # axes. Still verified on the first move.
        self.signs = [-1, -1]
        self.signs_verified = [False, False]
        self.recoveries = 0
        self.target_try = 0
        self.beam_step_done = False
        self.advice: list[dict[str, Any]] = []
        self._t0 = time.monotonic()

    # ----- helpers ---------------------------------------------------------
    def phase(self, name: str, **info: Any) -> None:
        entry = {"phase": name, "t_wall_s": round(time.monotonic() - self._t0, 2),
                 "actions": self.s.budget.effective_actions(), **info}
        self.phases.append(entry)
        self.s.record("phase", **entry)

    def controls(self) -> dict[str, Any]:
        return self.s.state()["controls"]

    def final_reserve(self) -> int:
        """Actions kept for the mandatory end: final frames plus one write."""
        b = self.s.budget
        return b.wait_cost() * self.cfg.final_frames + b.write_cost(1)

    def optional_affordable(self, actions: int) -> bool:
        """Optional work must fit both the guard (with reserve) and the soft cap."""
        within_soft = self.s.budget.effective_actions() + actions <= self.cfg.soft_action_cap
        return within_soft and self.s.budget.can_afford(actions=actions)

    def rank(self, region: Region) -> float:
        """Periodicity score weighted by how many repeats the region spans."""
        return region.score * float(np.sqrt(max(normal_cycles(region), 1.0)))

    def move_by(self, dx: float, dy: float) -> None:
        c = self.controls()
        self.s.set(stageX=float(c["stageX"]) + dx, stageY=float(c["stageY"]) + dy)

    # ----- steps -------------------------------------------------------------
    def inspect(self) -> dict[str, Any]:
        schema = self.s.schema()
        state = self.s.state()
        keys = {c["key"] for c in schema.get("controls", [])}
        missing = [k for k in REQUIRED_CONTROLS if k not in keys or k in self.spec.locked]
        if missing:
            raise WorkflowAbort(f"Required manual controls unavailable or locked: {missing}")
        ro = state["readouts"]
        if ro.get("touchAlarm"):
            raise WorkflowAbort("Touch alarm active at start; not moving anything.")
        if ro.get("beam") is False or ro.get("vacuum") not in (None, "vac"):
            raise WorkflowAbort("Beam off or chamber not under vacuum; not changing instrument state.")
        srot = next((c for c in schema.get("controls", []) if c.get("key") == "srot"), None)
        hv = next((c for c in schema.get("controls", []) if c.get("key") == "hv"), None)
        info = {"controls": sorted(keys), "actions": schema.get("actions", []),
                "srot_schema": None if srot is None else {
                    k: srot.get(k) for k in ("min", "max", "unit", "units", "step") if k in srot},
                "hv_schema": None if hv is None else {
                    k: hv.get(k) for k in ("min", "max", "unit", "units", "step", "value") if k in hv},
                "hv_readout": ro.get("hv"), "landing_readout": ro.get("landing"),
                "start_mag": ro.get("mag"), "start_focus": ro.get("focus"),
                "stage_wd": (ro.get("stage") or {}).get("wd"), "clock": self.s.clock}
        self.phase("inspect", **{k: v for k, v in info.items() if k != "controls"})
        return info

    def survey(self) -> tuple[Frame, list[Region]]:
        first = acquire_frame(self.s)
        self.ev.frame("01_survey_initial", first)
        self.phase("survey_initial", sharpness=sharpness(first.image), pixel_m=first.pixel_size_m)
        base = sharpness(first.image)
        # Reserve: navigation (~2 moves + zoom) and the mandatory end.
        nav = 3 * self.s.budget.eval_cost(2)
        result = coarse_focus(self.s, first.readouts, float(self.controls()["focus"]), base,
                              max_evals=self.cfg.coarse_focus_evals,
                              reserve_actions=nav + self.final_reserve())
        self.focus_history += result.history
        frame = result.frame or acquire_frame(self.s)
        self.ev.frame("02_survey_focused", frame)
        regions = _regions(frame.image)
        self.phase("survey_focused", focus_m=result.best, fitted=result.fitted,
                   evaluations=result.evaluations, stopped=result.stopped,
                   sharpness=sharpness(frame.image), candidates=len(regions))
        if not regions:
            raise WorkflowAbort("No sustained periodic structure found in the focused survey.")
        return frame, regions

    def select(self, frame: Frame, regions: list[Region], excluded: list[int] | None = None) -> int:
        ranks = [self.rank(r) for r in regions]
        ranked = sorted((i for i in range(len(regions)) if i not in (excluded or [])),
                        key=lambda i: ranks[i], reverse=True)
        choice = ranked[0]
        reason = "highest periodicity score x sqrt(repeats along the normal)"
        # The advisor may only choose among near-tied top candidates (never a
        # clearly lower-ranked one), and it sees the deterministic rank.
        tied = [i for i in ranked if ranks[i] >= self.cfg.ambiguity_ratio * ranks[ranked[0]]]
        if len(tied) > 1 and self.llm is not None:
            subset = [asdict(regions[i]) | {"rank": ranks[i], "repeats": normal_cycles(regions[i])}
                      for i in tied]
            advice = self.llm.select_target(subset, self.spec.to_dict(), frame.image)
            self.advice.append({"checkpoint": "select_target", "offered": tied, **advice})
            pick = advice.get("candidate")
            if isinstance(pick, int) and 0 <= pick < len(tied):
                choice = tied[pick]
                reason = f"advisor among tied top candidates {tied}: {advice.get('reason', '')}"[:300]
        self.ev.candidates("03_survey_candidates", frame, [asdict(r) for r in regions], choice)
        self.phase("select", candidate=choice, reason=reason,
                   period_px=regions[choice].period_px, angle_deg=regions[choice].angle_deg,
                   ranks=[round(r, 3) for r in ranks])
        return choice

    def center(self, frame: Frame, target: Region, iterations: int = 2,
               tolerance: float = 0.06) -> tuple[Frame, Region]:
        h, w = frame.image.shape
        for it in range(iterations):
            u, v = _center_of(target)
            off = np.array([u - (w - 1) / 2, v - (h - 1) / 2])
            if np.all(np.abs(off) <= [tolerance * w, tolerance * h]):
                break
            # Signs come from the official documentation, so the full move is
            # made at once; the observed shift still verifies them.
            move = off
            dx, dy = stage_delta(frame, (w - 1) / 2 + move[0], (h - 1) / 2 + move[1], tuple(self.signs))
            self.move_by(dx, dy)
            new = acquire_frame(self.s)
            regions = _regions(new.image)
            right = (u - move[0], v - move[1])
            candidates = [right] + [
                (u + move[0] * fx, v + move[1] * fy) for fx, fy in ((1, -1), (-1, 1), (1, 1))
            ]
            found = _match(regions, target, candidates)
            if found is None:
                new, found = self.recover(new, target)
            nu, nv = _center_of(found)
            for axis, (old, new_c, mv) in enumerate(((u, nu, move[0]), (v, nv, move[1]))):
                if abs(mv) < 15 or self.signs_verified[axis]:
                    continue
                observed = new_c - old
                if observed * -mv < 0:  # moved the wrong way
                    self.signs[axis] *= -1
                self.signs_verified[axis] = bool(abs(abs(observed) - abs(mv)) < 0.5 * abs(mv))
            frame, target = new, found
            self.phase("center", iteration=it, offset_px=[float(off[0]), float(off[1])],
                       signs=list(self.signs), verified=list(self.signs_verified))
        return frame, target

    def recover(self, frame: Frame, target: Region) -> tuple[Frame, Region]:
        """Target left the field: zoom out, re-find a matching pattern, return to the mag.

        Bounded (``max_recoveries``) and budget-checked; aborts otherwise.
        """
        b = self.s.budget
        cost = 2 * (b.write_cost(1) + b.wait_cost()) + 2 * b.write_cost(1) + b.wait_cost()
        if self.recoveries >= self.cfg.max_recoveries or not b.can_afford(actions=cost + self.final_reserve()):
            raise WorkflowAbort("Lost the target after a stage move (no recovery budget).")
        self.recoveries += 1
        mag = float(frame.readouts["mag"])
        low = max(mag / 3.0, float(self.s.controls()["mag"].get("min", mag / 3.0)))
        self.s.set(mag=low)
        wide = acquire_frame(self.s)
        scale = float(wide.readouts["mag"]) / mag
        regions = _regions(wide.image)
        h, w = wide.image.shape
        found = _match(regions, target, [((w - 1) / 2, (h - 1) / 2)], scale=scale)
        if found is None and regions:
            # Period may be a different harmonic at this scale: take the
            # periodic region with matching orientation nearest the centre.
            same = [r for r in regions if abs((r.angle_deg - target.angle_deg + 90) % 180 - 90) <= 12]
            if same:
                found = min(same, key=lambda r: hypot(*(np.array(_center_of(r)) - [(w - 1) / 2, (h - 1) / 2])))
        if found is None:
            raise WorkflowAbort("Lost the target and could not re-find it after zooming out.")
        u, v = _center_of(found)
        dx, dy = stage_delta(wide, u, v, tuple(self.signs))
        self.move_by(dx, dy)
        self.s.set(mag=mag)
        back = acquire_frame(self.s)
        regions = _regions(back.image)
        again = _match(regions, target, [((w - 1) / 2, (h - 1) / 2)]) or _full_field(back.image.shape, target, 1.0)
        self.phase("recover", mag_low=float(wide.readouts["mag"]), mag=float(back.readouts["mag"]),
                   recentred_px=[float(u - (w - 1) / 2), float(v - (h - 1) / 2)])
        return back, again

    def roi(self, target: Region, frame: Frame) -> tuple[int, int, int, int] | None:
        """Sharpness ROI on the target, when it is a meaningful part of the frame."""
        h, w = frame.image.shape
        x, y, bw, bh = target.box
        return target.box if bw * bh >= 0.1 * w * h and bw >= 32 and bh >= 32 else None

    def probe(self, frame: Frame, target: Region) -> tuple[dict[str, Any] | None, Region]:
        try:
            return choose_analysis(frame.image, _regions(frame.image), target, self.spec.polarity,
                                   self.spec.bands_per_unit)
        except WorkflowAbort:
            return None, target

    def magnify(self, frame: Frame, target: Region, factor: float | None = None) -> tuple[Frame, Region]:
        mag = float(frame.readouts["mag"])
        spec = self.s.controls()["mag"]
        ratio = factor if factor else self.cfg.target_period_px / target.period_px
        new_mag = float(np.clip(mag * ratio, spec.get("min", mag), spec.get("max", mag)))
        if isclose(new_mag, mag, rel_tol=0.02):
            return frame, target
        self.s.set(mag=new_mag)
        new = acquire_frame(self.s)
        actual = float(new.readouts["mag"])
        scale = actual / mag
        regions = _regions(new.image)
        h, w = new.image.shape
        u, v = _center_of(target)
        pred = ((w - 1) / 2 + (u - (w - 1) / 2) * scale, (h - 1) / 2 + (v - (h - 1) / 2) * scale)
        found = _match(regions, target, [pred, ((w - 1) / 2, (h - 1) / 2)], scale=scale)
        if found is None:
            # No region matches the predicted target (harmonic tiles may
            # dominate after zooming). The target was centred before zooming,
            # so it fills the field: use the full field at the known
            # orientation rather than steering towards an arbitrary tile.
            found = _full_field(new.image.shape, target, scale)
        self.phase("magnify", mag_from=mag, mag_to=actual, period_px=found.period_px,
                   pixel_m=new.pixel_size_m)
        return new, found

    def optimize(self, frame: Frame, stigmation: bool | None = None,
                 roi: tuple[int, int, int, int] | None = None, focus: bool = True) -> Frame:
        """Fine focus, optional stigmation, conditional refocus; all bounded.

        ``roi`` restricts the sharpness score to the target, so focus is set on
        the structure being measured rather than on background debris.
        """
        b, reserve = self.s.budget, self.final_reserve()
        if focus:
            fine = fine_focus(self.s, frame.readouts, float(self.controls()["focus"]),
                              sharpness(frame.image, roi), max_evals=self.cfg.fine_focus_evals,
                              reserve_actions=reserve, roi=roi)
            self.focus_history += fine.history
            current = fine.frame or acquire_frame(self.s)
        else:  # the frame is fresh and focused (end of a zoom step)
            fine, current = None, frame
        score = sharpness(current.image, roi)
        stig_results, stig_gain = [], 0.0
        do_stig = self.cfg.stigmation if stigmation is None else stigmation
        stig_cost = 2 * self.cfg.stig_evals_per_axis * b.eval_cost(1)
        if do_stig and not {"stigX", "stigY"} & set(self.spec.locked):
            if b.can_afford(actions=stig_cost + reserve):
                # Full-frame score: a 1-D band ROI cannot separate defocus from
                # astigmatism (only blur across the bands changes its score).
                stig_results = optimize_stigmation(
                    self.s, sharpness(current.image), max_evals_per_axis=self.cfg.stig_evals_per_axis,
                    reserve_actions=reserve, roi=None)
                changed = [r for r in stig_results if not isinstance(r, dict) and r.best != r.start]
                for r in stig_results:
                    if not isinstance(r, dict):
                        self.focus_history += r.history
                if changed:
                    last = changed[-1]
                    current = last.frame if (last is stig_results[-1] and last.frame) else acquire_frame(self.s)
                    new_score = sharpness(current.image, roi)
                    stig_gain = new_score / max(score, 1e-12) - 1
                    score = new_score
            else:
                stig_results = [{"skipped": "budget reserve"}]
        refocus = None
        if stig_gain > self.cfg.refocus_after_stig_gain:
            refocus = fine_focus(self.s, current.readouts, float(self.controls()["focus"]), score,
                                 max_evals=3, reserve_actions=reserve, label="refocus", roi=roi)
            self.focus_history += refocus.history
            current = refocus.frame or acquire_frame(self.s)
        summary = [r if isinstance(r, dict) else
                   {"control": r.control, "start": r.start, "best": r.best, "gain": r.gain,
                    "evaluations": r.evaluations, "stopped": r.stopped} for r in stig_results]
        self.phase("optimize", focus_m=self.controls()["focus"],
                   fine_focus_evals=fine.evaluations if fine else 0, stig=summary, stig_gain=stig_gain,
                   refocus_evals=refocus.evaluations if refocus else 0, roi=roi,
                   sharpness=sharpness(current.image, roi))
        return current

    def acquire_and_measure(self, frame: Frame, target: Region):
        """Centre, zoom adaptively, optimise and measure one selected target."""
        final_frames: list[Frame] = []
        frame, target = self.center(frame, target)
        # Stage 1: intermediate zoom so that the repeat unit can be measured.
        first = float(np.clip(self.cfg.intermediate_period_px / target.period_px, 1.0,
                              2 * self.cfg.max_zoom_step))
        frame, target = self.magnify(frame, target, factor=first)
        frame, target = self.center(frame, target, iterations=1, tolerance=0.12)
        frame = self.optimize(frame, stigmation=False, roi=self.roi(target, frame))
        # Stage 2: quality-driven magnification from the measured geometry.
        frame, target = self.adapt(frame, target, self.cfg.plan_steps, label="plan")
        # Stigmation at the final magnification: the depth of field is
        # smallest there, so residual defocus cannot masquerade as
        # astigmatism (observed at low magnification on synthetic data).
        frame = self.optimize(frame, roi=self.roi(target, frame), focus=False)
        frame, target = self.dither_scan(frame, target)
        frame, target = self.lower_beam_energy(frame, target)
        attempts = []
        for attempt in range(self.cfg.max_reacquire + 1):
            n_frames = self.cfg.final_frames
            if not self.s.budget.can_afford(actions=n_frames * self.s.budget.wait_cost()
                                            + self.s.budget.write_cost(1)):
                n_frames = 2
            final_frames = [frame] + [acquire_frame(self.s) for _ in range(n_frames - 1)]
            for i, f in enumerate(final_frames):
                tag = f"t{self.target_try}_" if self.target_try else ""
                self.ev.frame(f"10_final_{tag}a{attempt}_f{i}", f)
            calib = self.calibration_checks(final_frames[0])
            analysis, decision, region = self.measure(final_frames, target)
            attempts.append({"attempt": attempt, "status": decision["status"],
                             "reasons": decision["reasons"], "suggested": decision["suggested_actions"],
                             "mag": final_frames[0].readouts.get("mag"),
                             "min_feature_px": analysis["quality"]["min_feature_px"],
                             "edge_10_90_px": analysis["quality"]["edge_10_90_px"]})
            self.phase("measure", attempt=attempt, status=decision["status"],
                       value_m=decision["candidate_value_m"], reasons=decision["reasons"])
            if decision["status"] == "accepted" or attempt == self.cfg.max_reacquire:
                break
            if self.beam_step_done:
                # The beam-energy step used the reacquisition budget.
                self.phase("reacquire_plan", attempt=attempt, skipped="beam-energy step replaces reacquisition")
                break
            retry_cost = 2 * b_eval(self) + self.final_reserve()
            if not self.optional_affordable(retry_cost):
                self.phase("reacquire_plan", attempt=attempt, skipped="budget or soft action cap")
                break
            todo = set(decision["suggested_actions"])
            if "reselect_target" in todo:
                break  # wrong structure: handled by run() (return to survey, next candidate)
            factor, why = plan_zoom(analysis, final_frames[0].image.shape, region.angle_deg,
                                    self.spec.quantity, self.cfg.max_reacquire_zoom,
                                    expected_k=self.spec.bands_per_unit)
            self.phase("reacquire_plan", attempt=attempt, factor=factor, why=why, suggested=sorted(todo))
            if definition_limited_stop(decision, factor):
                # Same magnification, same beam: fresh frames reproduce the
                # same edge-definition spread (live gap run: 3.74/4.04/3.61 %).
                self.phase("reacquire_plan", attempt=attempt,
                           skipped="edge-definition uncertainty dominates and magnification cannot improve")
                break
            target = region
            if factor is not None and not 0.87 < factor < 1.15:
                frame, target = self.adapt(final_frames[0], region, 1, label="reacquire",
                                           factor=factor)
            elif "refocus" in todo:
                frame = self.optimize(final_frames[0], stigmation=False,
                                      roi=self.roi(region, final_frames[0]))
            elif todo & {"reacquire", "reacquire_higher_mag"}:
                frame = acquire_frame(self.s)  # independent fresh frames for repeatability
            else:
                break  # e.g. definition ambiguity: more data will not resolve it
        return analysis, decision, region, final_frames, calib, attempts

    def dither_scan(self, frame: Frame, target: Region) -> tuple[Frame, Region]:
        """Slanted-edge dithering for comb width/gap (verified, reversible).

        Live frames are grid-locked: every edge of a frame shares the same
        sub-pixel phase, so averaging along the fingers cannot reduce edge
        quantisation (up to +/- 1 px on a width). A small scan rotation makes
        the edge phase sweep through several pixel cycles along each finger,
        so the along-finger average dithers the quantisation away. The
        rotation is kept only if the measured finger angle changed by the
        commanded amount; otherwise it is reverted and the grid-lock term
        stays in the uncertainty budget. Pitch tasks are never rotated.
        """
        deg = self.cfg.scan_dither_deg
        if not deg or self.spec.quantity not in ("width", "gap") or self.spec.bands_per_unit != 2 \
                or not self.s.has("srot") or "srot" in self.spec.locked:
            return frame, target
        spec = self.s.controls().get("srot")
        unit = srot_units(spec)
        if unit is None:
            self.phase("scan_dither", skipped="srot unit ambiguous from schema", schema=spec)
            return frame, target
        b = self.s.budget
        cost = 2 * b.write_cost(1) + b.wait_cost()
        if not self.optional_affordable(cost + self.final_reserve()):
            self.phase("scan_dither", skipped="budget or soft action cap")
            return frame, target
        try:
            start = float(self.controls().get("srot", 0.0) or 0.0)
        except (TypeError, ValueError):
            start = 0.0
        delta = np.radians(deg) if unit == "rad" else float(deg)
        angle0 = refine_angle(frame.image, target.angle_deg)
        self.s.set(srot=start + delta)
        new = acquire_frame(self.s)
        angle1 = refine_angle(new.image, angle0, span=deg + 2.0)
        turned = abs((angle1 - angle0 + 90) % 180 - 90)
        ok = 0.5 * deg <= turned <= 1.5 * deg
        self.phase("scan_dither", unit=unit, srot_from=start, srot_to=start + delta,
                   angle_before_deg=angle0, angle_after_deg=angle1, turned_deg=turned, kept=ok)
        if not ok:
            self.s.set(srot=start)  # the pre-rotation frame was taken in this state
            return frame, target
        return new, replace(target, angle_deg=angle1)

    def lower_beam_energy(self, frame: Frame, target: Region) -> tuple[Frame, Region]:
        """Comb narrow gap only: lower the beam energy, re-optimise, verify.

        On the live gap frames the consistent edge definitions differ by a
        fixed ~15 nm per edge that grows with the SE edge spread (beam plus
        interaction volume, ~105 nm sigma at 15 kV); on a 0.84 um gap that is
        3.6 %. A lower landing energy shrinks the interaction volume. The
        change is kept only if the measured edge blur drops by >= 10 % with
        no charging, touch alarm or saturation and the comb still resolved;
        otherwise hv, focus and stigmators are restored and the pre-change
        frame (taken in that state) is used. Validation is unchanged.
        """
        kv = self.cfg.gap_beam_kv
        if not kv or self.spec.quantity != "gap" or self.spec.bands_per_unit != 2 \
                or not self.s.has("hv") or "hv" in self.spec.locked:
            return frame, target
        ctrl = self.controls()
        plan = hv_plan(self.s.controls().get("hv"), ctrl.get("hv"), frame.readouts.get("hv"), kv)
        if "skip" in plan:
            self.phase("beam_energy", skipped=plan["skip"])
            return frame, target
        b = self.s.budget
        cost = b.write_cost(1) + 3 * b.wait_cost() + 4 * (3 * b.eval_cost(1) + b.write_cost(1)) \
            + b.write_cost(4)
        if not self.optional_affordable(cost + self.final_reserve()):
            self.phase("beam_energy", skipped="budget or soft action cap")
            return frame, target
        before, _ = analyze_comb(frame.image, target.angle_deg, self.spec.polarity)
        if before is None:
            self.phase("beam_energy", skipped="comb not resolved before the change")
            return frame, target
        sig0 = float(before["quality"]["edge_sigma_px"])
        restore = {k: float(ctrl[k]) for k in ("hv", "focus", "stigX", "stigY")
                   if isinstance(ctrl.get(k), (int, float)) and k not in self.spec.locked}
        self.beam_step_done = True
        self.s.set(hv=plan["target"])
        first = acquire_frame(self.s)
        saved = self.cfg
        self.cfg = replace(saved, fine_focus_evals=3, stig_evals_per_axis=3)
        try:  # focus and astigmatism both change with the landing energy
            new = self.optimize(first, stigmation=True, roi=self.roi(target, first))
        finally:
            self.cfg = saved
        angle = refine_angle(new.image, target.angle_deg, span=1.5)
        after, _ = analyze_comb(new.image, angle, self.spec.polarity)
        ro = new.readouts
        sat = float(np.mean((new.image == 0) | (new.image == 65535)))
        sig1 = float(after["quality"]["edge_sigma_px"]) if after is not None else None
        problems = []
        if ro.get("charging") or first.readouts.get("charging"):
            problems.append("charging")
        if ro.get("touchAlarm"):
            problems.append("touch alarm")
        if sat >= 0.005:
            problems.append(f"saturation {sat:.3%}")
        if after is None:
            problems.append("comb not resolved after the change")
        elif sig1 > 0.9 * sig0:
            problems.append(f"edge blur not reduced by >= 10 % ({sig0:.2f} -> {sig1:.2f} px)")
        kept = not problems
        self.phase("beam_energy", hv_from=plan["start"], hv_to=plan["target"], schema=plan,
                   edge_sigma_before_px=sig0, edge_sigma_after_px=sig1,
                   charging=bool(ro.get("charging")), saturated_fraction=sat,
                   sharpness_before=sharpness(frame.image), sharpness_after=sharpness(new.image),
                   kept=kept, problems=problems)
        if not kept:
            self.s.set(**restore)  # the pre-change frame was taken in this state
            return frame, target
        return new, replace(target, angle_deg=angle)

    def adapt(self, frame: Frame, target: Region, steps: int, label: str,
              factor: float | None = None) -> tuple[Frame, Region]:
        """Bounded, quality-driven zoom steps with tracking and ROI refocus."""
        b = self.s.budget
        for step in range(steps):
            if factor is None:
                analysis, region = self.probe(frame, target)
                f, why = plan_zoom(analysis, frame.image.shape, region.angle_deg,
                                   self.spec.quantity, self.cfg.max_zoom_step,
                                    expected_k=self.spec.bands_per_unit)
            else:
                region, f, why = target, factor, "reacquire plan"
            self.phase(label, step=step, factor=f, why=why)
            if f is None or 0.87 < f < 1.15:
                break
            step_cost = (b.write_cost(1) + b.wait_cost()) + 2 * b.write_cost(1) + b.wait_cost() \
                + self.cfg.fine_focus_evals * b.eval_cost(1) + b.write_cost(1) + b.wait_cost()
            if not self.optional_affordable(step_cost + self.final_reserve()):
                self.phase(label, step=step, skipped="budget or soft action cap")
                break
            frame, target = self.magnify(frame, region, factor=f)
            frame, target = self.center(frame, target, iterations=1, tolerance=0.15)
            frame = self.optimize(frame, stigmation=False, roi=self.roi(target, frame))
            factor = None
        return frame, target

    def calibration_checks(self, frame: Frame) -> dict[str, Any]:
        ro, (h, w) = frame.readouts, frame.image.shape
        checks = {"pixel_m": frame.pixel_size_m}
        if isinstance(ro.get("hfw"), (int, float)):
            checks["hfw_matches_width_x_pixel"] = isclose(ro["hfw"], w * frame.pixel_size_m, rel_tol=1e-3)
        sat = float(np.mean((frame.image == 0) | (frame.image == 65535)))
        checks["saturated_fraction"] = sat
        checks["saturation_ok"] = sat < 0.005
        checks["touch_alarm"] = bool(ro.get("touchAlarm"))
        checks["charging"] = bool(ro.get("charging"))
        checks["scale_validated_against_reference"] = False
        return checks

    def measure(self, frames: list[Frame], target: Region) -> tuple[dict, dict, Region]:
        first, region = choose_analysis(frames[0].image, _regions(frames[0].image), target,
                                        self.spec.polarity, self.spec.bands_per_unit)
        analyses = [first]
        for f in frames[1:]:
            if "comb" in first:
                # Same physical identification in every frame (drift-safe).
                a, _ = analyze_comb(f.image, region.angle_deg, self.spec.polarity)
                analyses.append(a if a is not None else {"error": "comb not resolved in this frame"})
                continue
            try:
                analyses.append(analyze_bands(f.image, region.box, region.angle_deg,
                                              polarity=self.spec.polarity))
            except ValueError as exc:
                analyses.append({"error": str(exc)})
        good = [a for a in analyses if "error" not in a]
        per_frame = []
        for f, a in zip(frames, analyses):
            if "error" in a:
                continue
            d = decide(a, self.spec.quantity, self.spec.selector, self.spec.tolerance_rel,
                       f.pixel_size_m, spectral_period_px=a.get("fourier_period_px"),
                       expected_bands_per_unit=self.spec.bands_per_unit)
            per_frame.append({"value_px": d["value_px"], "status": d["status"]})
        decision = decide(good[0], self.spec.quantity, self.spec.selector, self.spec.tolerance_rel,
                          frames[0].pixel_size_m, frames=per_frame,
                          spectral_period_px=good[0].get("fourier_period_px"),
                          expected_bands_per_unit=self.spec.bands_per_unit)
        decision["frames_analyzed"] = len(good)
        decision["per_frame"] = per_frame
        return good[0], decision, region

    # ----- orchestration -----------------------------------------------------
    def run(self) -> dict[str, Any]:
        result: dict[str, Any] = {"status": "aborted", "spec": self.spec.to_dict()}
        final_frames: list[Frame] = []
        try:
            result["inspect"] = self.inspect()
            frame, regions = self.survey()
            survey_state = {k: float(self.controls()[k]) for k in ("stageX", "stageY", "mag")}
            survey_frame, rejected_boxes = frame, []
            for target_try in range(2):
                self.target_try = target_try
                excluded = [i for i, r in enumerate(regions)
                            if any(_in_box_pt(_center_of(r), b) for b in rejected_boxes)]
                choice = self.select(survey_frame, regions, excluded)
                analysis, decision, region, final_frames, calib, attempts = \
                    self.acquire_and_measure(survey_frame, regions[choice])
                k = analysis["unit_cell"]["bands_per_unit"]
                wrong = (self.spec.bands_per_unit is not None and k is not None
                         and k < self.spec.bands_per_unit)
                others = [i for i in range(len(regions)) if i not in excluded + [choice]]
                cost = 3 * self.s.budget.write_cost(1) + self.s.budget.wait_cost() + 40
                if decision["status"] == "accepted" or not wrong or not others \
                        or target_try == 1 or not self.s.budget.can_afford(actions=cost + self.final_reserve()):
                    break
                # Wrong structure (fewer band types than the task defines):
                # return to the survey view and try the next candidate.
                rejected_boxes.append(regions[choice].box)
                self.s.set(**survey_state)
                survey_frame = acquire_frame(self.s)
                regions = _regions(survey_frame.image) or regions
                self.phase("reselect", rejected_candidate=choice, found_k=k,
                           expected_k=self.spec.bands_per_unit)
            result.update({
                "status": "completed",
                "measurement": decision,
                "calibration_checks": calib,
                "attempts": attempts,
                "selected_roi": asdict(region),
                "unit_cell": analysis["unit_cell"],
                "quality": analysis["quality"],
            })
            if self.llm is not None:
                review = self.llm.review_evidence(self._review_summary(decision, calib))
                self.advice.append({"checkpoint": "review_evidence", **review})
                # Advice is recorded only: it can never turn a rejection into an acceptance.
                result["advisor_review"] = review
            self.ev.overlay("11_measurement_overlay", final_frames[0], asdict(region), analysis, decision)
            self.ev.profiles("12_profiles", analysis)
            self.ev.json("analysis.json", {k: v for k, v in analysis.items() if k != "profiles"})
        except (WorkflowAbort, BudgetExceeded, InstrumentError, SafetyViolation) as exc:
            result["abort_reason"] = f"{type(exc).__name__}: {exc}"
            self.phase("abort", reason=result["abort_reason"])
        finally:
            self.ev.focus_history(self.focus_history)
            result["phases"] = self.phases
            result["advisor"] = self.advice
            result["budget"] = self.s.budget.snapshot()
            result["evidence"] = self.ev.files
        return result

    def _review_summary(self, decision: dict, calib: dict) -> dict[str, Any]:
        keys = ("quantity", "selector", "status", "candidate_value_m", "method_values_m",
                "populations_m", "definitions_m", "precision_rel", "repeatability_rel",
                "method_agreement_rel", "reasons")
        return {"decision": {k: decision.get(k) for k in keys},
                "uncertainty": decision["uncertainty"], "calibration": calib,
                "budget": self.s.budget.snapshot()}
