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
from dataclasses import asdict, dataclass
from math import hypot, isclose
from pathlib import Path
from typing import Any

import numpy as np

from src.agent.spec import TaskSpec
from src.control.optics import optimize_focus, optimize_stigmation, sharpness, stage_delta
from src.detection.periodic_roi import Region, find_regions
from src.measurement.decision import decide
from src.measurement.electrodes import analyze_bands
from src.microscope.budget import BudgetExceeded
from src.microscope.guard import SafetyViolation
from src.microscope.image_acquisition import Frame
from src.microscope.session import InstrumentError, ManagedSession, acquire_frame
from src.utils.evidence import Evidence

REQUIRED_CONTROLS = ("mag", "focus", "stageX", "stageY")


@dataclass(frozen=True)
class WorkflowConfig:
    target_period_px: float = 110.0  # ~9 repeats across 1024 px; ROI search needs >= 4
    min_feature_goal_px: float = 20.0
    max_reacquire: int = 2
    final_frames: int = 2
    stigmation: bool = True
    ambiguity_ratio: float = 0.8  # second/first candidate score triggering advice


class WorkflowAbort(RuntimeError):
    pass


def _regions(image: np.ndarray) -> list[Region]:
    try:
        return find_regions(image)
    except ValueError:
        return []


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
        self.signs = [1, -1]  # stage x/y vs image u/v; verified on the first move
        self.signs_verified = [False, False]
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
        info = {"controls": sorted(keys), "actions": schema.get("actions", []),
                "start_mag": ro.get("mag"), "start_focus": ro.get("focus"),
                "stage_wd": (ro.get("stage") or {}).get("wd"), "clock": self.s.clock}
        self.phase("inspect", **{k: v for k, v in info.items() if k != "controls"})
        return info

    def survey(self) -> tuple[Frame, list[Region]]:
        first = acquire_frame(self.s)
        self.ev.frame("01_survey_initial", first)
        self.phase("survey_initial", sharpness=sharpness(first.image), pixel_m=first.pixel_size_m)
        result = optimize_focus(self.s, first.readouts | {"focus": self.controls()["focus"]}, coarse=True)
        self.focus_history += result.history
        frame = acquire_frame(self.s)
        self.ev.frame("02_survey_focused", frame)
        regions = _regions(frame.image)
        self.phase("survey_focused", focus_m=result.best, fitted=result.fitted,
                   sharpness=sharpness(frame.image), candidates=len(regions))
        if not regions:
            raise WorkflowAbort("No sustained periodic structure found in the focused survey.")
        return frame, regions

    def select(self, frame: Frame, regions: list[Region]) -> int:
        ranked = sorted(range(len(regions)), key=lambda i: regions[i].score, reverse=True)
        choice = ranked[0]
        reason = "highest periodicity score"
        if (len(ranked) > 1 and self.llm is not None
                and regions[ranked[1]].score >= self.cfg.ambiguity_ratio * regions[ranked[0]].score):
            advice = self.llm.select_target(
                [asdict(r) for r in regions], self.spec.to_dict(), frame.image)
            self.advice.append({"checkpoint": "select_target", **advice})
            if isinstance(advice.get("candidate"), int) and 0 <= advice["candidate"] < len(regions):
                choice, reason = advice["candidate"], f"advisor: {advice.get('reason', '')}"[:300]
        self.ev.candidates("03_survey_candidates", frame, [asdict(r) for r in regions], choice)
        self.phase("select", candidate=choice, reason=reason,
                   period_px=regions[choice].period_px, angle_deg=regions[choice].angle_deg)
        return choice

    def center(self, frame: Frame, target: Region, iterations: int = 3) -> tuple[Frame, Region]:
        h, w = frame.image.shape
        for it in range(iterations):
            u, v = _center_of(target)
            off = np.array([u - (w - 1) / 2, v - (h - 1) / 2])
            if np.all(np.abs(off) <= [0.04 * w, 0.04 * h]):
                break
            # First move is capped so a wrong sign cannot push the target out of view.
            move = off if all(self.signs_verified) else np.clip(off, -160, 160)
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
                raise WorkflowAbort("Lost the target after a stage move.")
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
        if found is None and regions:
            # A harmonic may dominate after zooming: accept the strongest central pattern.
            found = min(regions, key=lambda r: hypot(*(np.array(_center_of(r)) - [(w - 1) / 2, (h - 1) / 2])))
        if found is None:
            # The target was centred before zooming, so it fills the field:
            # fall back to a full-field ROI with the known orientation.
            found = _full_field(new.image.shape, target, scale)
        self.phase("magnify", mag_from=mag, mag_to=actual, period_px=found.period_px,
                   pixel_m=new.pixel_size_m)
        return new, found

    def optimize(self, frame: Frame) -> Frame:
        fine = optimize_focus(self.s, frame.readouts | {"focus": self.controls()["focus"]}, coarse=False)
        self.focus_history += fine.history
        stig = []
        if self.cfg.stigmation and not {"stigX", "stigY"} & set(self.spec.locked):
            stig = optimize_stigmation(self.s)
            for r in stig:
                self.focus_history += r.get("history", [])
            if any("best" in r for r in stig):
                again = optimize_focus(self.s, self.s.last_readouts | {"focus": self.controls()["focus"]}, coarse=False)
                self.focus_history += again.history
        new = acquire_frame(self.s)
        self.phase("optimize", focus_m=self.controls()["focus"],
                   stig=[{k: v for k, v in r.items() if k != "history"} for r in stig],
                   sharpness=sharpness(new.image))
        return new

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
        image = frames[0].image
        regions = _regions(image)
        h, w = image.shape
        if regions:
            region = max(regions, key=lambda r: r.score * r.box[2] * r.box[3])
        else:
            region = _full_field(image.shape, target, 1.0)
        analyses = []
        for f in frames:
            try:
                analyses.append(analyze_bands(f.image, region.box, region.angle_deg,
                                              polarity=self.spec.polarity))
            except ValueError as exc:
                analyses.append({"error": str(exc)})
        good = [a for a in analyses if "error" not in a]
        if not good:
            raise WorkflowAbort(f"Measurement failed: {analyses[0]['error']}")
        per_frame = []
        for f, a in zip(frames, analyses):
            if "error" in a:
                continue
            d = decide(a, self.spec.quantity, self.spec.selector, self.spec.tolerance_rel,
                       f.pixel_size_m, spectral_period_px=region.period_px)
            per_frame.append({"value_px": d["value_px"], "status": d["status"]})
        decision = decide(good[0], self.spec.quantity, self.spec.selector, self.spec.tolerance_rel,
                          frames[0].pixel_size_m, frames=per_frame, spectral_period_px=region.period_px)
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
            choice = self.select(frame, regions)
            frame, target = self.center(frame, regions[choice])
            frame, target = self.magnify(frame, target)
            frame, target = self.center(frame, target, iterations=2)
            frame = self.optimize(frame)
            attempts = []
            for attempt in range(self.cfg.max_reacquire + 1):
                final_frames = [frame] + [acquire_frame(self.s) for _ in range(self.cfg.final_frames - 1)]
                for i, f in enumerate(final_frames):
                    self.ev.frame(f"10_final_a{attempt}_f{i}", f)
                calib = self.calibration_checks(final_frames[0])
                analysis, decision, region = self.measure(final_frames, target)
                attempts.append({"attempt": attempt, "status": decision["status"],
                                 "reasons": decision["reasons"], "suggested": decision["suggested_actions"],
                                 "mag": final_frames[0].readouts.get("mag")})
                self.phase("measure", attempt=attempt, status=decision["status"],
                           value_m=decision["candidate_value_m"], reasons=decision["reasons"])
                if decision["status"] == "accepted" or attempt == self.cfg.max_reacquire:
                    break
                todo = set(decision["suggested_actions"])
                min_feat = analysis["quality"]["min_feature_px"]
                if not self.s.budget.can_afford(actions=30):
                    break
                if "zoom_in" in todo or ("reacquire_higher_mag" in todo and min_feat < 60):
                    frame, target = self.magnify(final_frames[0], region,
                                                 factor=max(1.4, self.cfg.min_feature_goal_px / max(min_feat, 1)))
                    frame, target = self.center(frame, target, iterations=1)
                    frame = self.optimize(frame)
                elif "refocus" in todo:
                    frame = self.optimize(final_frames[0])
                elif todo & {"reacquire", "reacquire_higher_mag"}:
                    frame = acquire_frame(self.s)
                else:
                    break  # e.g. definition ambiguity: more data will not resolve it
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
