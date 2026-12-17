"""Offline reprocessing of a saved live sandbox run (no instrument access).

    python -m src.agent.reprocess outputs/runs/<sandbox_run_dir> [...]

For each run directory this replays, on the saved 16-bit frames:

1. target selection on the focused survey frame with the current ranking and
   the deterministic tie-break (what the agent would select now);
2. geometry of the selected structure at survey magnification and the
   quantity-specific zoom plan derived from it;
3. the current measurement and decision code on the saved final frames,
   using the run's own task spec.

Saved final frames show whatever the old run imaged; they cannot show a
structure it never imaged. Results are written to ``reprocess.json`` inside
the run directory.
"""

from __future__ import annotations

import json
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from src.agent.llm import StubAdvisor
from src.agent.workflow import ACQUISITION_GOALS, WorkflowConfig, choose_analysis, plan_zoom, _regions
from src.detection.periodic_roi import normal_cycles
from src.measurement.comb import analyze_comb, find_comb, frame_box
from src.measurement.decision import decide
from src.measurement.electrodes import analyze_bands
from src.utils.evidence import Evidence


def _frame(path: Path) -> tuple[np.ndarray, dict[str, Any]]:
    image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    meta = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
    readouts = meta.get("readouts", meta)
    return image, readouts


def _select(regions, cfg: WorkflowConfig) -> tuple[int, list[float], list[int]]:
    ranks = [r.score * float(np.sqrt(max(normal_cycles(r), 1.0))) for r in regions]
    order = sorted(range(len(regions)), key=lambda i: ranks[i], reverse=True)
    tied = [i for i in order if ranks[i] >= cfg.ambiguity_ratio * ranks[order[0]]]
    choice = order[0]
    if len(tied) > 1:
        advice = StubAdvisor().select_target([asdict(regions[i]) | {"rank": ranks[i]} for i in tied], {})
        choice = tied[advice["candidate"]]
    return choice, ranks, tied


def _brief(analysis: dict[str, Any]) -> dict[str, Any]:
    g = analysis["methods"][analysis["primary_method"]]
    return {
        "n_bands": analysis["n_bands"], "bands_per_unit": analysis["unit_cell"]["bands_per_unit"],
        "edge_model": analysis.get("edge_model"),
        "width_populations_px": [round(p["median_px"], 2) for p in g["width_populations"]],
        "gap_populations_px": [round(p["median_px"], 2) for p in g["gap_populations"]],
        "unit_period_px": g.get("unit_period_px"), "fourier_period_px": analysis.get("fourier_period_px"),
        "min_feature_px": analysis["quality"]["min_feature_px"],
        "min_feature_raw_px": analysis["quality"].get("min_feature_raw_px"),
        "edge_10_90_px": analysis["quality"]["edge_10_90_px"],
    }


def reprocess(run_dir: Path) -> dict[str, Any]:
    result = json.loads((run_dir / "result.json").read_text(encoding="utf-8"))
    spec = dict(result["spec"])
    # Re-derive the spec with the current parser when the official listing is present.
    listing = Path("official_challenges.json")
    if spec.get("task_id") and listing.exists():
        from src.agent.spec import spec_for_task
        spec = spec_for_task(str(listing), spec["task_id"]).to_dict()
    expected_k = spec.get("bands_per_unit")
    cfg = WorkflowConfig()
    out: dict[str, Any] = {"run": run_dir.as_posix(), "task_id": spec.get("task_id"),
                           "quantity": spec["quantity"], "selector": spec["selector"],
                           "expected_bands_per_unit": expected_k}
    old_choice = next((p.get("candidate") for p in result["phases"] if p["phase"] == "select"), None)

    survey, ro = _frame(run_dir / "frames" / "02_survey_focused.png")
    regions = _regions(survey)
    choice, ranks, tied = _select(regions, cfg)
    out["selection"] = {
        "candidates": [{"box": list(r.box), "period_px": round(r.period_px, 2),
                        "repeats": round(normal_cycles(r), 1), "rank": round(k, 3)}
                       for r, k in zip(regions, ranks)],
        "old_choice": old_choice, "new_choice": choice, "tied_top": tied,
        "changed": old_choice != choice,
    }
    target = regions[choice]
    try:
        a = analyze_bands(survey, target.box, target.angle_deg)
        factor, why = plan_zoom(a, survey.shape, target.angle_deg, spec["quantity"], 1e9)
        out["selected_at_survey"] = _brief(a) | {
            "pixel_m": ro.get("pixel"), "mag": ro.get("mag"),
            "planned_total_zoom_from_survey": factor, "plan": why,
            "goals": ACQUISITION_GOALS.get(spec["quantity"]),
        }
    except ValueError as exc:
        out["selected_at_survey"] = {"error": str(exc)}
    comb = find_comb(survey, frame_box(survey.shape), target.angle_deg)
    out["comb_at_survey"] = None if comb is None else {
        k: comb[k] for k in ("labels", "interdigitated", "merged_pairs", "overlap_along_px", "comb_normal_px")}

    finals = sorted((run_dir / "frames").glob("10_final_*_f*.png"))
    attempts = sorted({p.stem.rsplit("_", 1)[0] for p in finals})
    out["final_frames"] = []
    ev = Evidence(run_dir / "reprocess")
    for att in attempts:
        paths = [p for p in finals if p.stem.rsplit("_", 1)[0] == att]
        img0, ro0 = _frame(paths[0])
        try:
            analysis, region = choose_analysis(img0, _regions(img0), None, "bright", expected_k)
        except Exception as exc:  # noqa: BLE001 - reported, not raised
            out["final_frames"].append({"attempt": att, "error": str(exc)})
            continue
        per_frame = []
        for p in paths:
            img, rr = _frame(p)
            try:
                if "comb" in analysis:
                    aa, _ = analyze_comb(img, region.angle_deg, "bright")
                    if aa is None:
                        continue
                else:
                    aa = analyze_bands(img, region.box, region.angle_deg)
                d = decide(aa, spec["quantity"], spec["selector"], spec["tolerance_rel"], rr["pixel"],
                           spectral_period_px=aa.get("fourier_period_px"),
                           expected_bands_per_unit=expected_k)
                per_frame.append({"value_px": d["value_px"], "status": d["status"]})
            except ValueError:
                pass
        d = decide(analysis, spec["quantity"], spec["selector"], spec["tolerance_rel"], ro0["pixel"],
                   frames=per_frame, spectral_period_px=analysis.get("fourier_period_px"),
                   expected_bands_per_unit=expected_k)
        class _F:  # minimal Frame stand-in for the overlay
            image, pixel_size_m = img0, ro0["pixel"]
        ev.overlay(f"{att}_overlay", _F, {"box": list(region.box)}, analysis, d)
        out["final_frames"].append({
            "attempt": att, "mag": ro0.get("mag"), "pixel_m": ro0.get("pixel"), "frames": len(paths),
            "frames_used": len(per_frame),
            "structure_note": "frames show the structure the old run selected",
            "analysis": _brief(analysis), "status": d["status"], "candidate_m": d["candidate_value_m"],
            "per_frame_m": [None if f["value_px"] is None else f["value_px"] * ro0["pixel"] for f in per_frame],
            "expanded_u_rel": d["uncertainty"].get("expanded_k2_rel"), "reasons": d["reasons"],
            "comb": d.get("comb"), "pitch_cross_check": d.get("pitch_cross_check"),
            "alternative_definition_offsets_rel": d.get("alternative_definition_offsets_rel"),
            "definition_systematic_rel": d["uncertainty"].get("definition_systematic_rel"),
            "definition_limited": d["uncertainty"].get("definition_limited"),
        })
    (run_dir / "reprocess.json").write_text(json.dumps(out, indent=2, default=float), encoding="utf-8")
    return out


def main(argv: list[str] | None = None) -> None:
    for d in (argv if argv is not None else sys.argv[1:]):
        print(json.dumps(reprocess(Path(d)), indent=2, default=float))


if __name__ == "__main__":
    main()
