"""Benchmark the autonomous workflow on the offline synthetic SEM.

    python -m src.benchmark --seeds 1 2 3 4 5 6

Each seed runs the full autonomous workflow once (survey to final frames).
All quantities are then decided from the same final analysis and compared
with the synthetic ground truth. These numbers describe behaviour on this
project's own synthetic model only; they are not evidence of accuracy on
the competition simulator or a real instrument.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from config.settings import ROOT
from src.agent.autonomous import run_offline_demo
from src.agent.spec import default_mems_spec
from src.measurement.decision import decide
from src.utils.storage import run_id

CASES = [  # (quantity, selector, truth key or callable)
    ("width", "auto", None),
    ("width", "all", "mean_width_m"),
    ("gap", "min", lambda t: min(t["gap_values_m"])),
    ("gap", "max", lambda t: max(t["gap_values_m"])),
    ("unit_period", "auto", "unit_period_m"),
]


def _truth(case, truth):
    q, sel, key = case
    if key is None:  # width/auto: defined only when there is one width population
        widths = truth["electrode_widths_m"]
        return widths[0] if max(widths) / min(widths) - 1 <= 0.02 else None
    return key(truth) if callable(key) else truth[key]


def run(seeds: list[int], root: Path = ROOT) -> dict:
    rows = []
    for seed in seeds:
        out = run_offline_demo(seed=seed, spec=default_mems_spec("width"), root=root)
        result = json.loads((root / out["directory"] / "result.json").read_text(encoding="utf-8"))
        truth = result["synthetic_truth"]
        base = {"seed": seed, "run": out["directory"], "workflow": result["status"],
                "actions": result["budget"]["actions_effective"], "wall_s": result["budget"]["wall_s"],
                "sim_time_s": result["budget"]["sim_time_s"]}
        if result["status"] != "completed":
            rows.append(base | {"quantity": "all", "status": "aborted",
                                "reason": result.get("abort_reason")})
            continue
        analysis = json.loads((root / out["directory"] / "analysis.json").read_text(encoding="utf-8"))
        pixel = result["measurement"]["pixel_size_m"]
        spectral = result["selected_roi"]["period_px"]
        for case in CASES:
            q, sel, _ = case
            d = decide(analysis, q, sel, 0.02, pixel, spectral_period_px=spectral)
            ref = _truth(case, truth)
            cand = d["candidate_value_m"]
            err = None if ref is None or cand is None else cand / ref - 1
            rows.append(base | {
                "quantity": q, "selector": sel, "status": d["status"],
                "truth_m": ref, "candidate_m": cand, "rel_error": err,
                "abs_error_within_tol": None if err is None else abs(err) <= 0.02,
                "expanded_u_rel": d["uncertainty"].get("expanded_k2_rel"),
                "reason": "; ".join(d["reasons"]),
            })
    directory = root / "outputs" / "benchmark" / run_id("benchmark")
    directory.mkdir(parents=True, exist_ok=True)
    keys = sorted({k for r in rows for k in r})
    with (directory / "benchmark.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)
    summary = {"seeds": seeds, "directory": directory.relative_to(root).as_posix(), "cases": {}}
    for q, sel, _ in CASES:
        sub = [r for r in rows if r.get("quantity") == q and r.get("selector") == sel]
        acc = [r for r in sub if r["status"] == "accepted"]
        errs = [abs(r["rel_error"]) for r in acc if r["rel_error"] is not None]
        wrong_accept = [r for r in acc if r["rel_error"] is None or abs(r["rel_error"]) > 0.02]
        summary["cases"][f"{q}/{sel}"] = {
            "runs": len(sub), "accepted": len(acc),
            "accepted_max_abs_rel_error": max(errs) if errs else None,
            "accepted_mean_abs_rel_error": float(np.mean(errs)) if errs else None,
            "accepted_outside_tolerance": len(wrong_accept),
            "rejected_reasons": sorted({r["reason"] for r in sub if r["status"] != "accepted"}),
        }
    done = [r for r in rows if r.get("quantity") == "width" and r.get("selector") == "auto"]
    summary["workflow_completed"] = sum(r["workflow"] == "completed" for r in done)
    summary["actions_max"] = max((r["actions"] for r in rows), default=None)
    summary["wall_s_max"] = max((r["wall_s"] for r in rows), default=None)
    (directory / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3, 4, 5, 6])
    args = parser.parse_args()
    print(json.dumps(run(args.seeds), indent=2))


if __name__ == "__main__":
    main()
