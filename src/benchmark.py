"""Benchmark the autonomous workflow on the offline synthetic SEM.

    python -m src.benchmark --seeds 1 2 3 4 5 6

For each seed, the full autonomous workflow runs once per official MEMS task
(width, narrower gap, same-type pitch), with that task's selector and
tolerance, the deterministic stub advisor (as on the command line) and
conservative accounting. Acquisition is quantity-specific, so each task gets
its own run. Results are compared with the synthetic ground truth.

These numbers describe behaviour on this project's own synthetic model only;
they are not evidence of accuracy on the competition simulator or a real
instrument.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from config.settings import ROOT
from src.agent.autonomous import run_offline_demo
from src.agent.llm import StubAdvisor
from src.agent.spec import TaskSpec
from src.microscope.budget import BudgetLimits
from src.utils.storage import run_id

# Official MEMS definitions (official_challenges.json): task, quantity, selector, tolerance.
TASKS = [
    ("um-mems-width", "width", "auto", 0.02),
    ("um-mems-gap", "gap", "min", 0.03),
    ("um-mems-pitch", "unit_period", "auto", 0.01),
]


def _truth(quantity: str, selector: str, truth: dict) -> float | None:
    if quantity == "width":  # defined only when all fingers share one width
        widths = truth["electrode_widths_m"]
        return widths[0] if max(widths) / min(widths) - 1 <= 0.02 else None
    if quantity == "gap":
        return min(truth["gap_values_m"]) if selector == "min" else max(truth["gap_values_m"])
    return truth["unit_period_m"]


def _spec(task: str, quantity: str, selector: str, tol: float) -> TaskSpec:
    return TaskSpec(target_structure="periodic_bands", quantity=quantity, selector=selector,
                    tolerance_rel=tol, budget=BudgetLimits(wall_s=600.0, actions=180),
                    specimen="synthetic", task_id=task, source="benchmark", bands_per_unit=2)


def run(seeds: list[int], root: Path = ROOT) -> dict:
    rows = []
    for seed in seeds:
        for task, q, sel, tol in TASKS:
            out = run_offline_demo(seed=seed, spec=_spec(task, q, sel, tol), root=root,
                                   llm=StubAdvisor())
            result = json.loads((root / out["directory"] / "result.json").read_text(encoding="utf-8"))
            truth = result["synthetic_truth"]
            ref = _truth(q, sel, truth)
            m = result.get("measurement") or {}
            cand = m.get("candidate_value_m")
            err = None if ref is None or cand is None else cand / ref - 1
            rows.append({
                "seed": seed, "task": task, "quantity": q, "selector": sel, "tolerance": tol,
                "run": out["directory"], "workflow": result["status"],
                "status": m.get("status", "aborted"), "truth_m": ref, "candidate_m": cand,
                "rel_error": err, "within_tol": None if err is None else abs(err) <= tol,
                "expanded_u_rel": (m.get("uncertainty") or {}).get("expanded_k2_rel"),
                "mag": (result.get("attempts") or [{}])[-1].get("mag"),
                "actions": result["budget"]["actions_effective"], "wall_s": result["budget"]["wall_s"],
                "reason": "; ".join(m.get("reasons") or [result.get("abort_reason") or ""]),
            })
    directory = root / "outputs" / "benchmark" / run_id("benchmark")
    directory.mkdir(parents=True, exist_ok=True)
    keys = sorted({k for r in rows for k in r})
    with (directory / "benchmark.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)
    summary = {"seeds": seeds, "directory": directory.relative_to(root).as_posix(), "tasks": {}}
    for task, q, sel, tol in TASKS:
        sub = [r for r in rows if r["task"] == task]
        acc = [r for r in sub if r["status"] == "accepted"]
        errs = [abs(r["rel_error"]) for r in acc if r["rel_error"] is not None]
        all_errs = [abs(r["rel_error"]) for r in sub if r["rel_error"] is not None]
        summary["tasks"][task] = {
            "runs": len(sub), "accepted": len(acc), "tolerance": tol,
            "accepted_max_abs_rel_error": max(errs) if errs else None,
            "accepted_mean_abs_rel_error": float(np.mean(errs)) if errs else None,
            "accepted_outside_tolerance": sum(1 for r in acc if r["rel_error"] is None
                                              or abs(r["rel_error"]) > tol),
            "candidates_max_abs_rel_error": max(all_errs) if all_errs else None,
            "actions_max": max(r["actions"] for r in sub),
            "actions_median": float(np.median([r["actions"] for r in sub])),
            "rejected_reasons": sorted({r["reason"] for r in sub if r["status"] != "accepted"}),
        }
    summary["workflow_completed"] = sum(r["workflow"] == "completed" for r in rows)
    summary["runs"] = len(rows)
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
