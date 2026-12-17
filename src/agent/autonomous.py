"""Entry points: offline demonstration (synthetic twin) and live sandbox run."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from config.settings import ROOT
from src.agent.spec import TaskSpec, default_mems_spec
from src.agent.workflow import Workflow, WorkflowConfig
from src.microscope.budget import BudgetGuard
from src.microscope.session import ManagedSession, Recorder, open_sandbox
from src.microscope.sim_instrument import SimulatedSEM
from src.utils.storage import run_id


def _finish(result: dict[str, Any], directory: Path, root: Path, recorder: Recorder) -> dict[str, Any]:
    from src.utils.evidence import Evidence

    ev = Evidence(directory)
    result["directory"] = directory.relative_to(root).as_posix()
    result["action_log"] = recorder.path.relative_to(directory).as_posix() if recorder.path else None
    ev.json("result.json", result)
    m = result.get("measurement") or {}
    return {
        "mode": result["mode"], "status": result["status"], "directory": result["directory"],
        "quantity": m.get("quantity"), "measurement_status": m.get("status"),
        "value_m": m.get("value_m"), "candidate_value_m": m.get("candidate_value_m"),
        "expanded_internal_uncertainty_rel": (m.get("uncertainty") or {}).get("expanded_k2_rel"),
        "reasons": m.get("reasons") or ([result["abort_reason"]] if result.get("abort_reason") else []),
        "actions": result["budget"]["actions_effective"], "wall_s": result["budget"]["wall_s"],
        "sim_time_s": result["budget"]["sim_time_s"], "llm_usd": result["budget"]["llm_usd"],
    }


def run_offline_demo(seed: int = 3, spec: TaskSpec | None = None, root: Path = ROOT,
                     llm: Any = None, config: WorkflowConfig | None = None,
                     include_truth: bool = True) -> dict[str, Any]:
    """Full autonomous workflow on the offline synthetic SEM (no network)."""
    spec = spec or default_mems_spec()
    name = run_id("demo")
    directory = root / "outputs" / "runs" / name
    recorder = Recorder(directory / "actions.jsonl")
    budget = BudgetGuard(spec.budget)
    sim = SimulatedSEM(seed=seed)
    session = ManagedSession(sim, budget, recorder)
    try:
        result = Workflow(session, spec, directory, llm=llm, config=config).run()
    finally:
        session.close()
    result["mode"] = "demo"
    result["instrument"] = {"kind": "offline synthetic SEM (independent model)", "seed": seed}
    if include_truth:
        # Ground truth is attached after the run for benchmarking only.
        result["synthetic_truth"] = sim.truth()
    return _finish(result, directory, root, recorder) | {"run_id": name}


def run_sandbox(spec: TaskSpec | None = None, root: Path = ROOT, llm: Any = None,
                specimen: str | None = "mems", seed: int | None = None,
                config: WorkflowConfig | None = None) -> dict[str, Any]:
    """Autonomous workflow on one guarded, unscored sandbox session."""
    spec = spec or default_mems_spec()
    name = run_id("sandbox_run")
    directory = root / "outputs" / "runs" / name
    recorder = Recorder(directory / "actions.jsonl")
    budget = BudgetGuard(spec.budget)
    cfg = config or WorkflowConfig()
    beam = spec.quantity == "gap" and spec.bands_per_unit == 2 and cfg.gap_beam_kv > 0
    session, client = open_sandbox(budget, recorder, specimen=specimen, seed=seed,
                                   allow_beam_energy=beam)
    try:
        result = Workflow(session, spec, directory, llm=llm, config=config).run()
    finally:
        try:
            session.close()  # only the sandbox this process created
        finally:
            client.close()
    result["mode"] = "sandbox"
    result["instrument"] = {"kind": "semtwin sandbox (unscored)", "specimen": specimen, "seed": seed}
    return _finish(result, directory, root, recorder) | {"run_id": name}
