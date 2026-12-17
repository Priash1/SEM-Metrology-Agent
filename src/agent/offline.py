"""Universal measurement of a saved frame, and read-only task discovery."""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

from config.settings import ROOT
from src.agent.spec import TaskSpec, spec_from_challenge
from src.detection.periodic_roi import Region, find_regions
from src.measurement.decision import decide
from src.measurement.electrodes import analyze_bands
from src.microscope.saved_frame import load_saved_frame
from src.utils.evidence import Evidence
from src.utils.storage import run_id


def measure_saved(image: Path, spec: TaskSpec, readouts: Path | None = None,
                  roi: tuple[int, int, int, int] | None = None, root: Path = ROOT) -> dict[str, Any]:
    """Run the same measurement and decision code on a stored frame (no instrument)."""
    frame = load_saved_frame(image, readouts)
    name = run_id("measure")
    directory = root / "outputs" / "runs" / name
    ev = Evidence(directory)
    regions = find_regions(frame.image, roi)
    region: Region = regions[0]
    ev.candidates("candidates", frame, [asdict(r) for r in regions], 0)
    result: dict[str, Any] = {
        "mode": "measure", "run_id": name, "image": image.name, "spec": spec.to_dict(),
        "pixel_size_m": frame.pixel_size_m, "selected_roi": asdict(region),
        "readouts_excerpt": {k: frame.readouts.get(k) for k in ("mag", "hfw", "pixel", "focus", "hv", "spot", "dwell")}
        | {"stage_wd": (frame.readouts.get("stage") or {}).get("wd")},
    }
    try:
        analysis = analyze_bands(frame.image, region.box, region.angle_deg, polarity=spec.polarity)
    except ValueError as exc:
        result.update(status="rejected", measurement=None, reasons=[str(exc)])
    else:
        decision = decide(analysis, spec.quantity, spec.selector, spec.tolerance_rel,
                          frame.pixel_size_m, spectral_period_px=analysis.get("fourier_period_px"))
        result.update(status=decision["status"], measurement=decision, unit_cell=analysis["unit_cell"],
                      quality=analysis["quality"], reasons=decision["reasons"])
        ev.overlay("overlay", frame, asdict(region), analysis, decision)
        ev.profiles("profiles", analysis)
        ev.json("analysis.json", {k: v for k, v in analysis.items() if k != "profiles"})
    result["directory"] = directory.relative_to(root).as_posix()
    result["evidence"] = ev.files
    ev.json("result.json", result)
    m = result.get("measurement") or {}
    return {"mode": "measure", "status": result["status"], "directory": result["directory"],
            "quantity": spec.quantity, "value_m": m.get("value_m"),
            "candidate_value_m": m.get("candidate_value_m"), "reasons": result["reasons"],
            "pixel_size_m": frame.pixel_size_m}


def discover(root: Path = ROOT, advisor: Any = None) -> dict[str, Any]:
    """Read-only discovery through the guarded client. Starts no run."""
    from src.microscope.sem_client import SEMClient

    with SEMClient() as client:
        track = client.list_challenges()
        details = [client.describe_challenge(str(c["id"])) for c in track if c.get("id")]
    rows = []
    for entry in details:
        try:
            spec = spec_from_challenge(entry)
            row = {"id": spec.task_id, "title": entry.get("title"), "specimen": spec.specimen,
                   "structure": spec.target_structure, "quantity": spec.quantity,
                   "selector": spec.selector, "tolerance_rel": spec.tolerance_rel,
                   "executable": spec.executable, "notes": list(spec.notes)}
        except ValueError as exc:
            row = {"id": entry.get("id"), "title": entry.get("title"), "error": str(exc)}
        if advisor is not None:
            row["advisor_interpretation"] = advisor.interpret_task(entry)
        rows.append(row)
    directory = root / "data" / "challenges"  # gitignored
    directory.mkdir(parents=True, exist_ok=True)
    name = run_id("track")
    (directory / f"{name}.json").write_text(
        json.dumps({"challenges": details, "interpretations": rows}, indent=2, default=str), encoding="utf-8")
    return {"mode": "discover", "status": "success", "file": f"data/challenges/{name}.json",
            "tasks": rows}
