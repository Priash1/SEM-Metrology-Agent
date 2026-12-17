"""Validated task specification shared by every measurement family.

A spec can come from an official challenge entry (read-only discovery JSON),
from Claude's structured interpretation of a brief, or from the documented
default rehearsal. Each source is validated by the same rules, and text from
challenge briefs is treated as untrusted data.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from typing import Any

from src.measurement.decision import QUANTITIES, SELECTORS
from src.microscope.budget import BudgetLimits

STRUCTURES = ("periodic_bands", "isolated_line", "circle", "pair_distance", "unknown")
POLARITIES = ("bright", "dark")
# Families the shared framework can execute today (see TASK_COVERAGE.md).
EXECUTABLE = {("periodic_bands", q) for q in QUANTITIES}


@dataclass(frozen=True)
class TaskSpec:
    target_structure: str
    quantity: str
    selector: str = "auto"
    unit: str = "m"
    tolerance_rel: float = 0.02
    budget: BudgetLimits = field(default_factory=BudgetLimits)
    locked: tuple[str, ...] = ()
    specimen: str | None = None
    polarity: str = "bright"
    task_id: str | None = None
    source: str = "default_rehearsal"
    notes: tuple[str, ...] = ()
    # Repeat structure the task definition implies (band types per repeat
    # unit), e.g. 2 for an interdigitated comb of moving and fixed fingers.
    # None = not implied; the measurement then accepts any repeat unit.
    bands_per_unit: int | None = None

    def __post_init__(self) -> None:
        if self.target_structure not in STRUCTURES:
            raise ValueError(f"Unknown target structure {self.target_structure!r}.")
        if self.quantity not in QUANTITIES:
            raise ValueError(f"Unknown quantity {self.quantity!r}.")
        if self.selector not in SELECTORS:
            raise ValueError(f"Unknown selector {self.selector!r}.")
        if self.unit != "m":
            raise ValueError("Results are reported in SI metres.")
        if not 0 < self.tolerance_rel < 0.5:
            raise ValueError("Relative tolerance must be in (0, 0.5).")
        if self.polarity not in POLARITIES:
            raise ValueError("Polarity must be bright or dark.")
        if self.bands_per_unit is not None and not 1 <= self.bands_per_unit <= 4:
            raise ValueError("bands_per_unit must be 1..4 or None.")

    @property
    def executable(self) -> bool:
        return (self.target_structure, self.quantity) in EXECUTABLE

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def default_mems_spec(quantity: str = "width", selector: str = "auto") -> TaskSpec:
    """Sandbox rehearsal defaults.

    Tolerance 2 %, 600 s and 180 actions are the MEMS electrode-width figures
    recorded in the previous session's notes from read-only discovery. They
    were not re-verified in this session (no credentials), so they are
    rehearsal limits only and are overridden by any official challenge JSON.
    """
    return TaskSpec(
        target_structure="periodic_bands", quantity=quantity, selector=selector,
        tolerance_rel=0.02, budget=BudgetLimits(wall_s=600.0, actions=180),
        specimen="mems", source="default_rehearsal", bands_per_unit=2,
        notes=("Limits from previous-session notes; unverified in this session.",),
    )


_QUANTITY_WORDS = [
    ("unit_period", r"\b(pitch|period|periodicity|repeat|row spacing|centre-to-centre spacing|center-to-center spacing|centre-to-centre distance|center-to-center distance)\b"),
    ("gap", r"\b(gap|gaps|clearance|spacing between|separation)\b"),
    ("width", r"\b(width|linewidth|line width|cd|critical dimension)\b"),
]
_STRUCTURE_WORDS = [
    ("periodic_bands", r"\b(electrode|electrodes|finger|fingers|comb|grating|lines?|plates?|teeth|lattice|turns)\b"),
    ("circle", r"\b(diameter|radius|pillar|hole|circle|disk|disc)\b"),
    ("pair_distance", r"\b(distance between|centre-to-centre|center-to-center)\b"),
]


def _first(patterns: list[tuple[str, str]], text: str) -> str | None:
    for name, pattern in patterns:
        if re.search(pattern, text, re.IGNORECASE):
            return name
    return None


def _tolerance(answer_format: Any, text: str = "") -> float | None:
    """Relative tolerance from answer_format, else from the brief's wording."""
    if isinstance(answer_format, dict):
        tol = answer_format.get("tolerance")
        if isinstance(tol, dict):
            tol = tol.get("relative", tol.get("value"))
        if isinstance(tol, str):
            m = re.search(r"([\d.]+)\s*%", tol)
            if m:
                return float(m[1]) / 100
        elif isinstance(tol, (int, float)) and not isinstance(tol, bool):
            return float(tol) / 100 if tol >= 1 else float(tol)
    m = re.search(r"(?:relative\s+)?error\s+must\s+be\s+at\s+most\s+([\d.]+)\s*%", text, re.I)
    if m:
        return float(m[1]) / 100
    return None


def _budget(entry: dict[str, Any]) -> BudgetLimits:
    budget = entry.get("budget") if isinstance(entry.get("budget"), dict) else {}
    def num(*names):
        for n in names:
            v = budget.get(n)
            if isinstance(v, (int, float)) and not isinstance(v, bool) and v > 0:
                return v
        return None
    return BudgetLimits(wall_s=num("time", "seconds", "time_s", "wall"),
                        actions=num("actions", "writes"))


def spec_from_challenge(entry: dict[str, Any]) -> TaskSpec:
    """Deterministic keyword interpretation of an official challenge entry.

    Fields absent from the entry stay unknown (target 'unknown' is not
    executable). Never infer geometry or answers from the description.
    """
    fmt = entry.get("answer_format")
    brief = str(entry.get("brief", ""))
    # Drop the boilerplate shared by every official task (start conditions,
    # submission rules) so it cannot trigger task-specific keywords.
    brief = re.sub(r"Use one metrology algorithm across all \d+ tasks\.\s*", "", brief)
    brief = re.split(r"\s*The microscope starts", brief)[0]
    text = str(entry.get("title", "")) + " " + brief
    text += " " + (str(fmt) if fmt is not None else "")
    quantity = _first(_QUANTITY_WORDS, text) or "width"
    structure = _first(_STRUCTURE_WORDS, text) or "unknown"
    if quantity == "unit_period":
        # "adjacent moving fingers ... skip the fixed finger between them" is
        # the same-type repeat (unit period); plain "adjacent teeth/lines" on
        # a single-population grating is the adjacent spacing. For a uniform
        # grating the two coincide, so the decision layer checks consistency.
        if re.search(r"skip|same[- ]type|moving .*fingers", text, re.I):
            quantity = "unit_period"
        elif re.search(r"adjacent|neighbou?ring", text, re.I):
            quantity = "adjacent_spacing"
    selector = "auto"
    if re.search(r"\b(smallest|minimum|narrowest|narrower|smaller|closing)\b", text, re.I):
        selector = "min"
    elif re.search(r"\b(largest|maximum|widest|wider|larger)\b", text, re.I):
        selector = "max"
    # An interdigitated comb (moving + fixed fingers) has two band types per
    # repeat unit; the official MEMS definitions (skip the fixed finger, the
    # two gaps beside a moving finger, a finger on the comb) all rely on it.
    bands_per_unit = 2 if re.search(r"\bcomb\b|moving .*finger|fixed finger|two gaps", text, re.I) else None
    locked = entry.get("locked")
    if isinstance(locked, dict):
        locked = [*locked.get("controls", []), *locked.get("actions", [])]
    notes = []
    tol = _tolerance(fmt, text)
    if tol is None:
        notes.append("Tolerance not found in answer_format or brief; using 2 %.")
    if re.search(r"dimensionless|ratio|duty cycle", text, re.I):
        structure = "unknown"  # ratio tasks are not executable by this recipe yet
        notes.append("Dimensionless ratio task: not executable by the band recipe.")
    if re.search(r"\bband from the left\b|\bfirst band|\bsecond band|\bthird band|\bfourth band", text, re.I):
        structure = "unknown"
        notes.append("Indexed band selection (n-th band from the left) is not implemented.")
    if re.search(r"\bheight\b", text, re.I):
        structure = "unknown"
        notes.append("Height-from-tilt task: not executable by the band recipe.")
    return TaskSpec(
        target_structure=structure, quantity=quantity, selector=selector,
        tolerance_rel=tol or 0.02, budget=_budget(entry),
        locked=tuple(str(x) for x in (locked or [])),
        specimen=str(entry["specimen"]) if entry.get("specimen") else None,
        task_id=str(entry.get("id")) if entry.get("id") else None,
        source="challenge_json", notes=tuple(notes), bands_per_unit=bands_per_unit,
    )


def load_challenges(path: str) -> list[dict[str, Any]]:
    """Read a saved read-only challenge listing (list, or {"challenges": [...]})."""
    import json
    with open(path, encoding="utf-8-sig") as fh:
        data = json.load(fh)
    if isinstance(data, dict):
        data = data.get("challenges") or [data.get("challenge", data)]
    if not isinstance(data, list):
        raise ValueError("Challenge JSON must be a list or contain a 'challenges' list.")
    return [c for c in data if isinstance(c, dict)]


def spec_for_task(path: str, task_id: str | None) -> TaskSpec:
    entries = load_challenges(path)
    if task_id is None:
        if len(entries) != 1:
            raise ValueError(f"{len(entries)} challenges in {path}; pass --task-id.")
        return spec_from_challenge(entries[0])
    for e in entries:
        if e.get("id") == task_id:
            return spec_from_challenge(e)
    raise ValueError(f"Task {task_id!r} not found in {path}.")
