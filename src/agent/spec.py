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
        specimen="mems", source="default_rehearsal",
        notes=("Limits from previous-session notes; unverified in this session.",),
    )


_QUANTITY_WORDS = [
    ("unit_period", r"\b(pitch|period|periodicity|repeat)\b"),
    ("gap", r"\b(gap|gaps|clearance|spacing between|separation)\b"),
    ("width", r"\b(width|linewidth|line width|cd|critical dimension)\b"),
]
_STRUCTURE_WORDS = [
    ("periodic_bands", r"\b(electrode|electrodes|finger|fingers|comb|grating|lines?|plates?|teeth)\b"),
    ("circle", r"\b(diameter|radius|pillar|hole|circle|disk|disc)\b"),
    ("pair_distance", r"\b(distance between|centre-to-centre|center-to-center)\b"),
]


def _first(patterns: list[tuple[str, str]], text: str) -> str | None:
    for name, pattern in patterns:
        if re.search(pattern, text, re.IGNORECASE):
            return name
    return None


def _tolerance(answer_format: Any) -> float | None:
    if not isinstance(answer_format, dict):
        return None
    tol = answer_format.get("tolerance")
    if isinstance(tol, dict):
        tol = tol.get("relative", tol.get("value"))
    if isinstance(tol, str):
        m = re.search(r"([\d.]+)\s*%", tol)
        return float(m[1]) / 100 if m else None
    if isinstance(tol, (int, float)) and not isinstance(tol, bool):
        return float(tol) / 100 if tol >= 1 else float(tol)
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
    text = " ".join(str(entry.get(k, "")) for k in ("title", "brief"))
    text += " " + (str(fmt) if fmt is not None else "")
    quantity = _first(_QUANTITY_WORDS, text) or "width"
    structure = _first(_STRUCTURE_WORDS, text) or "unknown"
    if quantity == "unit_period" and re.search(r"adjacent|neighbou?ring|centre-to-centre|center-to-center", text, re.I):
        quantity = "adjacent_spacing"
    selector = "auto"
    if re.search(r"\b(smallest|minimum|narrowest|closing)\b", text, re.I):
        selector = "min"
    elif re.search(r"\b(largest|maximum|widest)\b", text, re.I):
        selector = "max"
    locked = entry.get("locked")
    if isinstance(locked, dict):
        locked = [*locked.get("controls", []), *locked.get("actions", [])]
    notes = []
    tol = _tolerance(fmt)
    if tol is None:
        notes.append("Tolerance not found in answer_format; using 2 %.")
    return TaskSpec(
        target_structure=structure, quantity=quantity, selector=selector,
        tolerance_rel=tol or 0.02, budget=_budget(entry),
        locked=tuple(str(x) for x in (locked or [])),
        specimen=str(entry["specimen"]) if entry.get("specimen") else None,
        task_id=str(entry.get("id")) if entry.get("id") else None,
        source="challenge_json", notes=tuple(notes),
    )
