"""Image-based focus and astigmatism optimisation using manual controls only.

No automatic instrument procedure (autoFocus, autoStig, ...) is used: these
are locked in scored runs and are not on the safety allowlist.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

import cv2
import numpy as np

from src.microscope.image_acquisition import Frame
from src.microscope.session import ManagedSession, acquire_frame


def sharpness(image: np.ndarray, roi: tuple[int, int, int, int] | None = None) -> float:
    """Absolute band-pass energy (higher is sharper); compare within one search only.

    Difference of Gaussians (sigma 1.2 and 4 px) after a 3x3 median that
    suppresses single-row scan streaks. The score is deliberately *not*
    normalised by the image's own variance: a variance-normalised score
    rises again far from focus once the signal is blurred away and noise
    dominates, which misleads any early-stopping search. Brightness and
    contrast are constant during a search, so the absolute energy decreases
    monotonically to a noise floor on both sides of focus.
    """
    data = image.astype(np.float32)
    if roi is not None:
        x, y, w, h = roi
        data = data[y:y + h, x:x + w]
    full_scale = 65535.0 if image.dtype == np.uint16 else 255.0 if image.dtype == np.uint8 else 1.0
    data = cv2.medianBlur(data, 3) / full_scale
    band = cv2.GaussianBlur(data, (0, 0), 1.2) - cv2.GaussianBlur(data, (0, 0), 4.0)
    return float(np.mean(band * band) * 1e4)


def parse_dof_m(readouts: dict[str, Any]) -> float | None:
    """Read the depth of field from the lens panel text, if the instrument shows it."""
    text = str((readouts.get("panel") or {}).get("lensMeta", ""))
    match = re.search(r"DoF\s*[≈~=]\s*([\d.]+)\s*(nm|µm|um|mm)", text)
    if not match:
        return None
    scale = {"nm": 1e-9, "µm": 1e-6, "um": 1e-6, "mm": 1e-3}[match[2]]
    return float(match[1]) * scale


def _vertex(xs: np.ndarray, ys: np.ndarray) -> float | None:
    """Parabola vertex of log-score through the peak and its two neighbours.

    Only the bracketing points are used: far points (e.g. the initial
    setting) lie outside the Gaussian core and would bias the fit.
    """
    order = np.argsort(xs)
    xs, ys = np.asarray(xs, float)[order], np.log(np.maximum(np.asarray(ys, float)[order], 1e-12))
    best = int(np.argmax(ys))
    if best == 0 or best == len(xs) - 1:
        return None
    x3, y3 = xs[best - 1:best + 2], ys[best - 1:best + 2]
    a, b, _ = np.polyfit(x3, y3, 2)
    if a >= 0:
        return None
    return float(np.clip(-b / (2 * a), x3[0], x3[-1]))


@dataclass
class SearchResult:
    control: str
    best: float
    start: float
    history: list[dict[str, float]] = field(default_factory=list)
    fitted: bool = False
    score: float = 0.0
    base_score: float = 0.0
    evaluations: int = 0
    stopped: str = ""
    frame: Frame | None = None  # fresh frame at ``best`` when one already exists

    @property
    def gain(self) -> float:
        return self.score / max(self.base_score, 1e-12) - 1


def peak_search(
    session: ManagedSession, control: str, x0: float, step: float, *,
    base_score: float | None = None, known: dict[float, float] | None = None,
    max_evals: int = 5, grow: float = 1.0, min_gain: float = 0.0,
    reserve_actions: int = 0, roi: tuple[int, int, int, int] | None = None,
    lo: float | None = None, hi: float | None = None, label: str = "",
    flat_tol: float = 0.0, widen_on_flat: bool = False,
) -> SearchResult:
    """Bounded 1-D hill climb with early stopping and a parabolic finish.

    * ``base_score`` is the sharpness of a fresh frame already taken at the
      current value ``x0`` (reused, not re-measured). ``known`` adds other
      already measured points.
    * Probe one side; probe the other side only if the first did not
      improve; march outward (step multiplied by ``grow`` each time) only
      while the score keeps rising; stop at the first decrease.
    * At most ``max_evals`` new frames, and never an evaluation that would
      leave fewer than ``reserve_actions`` actions for later mandatory steps.
    * ``flat_tol``: relative score change treated as noise. With
      ``widen_on_flat`` a flat neighbourhood triples the step (up to twice)
      instead of fitting noise; used for coarse focus far from focus.
    * If the relative gain is below ``min_gain`` the control is restored to
      ``x0`` (no change is kept for noise-level improvements).
    """
    spec = session.controls().get(control, {})
    lo = spec.get("min", -np.inf) if lo is None else lo
    hi = spec.get("max", np.inf) if hi is None else hi
    clip = lambda v: float(np.clip(v, lo, hi))
    tried: dict[float, float] = dict(known or {})
    frames: dict[float, Frame] = {}
    history: list[dict[str, float]] = []
    state = {"evals": 0, "stopped": "", "current": None}
    cost = session.budget.eval_cost(1)

    def measure(value: float) -> float | None:
        value = clip(value)
        if value in tried:
            return tried[value]
        if state["evals"] >= max_evals:
            state["stopped"] = state["stopped"] or "max_evals"
            return None
        if not session.budget.can_afford(actions=cost + reserve_actions):
            state["stopped"] = "budget_reserve"
            return None
        session.set(**{control: value})
        state["current"] = value
        frame = acquire_frame(session)
        score = sharpness(frame.image, roi)
        tried[value], frames[value] = score, frame
        state["evals"] += 1
        history.append({control: value, "score": score, "stage": label})
        return score

    x0 = clip(x0)
    if base_score is not None:
        tried[x0] = float(base_score)
        state["current"] = x0
    base = measure(x0) if x0 not in tried else tried[x0]
    if base is None:
        return SearchResult(control, x0, x0, history, stopped=state["stopped"] or "budget_reserve")

    # Direction: start from the best point known so far (e.g. a prior).
    direction = 0
    for _widen in range(3):
        best_x = max(tried, key=tried.get)
        probes = []
        for sign in (+1, -1):
            if (best_x + sign * step > hi) or (best_x + sign * step < lo):
                continue
            score = measure(best_x + sign * step)
            if score is None:
                break
            probes.append(score)
            if score > tried[best_x] * (1 + flat_tol):
                direction = sign
                break
        if direction or len(probes) < 2:
            break
        # Both neighbours within noise of the centre: on the far-defocus
        # floor (or a plateau). Widen the step instead of fitting noise.
        if max(probes) < tried[best_x] * (1 - flat_tol) or not widen_on_flat:
            break
        step *= 3.0
        state["stopped"] = "widened"
    if direction:
        dx, x = step, best_x + direction * step
        while True:
            dx *= grow
            nxt = clip(x + direction * dx)
            if nxt == x:
                state["stopped"] = "control_limit"
                break
            score = measure(nxt)
            if score is None or score <= tried[x]:
                break
            x = nxt

    xs = np.array(sorted(tried))
    ys = np.array([tried[v] for v in xs])
    peak = float(xs[int(np.argmax(ys))])
    vertex = _vertex(xs, ys)
    fitted = vertex is not None
    target = vertex if fitted else peak
    best_score = float(ys.max())
    gain = best_score / max(base, 1e-12) - 1
    if gain < min_gain:
        target, state["stopped"] = x0, state["stopped"] or "gain_below_threshold"
    # Snap to an already imaged value when the fit is within 15 % of a step:
    # avoids a write + frame that cannot change the result meaningfully.
    near = min(tried, key=lambda v: abs(v - target))
    if abs(near - target) <= 0.15 * step:
        target = near
    frame = None
    if state["current"] != target:
        session.set(**{control: target})
    elif target in frames:
        frame = frames[target]
    return SearchResult(control, float(target), x0, history, fitted, best_score, float(base),
                        state["evals"], state["stopped"] or "converged", frame)


def _dof(readouts: dict[str, Any]) -> float:
    dof = parse_dof_m(readouts)
    if dof is None:  # Fall back to a fraction of the field width.
        dof = 0.25 * float(readouts.get("hfw", 1e-4))
    return dof


def coarse_focus(
    session: ManagedSession, readouts: dict[str, Any], current: float, base_score: float, *,
    max_evals: int = 7, reserve_actions: int = 0, roi: tuple[int, int, int, int] | None = None,
) -> SearchResult:
    """Coarse focus: start at the stage working distance prior, step = DoF.

    The current focus and its already-measured score are reused as a known
    point; the step grows by 1.5x per march step to reach a far focus in a
    few frames.
    """
    step = float(np.clip(_dof(readouts), 5e-6, 300e-6))
    wd = (readouts.get("stage") or {}).get("wd")
    start = float(wd) if isinstance(wd, (int, float)) and wd > 0 else current
    known = {float(current): float(base_score)}
    if abs(start - current) < 0.5 * step:
        start = current
    return peak_search(session, "focus", start, step,
                       base_score=base_score if start == current else None,
                       known=known, max_evals=max_evals, grow=1.5, flat_tol=0.03,
                       widen_on_flat=True, reserve_actions=reserve_actions, roi=roi,
                       label="coarse")


def fine_focus(
    session: ManagedSession, readouts: dict[str, Any], current: float, base_score: float, *,
    max_evals: int = 4, reserve_actions: int = 0, roi: tuple[int, int, int, int] | None = None,
    label: str = "fine",
) -> SearchResult:
    """Fine focus around the current value with step = DoF at this magnification.

    A one-DoF step is the smallest change that reliably changes the score
    above frame noise (half-DoF steps were flat in the live sandbox run).
    """
    step = float(np.clip(_dof(readouts), 1e-6, 100e-6))
    return peak_search(session, "focus", current, step, base_score=base_score,
                       max_evals=max_evals, min_gain=0.0,
                       reserve_actions=reserve_actions, roi=roi, label=label)


def optimize_stigmation(
    session: ManagedSession, base_score: float, *, delta_fraction: float = 0.15,
    max_evals_per_axis: int = 4, min_gain: float = 0.03, reserve_actions: int = 0,
    roi: tuple[int, int, int, int] | None = None,
) -> list[SearchResult | dict[str, Any]]:
    """Per-axis bounded search on stigX then stigY.

    The first probe is 15 % of the half-range; marching grows the step 1.5x.
    An axis whose best gain is below ``min_gain`` (frame noise is ~1-2 %) is
    restored and costs only its probes.
    """
    results: list[SearchResult | dict[str, Any]] = []
    controls = session.controls()
    score = float(base_score)
    for axis in ("stigX", "stigY"):
        spec = controls.get(axis)
        if spec is None:
            results.append({"control": axis, "skipped": "not offered by the instrument"})
            continue
        lo, hi = spec.get("min", -1.0), spec.get("max", 1.0)
        current = float(session.state()["controls"].get(axis, 0.0))
        r = peak_search(session, axis, current, delta_fraction * (hi - lo) / 2,
                        base_score=score, max_evals=max_evals_per_axis, grow=1.5,
                        min_gain=min_gain, reserve_actions=reserve_actions, roi=roi, label=axis)
        results.append(r)
        if r.best != current:
            score = r.score
    return results


def stage_delta(frame: Frame, u: float, v: float, signs: tuple[int, int]) -> tuple[float, float]:
    """Stage move (m) that brings image point (u, v) to the frame centre."""
    h, w = frame.image.shape
    p = frame.pixel_size_m
    return signs[0] * (u - (w - 1) / 2) * p, signs[1] * (v - (h - 1) / 2) * p
