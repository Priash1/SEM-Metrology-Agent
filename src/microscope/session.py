"""Instrument sessions: one interface for the live sandbox and the offline twin.

``InstrumentSession`` exposes only what the autonomous workflow needs. Writes
are budget-checked before they are sent, validated against the instrument's
own schema, and never blindly retried after an ambiguous network failure.
"""

from __future__ import annotations

import json
import os
import time
from math import isclose, isfinite
from pathlib import Path
from typing import Any, Protocol

import numpy as np

from src.microscope.budget import BudgetGuard
from src.microscope.image_acquisition import Frame


class InstrumentError(RuntimeError):
    """A safe, user-facing instrument failure."""


class AmbiguousWrite(InstrumentError):
    """A write may or may not have been applied, and state could not confirm it."""


class InstrumentSession(Protocol):
    clock: dict[str, Any]

    def schema(self) -> dict[str, Any]: ...
    def state(self) -> dict[str, Any]: ...
    def set(self, **values: float) -> dict[str, Any]: ...
    def wait(self, seconds: float) -> dict[str, Any]: ...
    def image(self) -> np.ndarray: ...
    def close(self) -> None: ...


class Recorder:
    """Append-only JSONL log of every instrument operation (no secrets)."""

    def __init__(self, path: Path | None = None) -> None:
        self.path = path
        self.entries: list[dict[str, Any]] = []

    def __call__(self, op: str, **fields: Any) -> None:
        entry = {"t": round(time.time(), 3), "op": op, **fields}
        self.entries.append(entry)
        if self.path is not None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8") as file:
                file.write(json.dumps(entry, default=str) + "\n")


class ManagedSession:
    """Wrap a raw session with schema validation, budget and recording."""

    def __init__(self, raw: Any, budget: BudgetGuard, recorder: Recorder | None = None) -> None:
        self.raw = raw
        self.budget = budget
        self.record = recorder or Recorder()
        self.clock = dict(getattr(raw, "clock", None) or {"mode": "simulated", "scale": 1.0})
        self._schema: dict[str, Any] | None = None
        self.last_readouts: dict[str, Any] = {}

    # ----- reads (free in the documented rules) ---------------------------
    def schema(self) -> dict[str, Any]:
        if self._schema is None:
            self._schema = self.raw.schema()
            self.record("schema", controls=len(self._schema.get("controls", [])),
                        actions=list(self._schema.get("actions", [])))
        return self._schema

    def controls(self) -> dict[str, dict[str, Any]]:
        return {c["key"]: c for c in self.schema().get("controls", []) if "key" in c}

    def has(self, key: str) -> bool:
        return key in self.controls()

    def state(self) -> dict[str, Any]:
        state = self.raw.state()
        self.last_readouts = dict(state.get("readouts", {}))
        self.budget.note_server(state.get("run"))
        return state

    def image(self) -> np.ndarray:
        return np.asarray(self.raw.image())

    # ----- writes ---------------------------------------------------------
    def _clamp(self, key: str, value: float) -> float:
        spec = self.controls().get(key)
        if spec is None:
            raise InstrumentError(f"Control {key!r} is not offered by this instrument.")
        lo, hi = spec.get("min"), spec.get("max")
        if isinstance(lo, (int, float)):
            value = max(value, lo)
        if isinstance(hi, (int, float)):
            value = min(value, hi)
        return float(value)

    def set(self, **values: float) -> dict[str, Any]:
        if not values:
            return {"ok": True, "applied": {}}
        clean = {}
        for key, value in values.items():
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not isfinite(value):
                raise InstrumentError(f"Control {key!r} needs a finite number.")
            clean[key] = self._clamp(key, value)
        self.budget.charge_write(len(clean), label="set:" + ",".join(sorted(clean)))
        try:
            reply = self.raw.set(**clean)
        except InstrumentError:
            raise
        except Exception as exc:  # noqa: BLE001 - reconcile instead of retrying
            reply = self._reconcile(clean, exc)
        self.record("set", values=clean, reply_ok=reply.get("ok"), errors=reply.get("errors"))
        if reply.get("errors"):
            raise InstrumentError(f"Instrument refused controls: {sorted(reply['errors'])}")
        return reply

    def _reconcile(self, wanted: dict[str, float], exc: Exception) -> dict[str, Any]:
        """After an ambiguous failure, read state once. Never resend the write."""
        status = getattr(exc, "status", None)
        if isinstance(status, int) and 400 <= status < 500 and status not in (408, 429):
            raise InstrumentError(f"Control write refused (HTTP {status}).") from None
        try:
            current = self.raw.get()
        except Exception:  # noqa: BLE001
            raise AmbiguousWrite("Control write outcome unknown and state unreadable.") from None
        applied = all(
            isinstance(current.get(k), (int, float)) and isclose(current[k], v, rel_tol=1e-6, abs_tol=1e-12)
            for k, v in wanted.items()
        )
        self.record("reconcile", wanted=wanted, applied=applied)
        if not applied:
            raise AmbiguousWrite("Control write outcome unknown; state differs. Stopping safely.")
        return {"ok": True, "applied": wanted, "reconciled": True}

    def wait(self, seconds: float) -> dict[str, Any]:
        seconds = float(min(max(seconds, 0.01), 60.0))
        self.budget.charge_wait(seconds)
        reply = self.raw.wait(seconds)
        self.last_readouts = dict(reply.get("readouts", {}))
        self.budget.note_sim_time(reply.get("t"))
        return reply

    def close(self) -> None:
        self.raw.close()
        self.record("close")


def acquire_frame(session: ManagedSession, margin: float = 0.3) -> Frame:
    """Scan one complete fresh frame with the current settings and return it.

    After any control change, a full frame time is waited so that every row
    has been rescanned with the new settings (no stale rows).
    """
    readouts = session.last_readouts or session.state()["readouts"]
    frame_time = float(readouts.get("frameTime", 1.3))
    total = frame_time + margin
    if session.clock.get("mode") == "simulated":
        remaining, reply = total, {}
        while remaining > 1e-9:
            step = min(remaining, 60.0)
            reply = session.wait(step)
            remaining -= step
        readouts = dict(reply.get("readouts", readouts))
    else:
        time.sleep(total / float(session.clock.get("scale", 1.0) or 1.0))
        readouts = session.state()["readouts"]
    image = session.image()
    if image.dtype != np.uint16:
        image = image.astype(np.uint16)
    frame = Frame(image=image, readouts=readouts)
    session.record("acquire", mag=readouts.get("mag"), pixel=readouts.get("pixel"),
                   focus=readouts.get("focus"), shape=list(image.shape))
    return frame


def open_sandbox(
    budget: BudgetGuard,
    recorder: Recorder | None = None,
    specimen: str | None = None,
    seed: int | None = None,
    allow_beam_energy: bool = False,
) -> tuple[ManagedSession, Any]:
    """Open one guarded, unscored sandbox session. Returns (session, client).

    ``allow_beam_energy`` swaps in ``beam_energy_policy`` (default policy plus
    bounded ``hv``) before the session exists; nothing else changes.
    """
    from src.microscope.guard import SandboxPolicy, SessionRegistry, beam_energy_policy, install_guard
    from src.microscope.sem_client import SEMClientError, _connect

    url = os.getenv("SEMTWIN_URL", "").strip()
    key = os.getenv("SEMTWIN_KEY", "").strip()
    if not url or not key:
        raise SEMClientError("Set SEMTWIN_URL and SEMTWIN_KEY for live sandbox access.")
    client = _connect(url, key)  # already guarded by _connect
    transport = getattr(client, "_guard", None)
    if transport is None:  # pragma: no cover - _connect always installs it
        transport = install_guard(client, SandboxPolicy(), SessionRegistry())
    transport.on_request = budget.charge_http
    if allow_beam_energy:
        transport.policy = beam_energy_policy()
    raw = client.session(specimen=specimen, seed=seed)
    if not transport.registry.is_live(raw.id):
        client.close()
        raise InstrumentError("Sandbox session ownership could not be established.")
    return ManagedSession(raw, budget, recorder), client
