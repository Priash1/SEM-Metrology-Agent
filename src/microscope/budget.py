"""Centralized, conservative budget accounting for one instrument run.

Separate clocks and counters are kept because they mean different things:

* wall-clock time measured locally (monotonic),
* simulated instrument time reported by the server (``t`` from /wait),
* server-reported run counters (``state()['run']`` in scored runs, if present),
* instrument actions counted locally (conservative rules, see below),
* HTTP requests sent,
* Claude API spend in USD (application-level only).

Action rules are ambiguous in the public material (per call vs per key, and
whether waits count). The default ``conservative`` mode charges one action
per control key and one per wait. ``documented`` follows the official
semtwin MCP documentation ("time, beam dose and number of writes count
against the challenge budget"): one action per written key, waits cost
time but no action. ``per_call`` charges one action per write call. When
the server reports a counter, the larger of the local and server counts is
used, so a local undercount can never hide real usage.
"""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field
from typing import Any


class BudgetExceeded(RuntimeError):
    """An operation would leave less than the configured safety reserve."""


ACCOUNTING_MODES = ("conservative", "documented", "per_call")


@dataclass(frozen=True)
class BudgetLimits:
    wall_s: float | None = 600.0
    sim_s: float | None = None
    actions: int | None = 180
    http_requests: int | None = 3000
    llm_usd: float | None = 2.0
    reserve_fraction: float = 0.15
    accounting: str = "conservative"  # or "documented" / "per_call"

    def __post_init__(self) -> None:
        if not 0 <= self.reserve_fraction < 1:
            raise ValueError("reserve_fraction must be in [0, 1).")
        if self.accounting not in ACCOUNTING_MODES:
            raise ValueError(f"accounting must be one of {ACCOUNTING_MODES}.")


@dataclass
class BudgetGuard:
    limits: BudgetLimits = field(default_factory=BudgetLimits)
    actions: int = 0
    writes: int = 0
    waits: int = 0
    http_requests: int = 0
    sim_time_s: float = 0.0
    llm_usd: float = 0.0
    server: dict[str, Any] = field(default_factory=dict)
    _start: float = field(default_factory=time.monotonic, repr=False)
    _sim_start: float | None = field(default=None, repr=False)
    events: list[dict[str, Any]] = field(default_factory=list, repr=False)

    # ----- observation -------------------------------------------------
    @property
    def wall_s(self) -> float:
        return time.monotonic() - self._start

    def effective_actions(self) -> int:
        reported = self.server.get("actions_used")
        return max(self.actions, int(reported)) if isinstance(reported, (int, float)) else self.actions

    def note_sim_time(self, t: Any) -> None:
        if isinstance(t, (int, float)):
            if self._sim_start is None:
                self._sim_start = float(t)
            self.sim_time_s = float(t) - self._sim_start

    def note_server(self, run: Any) -> None:
        """Adopt server-reported counters (scored runs expose ``run``)."""
        if isinstance(run, dict):
            self.server.update({k: v for k, v in run.items() if isinstance(v, (int, float, str))})

    # ----- checks --------------------------------------------------------
    def _usable(self, limit: float | None) -> float:
        return float("inf") if limit is None else limit * (1 - self.limits.reserve_fraction)

    def remaining(self) -> dict[str, float]:
        lim = self.limits
        return {
            "actions": self._usable(lim.actions) - self.effective_actions(),
            "wall_s": self._usable(lim.wall_s) - self.wall_s,
            "sim_s": self._usable(lim.sim_s) - self.sim_time_s,
            "http_requests": self._usable(lim.http_requests) - self.http_requests,
            "llm_usd": (float("inf") if lim.llm_usd is None else lim.llm_usd) - self.llm_usd,
        }

    def can_afford(self, actions: int = 0, wall_s: float = 0.0, sim_s: float = 0.0) -> bool:
        left = self.remaining()
        return (
            left["actions"] >= actions and left["wall_s"] >= wall_s
            and left["sim_s"] >= sim_s and left["http_requests"] >= 1
        )

    def require(self, actions: int = 0, wall_s: float = 0.0, sim_s: float = 0.0, what: str = "") -> None:
        if not self.can_afford(actions, wall_s, sim_s):
            raise BudgetExceeded(
                f"Budget reserve reached before {what or 'operation'}: {self.snapshot()}"
            )

    # ----- charging ------------------------------------------------------
    def write_cost(self, n_keys: int) -> int:
        return 1 if self.limits.accounting == "per_call" else n_keys

    def wait_cost(self) -> int:
        return 1 if self.limits.accounting == "conservative" else 0

    def eval_cost(self, n_keys: int = 1) -> int:
        """Actions for one set + fresh frame (the unit of every optimiser step)."""
        return self.write_cost(n_keys) + self.wait_cost()

    def charge_write(self, n_keys: int, label: str = "set") -> None:
        cost = self.write_cost(n_keys)
        self.require(actions=cost, what=label)
        self.actions += cost
        self.writes += 1
        self.events.append({"t_wall": round(self.wall_s, 3), "op": label, "actions": cost})

    def charge_wait(self, seconds: float) -> None:
        cost = self.wait_cost()
        self.require(actions=cost, sim_s=seconds, what="wait")
        self.actions += cost
        self.waits += 1

    def charge_http(self, label: str = "") -> None:
        if self.limits.http_requests is not None and self.http_requests >= self.limits.http_requests:
            raise BudgetExceeded("HTTP request limit reached.")
        self.http_requests += 1

    def charge_llm(self, usd: float) -> None:
        self.llm_usd += max(0.0, float(usd))

    def snapshot(self) -> dict[str, Any]:
        return {
            "accounting": self.limits.accounting,
            "actions_counted": self.actions,
            "actions_effective": self.effective_actions(),
            "writes": self.writes,
            "waits": self.waits,
            "http_requests": self.http_requests,
            "wall_s": round(self.wall_s, 3),
            "sim_time_s": round(self.sim_time_s, 3),
            "llm_usd": round(self.llm_usd, 4),
            "server_reported": dict(self.server),
            "limits": asdict(self.limits),
        }
