"""Sandbox-only enforcement at the HTTP transport layer.

Every request made by a live semtwin client passes through ``GuardedTransport``
before any byte leaves the process. The policy is an explicit allowlist of the
documented operations needed for read-only discovery and unscored sandbox
development. Anything else, including scored-run start, submit, give-up,
feedback, registration, restart and access to sessions this process did not
create, is refused locally and never transmitted.
"""

from __future__ import annotations

import json
import re
import threading
from dataclasses import dataclass, field
from math import isfinite
from typing import Any

import httpx


class SafetyViolation(RuntimeError):
    """A request was refused locally by the sandbox safety policy."""


# Controls the autonomous workflow may change. Unknown keys are denied. The
# instrument schema is checked separately at the session layer.
DEFAULT_CONTROLS = frozenset({
    "mag", "focus", "stageX", "stageY", "stigX", "stigY",
    "contrast", "brightness", "dwell", "srot",
})
# Beam energy is NOT in the default allowlist. Only the comb narrow-gap
# sandbox task opts in (``beam_energy_policy``), and then only to values in
# this range (volts): it can lower the landing energy and restore it, never
# raise it above the 15 kV start.
BEAM_ENERGY_CONTROL = "hv"
BEAM_ENERGY_BOUNDS_V = (3000.0, 15000.0)
# No instrument actions are needed: acquisition uses /wait + /image, and the
# automatic procedures are locked in scored runs. Keep the default empty.
DEFAULT_ACTIONS: frozenset[str] = frozenset()
_SESSION_BODY_KEYS = frozenset({"specimen", "seed"})
_ID = r"[A-Za-z0-9_-][A-Za-z0-9._-]{0,127}"
_SESSION = re.compile(rf"^/v1/sessions/(?P<sid>{_ID})(?:/(?P<op>[a-z-]+))?$")
_READ_ONLY = {
    ("GET", "/v1/info"), ("GET", "/v1/me"),
    ("GET", "/v1/challenges"), ("GET", "/v1/sessions"),
}
_CHALLENGE = re.compile(rf"^/v1/challenges/{_ID}$")
_SESSION_READS = frozenset({"schema", "controls", "readouts", "state", "image"})


@dataclass
class SessionRegistry:
    """Track sandbox sessions created by this process. Nothing else is ours."""

    max_created: int = 1
    owned: set[str] = field(default_factory=set)
    closed: set[str] = field(default_factory=set)
    created: int = 0
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def is_live(self, sid: str) -> bool:
        return sid in self.owned and sid not in self.closed

    def reserve(self) -> None:
        """Check the quota. A refused (429/503) creation does not consume it."""
        if self.created >= self.max_created:
            raise SafetyViolation("Sandbox session quota for this process is used.")

    def adopt(self, sid: str) -> None:
        with self._lock:
            self.created += 1
            self.owned.add(sid)


@dataclass(frozen=True)
class SandboxPolicy:
    """Explicit allowlist. Deny unknown operations by default."""

    controls: frozenset[str] = DEFAULT_CONTROLS
    actions: frozenset[str] = DEFAULT_ACTIONS
    max_wait_s: float = 60.0
    bounds: tuple[tuple[str, float, float], ...] = ()  # (key, min, max) value limits

    def check(self, method: str, path: str, body: Any, registry: SessionRegistry) -> str:
        """Return a short label for an allowed request or raise SafetyViolation."""
        method = method.upper()
        if (method, path) in _READ_ONLY or (method == "GET" and _CHALLENGE.match(path)):
            return "read"
        if (method, path) == ("POST", "/v1/sessions"):
            if body is not None and (
                not isinstance(body, dict) or not set(body) <= _SESSION_BODY_KEYS
            ):
                raise SafetyViolation("Sandbox creation accepts only specimen and seed.")
            return "create_sandbox"
        match = _SESSION.match(path)
        if not match:
            raise SafetyViolation(f"Operation not on the sandbox allowlist: {method} {path}")
        sid, op = match["sid"], match["op"]
        if not registry.is_live(sid):
            raise SafetyViolation("Refusing to touch a session not created by this process.")
        if op is None:
            if method == "DELETE":
                return "close_owned"
        elif method == "GET" and op in _SESSION_READS:
            return "session_read"
        elif method == "POST" and op == "controls":
            self._check_controls(body)
            return "write_controls"
        elif method == "POST" and op == "wait":
            seconds = body.get("seconds") if isinstance(body, dict) else None
            if (
                isinstance(seconds, bool) or not isinstance(seconds, (int, float))
                or not isfinite(seconds) or not 0 < seconds <= self.max_wait_s
            ):
                raise SafetyViolation("Wait must be a finite positive number of seconds.")
            return "wait"
        elif method == "POST" and op == "actions":
            name = body.get("name") if isinstance(body, dict) else None
            if not isinstance(name, str) or name not in self.actions or name.startswith("auto"):
                raise SafetyViolation("Instrument action not on the allowlist.")
            return "action"
        raise SafetyViolation(f"Session operation not on the allowlist: {method} {op}")

    def _check_controls(self, body: Any) -> None:
        values = body.get("values") if isinstance(body, dict) else None
        if not isinstance(values, dict) or not values or set(body) != {"values"}:
            raise SafetyViolation("Control writes must contain a non-empty values object.")
        unknown = set(values) - self.controls
        if unknown:
            raise SafetyViolation(f"Control keys not on the allowlist: {sorted(unknown)}")
        for value in values.values():
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not isfinite(value):
                raise SafetyViolation("Control values must be finite numbers.")
        for key, lo, hi in self.bounds:
            if key in values and not lo <= values[key] <= hi:
                raise SafetyViolation(f"Control {key!r} outside its sandbox range [{lo}, {hi}].")


def beam_energy_policy() -> SandboxPolicy:
    """Default sandbox policy plus bounded beam energy (narrow-gap task only).

    Every other rule is identical: scored runs, submissions, automatic
    procedures and foreign sessions stay refused.
    """
    lo, hi = BEAM_ENERGY_BOUNDS_V
    return SandboxPolicy(controls=DEFAULT_CONTROLS | {BEAM_ENERGY_CONTROL},
                         bounds=((BEAM_ENERGY_CONTROL, lo, hi),))


def _relative(path: str, base_path: str) -> str:
    if base_path and path.startswith(base_path):
        path = path[len(base_path):]
    return path or "/"


class GuardedTransport(httpx.BaseTransport):
    """Check each request against the policy before forwarding it."""

    def __init__(
        self,
        inner: httpx.BaseTransport,
        policy: SandboxPolicy | None = None,
        registry: SessionRegistry | None = None,
        base_path: str = "",
        on_request: Any = None,
    ) -> None:
        self.inner = inner
        self.policy = policy or SandboxPolicy()
        self.registry = registry or SessionRegistry()
        self.base_path = base_path.rstrip("/")
        self.on_request = on_request  # e.g. BudgetGuard.charge_http
        self.log: list[dict[str, Any]] = []

    def handle_request(self, request: httpx.Request) -> httpx.Response:
        path = _relative(request.url.path, self.base_path)
        body = None
        content = request.read()
        if content:
            try:
                body = json.loads(content)
            except (UnicodeDecodeError, json.JSONDecodeError):
                raise SafetyViolation("Refusing a request with a non-JSON body.") from None
        try:
            label = self.policy.check(request.method, path, body, self.registry)
        except SafetyViolation:
            self.log.append({"method": request.method, "path": path, "allowed": False})
            raise
        if label == "create_sandbox":
            self.registry.reserve()
        if self.on_request is not None:
            self.on_request(label)
        self.log.append({"method": request.method, "path": path, "allowed": True, "op": label})
        response = self.inner.handle_request(request)
        if label == "create_sandbox" and response.status_code < 400:
            response.read()
            sid = json.loads(response.content).get("id")
            if not isinstance(sid, str) or not re.fullmatch(_ID, sid):
                raise SafetyViolation("Sandbox creation returned an invalid session id.")
            self.registry.adopt(sid)
        elif label == "close_owned" and response.status_code < 400:
            self.registry.closed.add(_SESSION.match(path)["sid"])
        return response

    def close(self) -> None:
        self.inner.close()


def install_guard(
    client: Any,
    policy: SandboxPolicy | None = None,
    registry: SessionRegistry | None = None,
    on_request: Any = None,
    inner: httpx.BaseTransport | None = None,
) -> GuardedTransport:
    """Replace a semtwin client's httpx client with a guarded one.

    The original client is closed before any request is made, so there is no
    unguarded connection left to use.
    """
    old = getattr(client, "http", None)
    if not isinstance(old, httpx.Client):
        raise SafetyViolation("Cannot guard a client without an httpx transport.")
    base = httpx.URL(client.url)
    transport = GuardedTransport(
        inner or httpx.HTTPTransport(retries=0), policy, registry,
        base_path=base.path, on_request=on_request,
    )
    client.http = httpx.Client(
        base_url=client.url, headers=dict(old.headers), timeout=old.timeout,
        transport=transport,
    )
    old.close()
    return transport
