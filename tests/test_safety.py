"""Prove prohibited requests are never transmitted, using an intercepted transport.

The real semtwin client is used with httpx.MockTransport standing in for the
network: anything that reaches ``wire`` would have been sent to a server.
No test talks to a real server.
"""

import json

import httpx
import numpy as np
import pytest

semtwin = pytest.importorskip("semtwin")

from src.microscope.budget import BudgetExceeded, BudgetGuard, BudgetLimits  # noqa: E402
from src.microscope.guard import (  # noqa: E402
    SafetyViolation,
    SandboxPolicy,
    SessionRegistry,
    install_guard,
)
from src.microscope.session import AmbiguousWrite, ManagedSession  # noqa: E402


class Wire:
    """Fake server. Records every request that would have left the process."""

    def __init__(self, refuse_first_create: bool = False) -> None:
        self.sent: list[tuple[str, str, object]] = []
        self.refuse_first_create = refuse_first_create

    def __call__(self, request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content) if request.content else None
        path = request.url.path
        self.sent.append((request.method, path, body))
        if path.endswith("/v1/sessions") and request.method == "POST":
            if self.refuse_first_create:
                self.refuse_first_create = False
                return httpx.Response(429, json={"detail": "slow", "code": "rate_limited"},
                                      headers={"retry-after": "0.01"})
            return httpx.Response(200, json={"id": "sbx1", "clock": {"mode": "simulated", "scale": 1}})
        if path.endswith("/v1/sessions") and request.method == "GET":
            return httpx.Response(200, json={"sessions": [
                {"id": "run9", "clock": {"mode": "simulated"}, "challenge": "c1"},
                {"id": "sbx1", "clock": {"mode": "simulated"}, "challenge": None},
            ]})
        if path.endswith("/image"):
            import cv2
            ok, png = cv2.imencode(".png", np.zeros((4, 4), np.uint16))
            return httpx.Response(200, content=png.tobytes())
        if path.endswith("/controls") and request.method == "POST":
            return httpx.Response(200, json={"ok": True, "applied": body["values"], "errors": {}})
        return httpx.Response(200, json={"ok": True, "challenges": [], "t": 1.0, "readouts": {}})


def _client(wire: Wire, base: str = "https://twin.invalid", **kw):
    client = semtwin.Client(base, "k" * 24)
    guard = install_guard(client, inner=httpx.MockTransport(wire), **kw)
    return client, guard


@pytest.mark.parametrize("call", [
    lambda c: c.start("c1"),
    lambda c: c.feedback("c1", 5, 3),
    lambda c: c.plays(),
    lambda c: c.leaderboard(),
    lambda c: c.request("POST", "/v1/register", json={"team": "x", "operator": "y"}),
    lambda c: c.request("POST", "/v1/challenges/c1/restart"),
    lambda c: c.request("PUT", "/v1/challenges/c1"),
])
def test_scored_and_unknown_operations_never_reach_the_wire(call):
    wire = Wire()
    client, guard = _client(wire)
    with pytest.raises(SafetyViolation):
        call(client)
    assert wire.sent == []
    assert guard.log and guard.log[-1]["allowed"] is False


def test_foreign_sessions_cannot_be_modified_read_or_closed():
    wire = Wire()
    client, _ = _client(wire)
    sessions = client.sessions()  # read-only listing is allowed
    foreign = next(s for s in sessions if s.id == "run9")
    for op in (lambda: foreign.set(mag=1000), lambda: foreign.close(), lambda: foreign.image(),
               lambda: foreign.submit(value=1e-6), lambda: foreign.give_up(),
               lambda: foreign.act("photo"), lambda: foreign.wait(1.0)):
        with pytest.raises(SafetyViolation):
            op()
    # The sandbox listed by the server was not created here, so it is foreign too.
    with pytest.raises(SafetyViolation):
        next(s for s in sessions if s.id == "sbx1").set(mag=500)
    assert [m for m, *_ in wire.sent] == ["GET"]


def test_owned_sandbox_allowlist_and_quota():
    wire = Wire()
    client, guard = _client(wire)
    session = client.session(specimen="mems", seed=7)
    assert guard.registry.is_live("sbx1")
    session.set(mag=2000, focus=0.01)
    session.wait(1.3)
    session.image()
    for bad in (lambda: session.set(specimen=3), lambda: session.set(hv=30000),
                lambda: session.act("autoFocus"), lambda: session.act("vent"),
                lambda: session.wait(61), lambda: session.submit(value=1.0),
                lambda: session.give_up()):
        with pytest.raises(SafetyViolation):
            bad()
    with pytest.raises(SafetyViolation, match="finite"):
        SandboxPolicy().check("POST", "/v1/sessions/sbx1/controls",
                              {"values": {"mag": float("inf")}}, guard.registry)
    with pytest.raises(SafetyViolation, match="quota"):
        client.session()
    session.close()
    with pytest.raises(SafetyViolation):
        session.image()
    sent = [(m, p.rsplit("/", 1)[-1]) for m, p, _ in wire.sent]
    assert sent == [("POST", "sessions"), ("POST", "controls"), ("POST", "wait"),
                    ("GET", "image"), ("DELETE", "sbx1")]


def test_refused_creation_does_not_consume_quota_and_prefix_paths_work():
    wire = Wire(refuse_first_create=True)
    client, guard = _client(wire, base="https://host.invalid/twin")
    with pytest.raises(semtwin.TwinError):
        client.session()
    client.session()
    assert guard.registry.owned == {"sbx1"}
    assert all(p.startswith("/twin/v1/") for _, p, _ in wire.sent)


def test_custom_policy_cannot_allow_auto_procedures():
    policy = SandboxPolicy(actions=frozenset({"autoFocus", "photo"}))
    wire = Wire()
    client, _ = _client(wire, policy=policy, registry=SessionRegistry())
    session = client.session()
    session.act("photo")
    with pytest.raises(SafetyViolation):
        session.act("autoFocus")


def test_budget_guard_reserve_and_conservative_accounting():
    budget = BudgetGuard(BudgetLimits(actions=20, wall_s=None, reserve_fraction=0.25))
    budget.charge_write(3)
    budget.charge_wait(1.0)
    assert budget.actions == 4
    assert budget.can_afford(actions=11) and not budget.can_afford(actions=12)
    with pytest.raises(BudgetExceeded):
        budget.charge_write(12)
    budget.note_server({"actions_used": 9})
    assert budget.effective_actions() == 9
    per_call = BudgetGuard(BudgetLimits(accounting="per_call"))
    per_call.charge_write(5)
    per_call.charge_wait(2.0)
    assert per_call.actions == 1


class _FlakyRaw:
    clock = {"mode": "simulated"}

    def __init__(self, applied: bool) -> None:
        self.applied, self.calls = applied, 0

    def schema(self):
        return {"controls": [{"key": "mag", "min": 100, "max": 1e5}]}

    def set(self, **values):
        self.calls += 1
        raise httpx.ReadTimeout("lost")

    def get(self):
        return {"mag": 500.0 if self.applied else 300.0}


@pytest.mark.parametrize("applied", [True, False])
def test_ambiguous_write_is_reconciled_never_resent(applied):
    raw = _FlakyRaw(applied)
    session = ManagedSession(raw, BudgetGuard())
    if applied:
        assert session.set(mag=500)["reconciled"]
    else:
        with pytest.raises(AmbiguousWrite):
            session.set(mag=500)
    assert raw.calls == 1


def test_session_clamps_to_schema_and_rejects_unknown_controls():
    class Raw(_FlakyRaw):
        def set(self, **values):
            self.values = values
            return {"ok": True, "applied": values, "errors": {}}

    raw = Raw(True)
    session = ManagedSession(raw, BudgetGuard())
    session.set(mag=1e9)
    assert raw.values == {"mag": 1e5}
    with pytest.raises(Exception, match="not offered"):
        session.set(focus=0.01)
    assert np.isfinite(session.budget.actions)


def test_production_client_factory_is_always_guarded():
    from src.microscope.guard import GuardedTransport
    from src.microscope.sem_client import _connect

    client = _connect("https://twin.invalid", "k" * 24)
    try:
        assert isinstance(client.http._transport, GuardedTransport)
        for call in (lambda: client.start("c1"), lambda: client.request("POST", "/v1/register"),
                     lambda: client.request("POST", "/v1/sessions/other/submit",
                                            json={"answer": {"value": 1}})):
            with pytest.raises(SafetyViolation):
                call()
    finally:
        client.close()
