"""Optional, sandbox-only access to the official semtwin Python client."""

from __future__ import annotations

import os
import re
import time
from collections.abc import Iterator
from contextlib import AbstractContextManager, contextmanager
from math import isfinite
from typing import TYPE_CHECKING, Any
from urllib.parse import urlsplit

from src.microscope.guard import SafetyViolation, install_guard
from src.microscope.image_acquisition import Frame

if TYPE_CHECKING:
    from semtwin import Client


class SEMClientError(RuntimeError):
    """A safe, user-facing configuration, network or instrument error."""


@contextmanager
def _protect(operation: str) -> Iterator[None]:
    """Avoid logging raw exceptions, which can include headers or server text."""
    try:
        yield
    except (SEMClientError, SafetyViolation):
        raise
    except Exception as exc:  # noqa: BLE001 - shield all third-party exception payloads
        status = getattr(exc, "status", None)
        if getattr(exc, "code", None) == "session_limit":
            reason = "Session limit reached. Existing sessions were left open."
        elif status == 401:
            reason = "Authentication failed. Check SEMTWIN_KEY."
        elif status in (429, 503):
            reason = "The server is busy or rate-limited. Try again later."
        elif isinstance(status, int):
            reason = f"The server returned HTTP {status}."
        else:
            reason = "Check SEMTWIN_URL, connectivity and the server response."
        raise SEMClientError(f"Could not {operation}. {reason}") from None


def _connect(url: str, key: str) -> Client:
    """Load the optional dependency only when the user requests live access."""
    try:
        from semtwin import Client, TwinError
    except ImportError:
        raise SEMClientError(
            "Install the live client with python -m pip install -r requirements-live.txt."
        ) from None

    class PatientClient(Client):
        _next_request_at = 0.0

        def request(self, method: str, path: str, **kwargs: Any) -> Any:
            """Retry only an explicitly refused request, never a whole acquisition."""
            # A failed acquisition can be followed by a sandbox close in finally.
            remaining = self._next_request_at - time.monotonic()
            if remaining > 0:
                time.sleep(remaining)
                self._next_request_at = 0.0
            for attempt in range(3):
                try:
                    return super().request(method, path, **kwargs)
                except TwinError as exc:
                    limited = exc.status == 429 and exc.code == "rate_limited"
                    if not (limited or exc.status == 503):
                        raise
                    delay = exc.retry_after or 2.0
                    if not isfinite(delay) or delay <= 0:
                        raise
                    if attempt == 2 or delay > 60:
                        self._next_request_at = time.monotonic() + delay
                        raise
                    time.sleep(delay)

    with _protect("initialize the SEM client"):
        address = urlsplit(url)
        local = address.hostname in {"localhost", "127.0.0.1", "::1"}
        secure = address.scheme == "https" or (address.scheme == "http" and local)
        if (
            not secure
            or not address.hostname
            or address.username is not None
            or address.query
            or address.fragment
        ):
            raise SEMClientError("Set SEMTWIN_URL to the HTTPS server base URL.")
        client = PatientClient(url, key, timeout=600.0)
    # Every real client sends HTTP through the sandbox allowlist transport.
    # (Test doubles without an httpx client make no network requests.)
    if hasattr(client, "http"):
        client._guard = install_guard(client)
    return client


def _redact(value: Any, secret: str) -> Any:
    """Keep echoed credentials out of printed descriptions and saved readouts."""
    if isinstance(value, str):
        return value.replace(secret, "[redacted]")
    if isinstance(value, list):
        return [_redact(item, secret) for item in value]
    if isinstance(value, dict):
        return {_redact(k, secret): _redact(v, secret) for k, v in value.items()}
    return value


class SEMClient(AbstractContextManager["SEMClient"]):
    """Read the operator's challenge track or take one unscored sandbox frame."""

    def __init__(self) -> None:
        url = os.getenv("SEMTWIN_URL", "").strip()
        key = os.getenv("SEMTWIN_KEY", "").strip()
        if not url or not key:
            raise SEMClientError("Set SEMTWIN_URL and SEMTWIN_KEY for live access.")
        self._client = _connect(url, key)

    def __exit__(self, *exc_info: object) -> None:
        """Release the HTTP connection even if the operation failed."""
        with _protect("close the SEM client"):
            self._client.close()

    def list_challenges(self) -> list[dict[str, Any]]:
        """Read the track associated with this operator's key."""
        with _protect("list challenges"):
            return _redact(self._client.challenges(), self._client.key)

    def describe_challenge(self, challenge_id: str) -> dict[str, Any]:
        """Read a challenge's public description without starting a run."""
        if not re.fullmatch(r"[A-Za-z0-9_-][A-Za-z0-9._-]*", challenge_id):
            raise SEMClientError("Use a single challenge ID from the challenge list.")
        with _protect("read the challenge description"):
            return _redact(self._client.challenge(challenge_id), self._client.key)

    def acquire_sandbox(self) -> Frame:
        """Acquire at original bit depth and close only the sandbox we opened."""
        with _protect("open an unscored sandbox"):
            sandbox = self._client.session()
        try:
            with _protect("acquire a sandbox image"):
                image, readouts = sandbox.acquire()
                try:
                    return Frame(
                        image=image, readouts=_redact(readouts, self._client.key)
                    )
                except ValueError:
                    raise SEMClientError(
                        "Invalid sandbox image or missing/invalid pixel calibration."
                    ) from None
        finally:
            with _protect("close the newly created sandbox"):
                sandbox.close()
