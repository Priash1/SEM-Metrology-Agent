"""Exercise the live adapter without the optional package, a key or a server."""

import os
import secrets
import sys
from types import SimpleNamespace
from unittest.mock import Mock, call

import numpy as np
import pytest

from src.microscope.sem_client import SEMClient, SEMClientError


class Refusal(RuntimeError):
    """Test double for semtwin.TwinError."""

    def __init__(self, status: int, code: str, delay: float | None = None) -> None:
        super().__init__(os.environ["SEMTWIN_KEY"])  # Simulate a sensitive message.
        self.status = status
        self.code = code
        self.retry_after = delay


@pytest.fixture
def server(monkeypatch: pytest.MonkeyPatch) -> Mock:
    """Expose just the permitted client operations and record calls in order."""
    remote = Mock(spec=["request", "challenge", "session", "close", "sleep"])
    monkeypatch.setenv("SEMTWIN_URL", "https://example.invalid")
    monkeypatch.setenv("SEMTWIN_KEY", secrets.token_urlsafe(24))
    monkeypatch.setattr("src.microscope.sem_client.time.sleep", remote.sleep)

    class Client:
        def __init__(self, url: str, key: str, timeout: float) -> None:
            assert url == os.environ["SEMTWIN_URL"]
            assert key == os.environ["SEMTWIN_KEY"]
            self.key = key
            self.challenge = remote.challenge
            self.session = remote.session
            self.close = remote.close

        def request(self, method: str, path: str) -> list[dict]:
            return remote.request(method, path)

        def challenges(self) -> list[dict]:
            return self.request("GET", "track")

    module = SimpleNamespace(Client=Client, TwinError=Refusal)
    monkeypatch.setitem(sys.modules, "semtwin", module)
    return remote


def test_missing_configuration_and_optional_package(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(sys.modules, "semtwin", None)
    monkeypatch.delenv("SEMTWIN_KEY", raising=False)
    with pytest.raises(SEMClientError, match="SEMTWIN_KEY"):
        SEMClient()
    monkeypatch.setenv("SEMTWIN_KEY", secrets.token_urlsafe(24))
    monkeypatch.setenv("SEMTWIN_URL", "https://example.invalid")
    with pytest.raises(SEMClientError, match="requirements-live.txt"):
        SEMClient()


def test_read_only_discovery_and_redaction(server: Mock) -> None:
    server.request.return_value = [{"id": "test-item"}]
    server.challenge.return_value = {
        "brief": "Example",
        "nested": [os.environ["SEMTWIN_KEY"]],
    }
    with SEMClient() as client:
        assert client.list_challenges() == [{"id": "test-item"}]
        assert client.describe_challenge("test-item") == {
            "brief": "Example",
            "nested": ["[redacted]"],
        }
        for unsafe in ("", "..", "test/start", "x%2fy", "id?foo"):
            with pytest.raises(SEMClientError):
                client.describe_challenge(unsafe)
    server.challenge.assert_called_once_with("test-item")
    server.session.assert_not_called()
    server.close.assert_called_once_with()


def test_one_sandbox_preserves_bit_depth_and_frame_calibration(server: Mock) -> None:
    image = np.arange(400, dtype=np.uint16).reshape(20, 20)
    readouts = {"pixel": 8.3e-9, "stage": {"x": 1.2e-6}}
    server.session.return_value.acquire.return_value = image, readouts
    with SEMClient() as client:
        frame = client.acquire_sandbox()
    np.testing.assert_array_equal(frame.image, image)
    assert frame.image.dtype == np.uint16
    assert frame.pixel_size_m == readouts["pixel"]
    assert frame.readouts == readouts
    assert server.mock_calls == [
        call.session(),
        call.session().acquire(),
        call.session().close(),
        call.close(),
    ]


@pytest.mark.parametrize("failure", ["network", "missing_pixel", "close"])
def test_sandbox_cleanup_and_safe_errors(server: Mock, failure: str) -> None:
    session = server.session.return_value
    image = np.ones((30, 30), dtype=np.uint16)
    session.acquire.return_value = (
        image,
        {} if failure == "missing_pixel" else {"pixel": 1e-8},
    )
    if failure == "network":
        session.acquire.side_effect = OSError(os.environ["SEMTWIN_KEY"])
    elif failure == "close":
        session.close.side_effect = Refusal(503, "busy")
    with pytest.raises(SEMClientError) as error, SEMClient() as client:
        client.acquire_sandbox()
    assert os.environ["SEMTWIN_KEY"] not in str(error.value)
    session.close.assert_called_once_with()
    server.close.assert_called_once_with()


def test_session_limit_never_closes_a_preexisting_session(server: Mock) -> None:
    server.session.side_effect = Refusal(429, "session_limit")
    with pytest.raises(SEMClientError, match="Session limit"), SEMClient() as client:
        client.acquire_sandbox()
    assert server.mock_calls == [call.session(), call.close()]


def test_rate_limit_retry_is_bounded_and_respects_server_delay(server: Mock) -> None:
    server.request.side_effect = [
        Refusal(429, "rate_limited", 4),
        Refusal(503, "busy", 7),
        Refusal(503, "busy", 9),
    ]
    with pytest.raises(SEMClientError, match="rate-limited"), SEMClient() as client:
        client.list_challenges()
    assert server.request.call_count == 3
    assert server.sleep.call_args_list == [call(4), call(7)]


@pytest.mark.parametrize(
    "status, code, delay", [(401, "invalid", None), (429, "rate_limited", 90)]
)
def test_no_early_or_unsafe_retry(
    server: Mock, status: int, code: str, delay: float | None
) -> None:
    server.request.side_effect = Refusal(status, code, delay)
    with pytest.raises(SEMClientError) as error, SEMClient() as client:
        client.list_challenges()
    assert os.environ["SEMTWIN_KEY"] not in str(error.value)
    assert server.request.call_count == 1
    server.sleep.assert_not_called()


def test_next_operation_honors_remaining_cooldown(server: Mock) -> None:
    """A subsequent request, including a sandbox close, must respect Retry-After."""
    server.request.side_effect = [Refusal(429, "rate_limited", 75), []]
    with SEMClient() as client:
        with pytest.raises(SEMClientError):
            client.list_challenges()
        assert client.list_challenges() == []
    server.sleep.assert_called_once()
    assert 73 < server.sleep.call_args.args[0] <= 75
