"""Polite fetching (ADR 0004 decision 3). Every test is offline: the HTTP layer is a fake."""

from __future__ import annotations

import hashlib
import http.client
import stat
import urllib.error
import urllib.request
from collections.abc import Iterator
from email.message import Message
from pathlib import Path
from typing import Any

import pytest

from provider_fixtures import FakeClock, FakeTransport, ok
from systokardia import __version__
from systokardia.core.errors import DataError
from systokardia.data import fetch
from systokardia.data.fetch import USER_AGENT, FetchPolicy, PoliteFetcher, Response

URL = "https://data.binance.vision/data/test/file.zip"
PAYLOAD = b"test payload, not market data"
DIGEST = hashlib.sha256(PAYLOAD).hexdigest()


def make(transport: FakeTransport, clock: FakeClock, **policy: Any) -> PoliteFetcher:
    return PoliteFetcher(transport, FetchPolicy(**policy), sleep=clock.sleep, clock=clock.time)


def test_user_agent_names_the_project_and_version() -> None:
    assert USER_AGENT.startswith(f"systokardia/{__version__} ")
    assert "github.com/Fashich/Systokardia" in USER_AGENT


def test_get_bytes_sends_the_user_agent_and_timeout() -> None:
    transport, clock = FakeTransport(), FakeClock()
    transport.add(URL, ok(PAYLOAD))
    fetcher = make(transport, clock, timeout=12.0)
    assert fetcher.get_bytes(URL) == PAYLOAD
    url, headers, timeout = transport.calls[0]
    assert (url, headers["User-Agent"], timeout) == (URL, USER_AGENT, 12.0)


def test_only_https_urls_are_fetched() -> None:
    transport = FakeTransport()
    fetcher = make(transport, FakeClock())
    for url in ("http://data.binance.vision/x", "file:///etc/passwd", "ftp://host/x"):
        with pytest.raises(DataError, match="https"):
            fetcher.get_bytes(url)
    assert transport.calls == []


def test_requests_are_spaced_by_the_minimum_interval() -> None:
    transport, clock = FakeTransport(), FakeClock()
    transport.add(URL, ok(PAYLOAD))
    fetcher = make(transport, clock, min_interval=2.0)
    fetcher.get_bytes(URL)
    fetcher.get_bytes(URL)
    clock.now += 0.5
    fetcher.get_bytes(URL)
    assert clock.sleeps == [2.0, 1.5]


def test_server_errors_are_retried_with_exponential_backoff() -> None:
    transport, clock = FakeTransport(), FakeClock()
    transport.add(URL, Response(503, {}, ()), Response(500, {}, ()), ok(PAYLOAD))
    fetcher = make(transport, clock, min_interval=0.0, backoff_base=2.0)
    assert fetcher.get_bytes(URL) == PAYLOAD
    assert clock.sleeps == [2.0, 4.0]
    assert len(transport.calls) == 3


def test_rate_limit_honours_retry_after() -> None:
    transport, clock = FakeTransport(), FakeClock()
    transport.add(URL, Response(429, {"Retry-After": "30"}, ()), ok(PAYLOAD))
    fetcher = make(transport, clock, min_interval=0.0, backoff_base=1.0)
    assert fetcher.get_bytes(URL) == PAYLOAD
    assert clock.sleeps == [30.0]


def test_backoff_is_capped() -> None:
    transport, clock = FakeTransport(), FakeClock()
    transport.add(URL, Response(429, {"Retry-After": "9999"}, ()), ok(PAYLOAD))
    fetcher = make(transport, clock, min_interval=0.0, backoff_max=60.0)
    fetcher.get_bytes(URL)
    assert clock.sleeps == [60.0]


def test_unreadable_retry_after_falls_back_to_backoff() -> None:
    transport, clock = FakeTransport(), FakeClock()
    transport.add(URL, Response(429, {"retry-after": "soon"}, ()), ok(PAYLOAD))
    fetcher = make(transport, clock, min_interval=0.0, backoff_base=3.0)
    fetcher.get_bytes(URL)
    assert clock.sleeps == [3.0]


def test_gives_up_after_the_last_attempt() -> None:
    transport, clock = FakeTransport(), FakeClock()
    transport.add(URL, Response(503, {}, ()))
    fetcher = make(transport, clock, min_interval=0.0, max_attempts=3)
    with pytest.raises(DataError, match="3 attempts"):
        fetcher.get_bytes(URL)
    assert len(transport.calls) == 3


def test_network_errors_are_retried() -> None:
    clock = FakeClock()
    attempts: list[str] = []

    def flaky(url: str, headers: Any, timeout: float) -> Response:
        attempts.append(url)
        if len(attempts) == 1:
            raise OSError("connection reset")
        return ok(PAYLOAD)

    fetcher = PoliteFetcher(
        flaky, FetchPolicy(min_interval=0.0), sleep=clock.sleep, clock=clock.time
    )
    assert fetcher.get_bytes(URL) == PAYLOAD
    assert len(attempts) == 2


def test_a_broken_body_stream_is_retried() -> None:
    clock = FakeClock()
    calls: list[int] = []

    def body() -> Iterator[bytes]:
        yield b"partial"
        raise OSError("stream cut")

    def transport(url: str, headers: Any, timeout: float) -> Response:
        calls.append(1)
        return Response(200, {}, body()) if len(calls) == 1 else ok(PAYLOAD)

    fetcher = PoliteFetcher(
        transport, FetchPolicy(min_interval=0.0), sleep=clock.sleep, clock=clock.time
    )
    assert fetcher.get_bytes(URL) == PAYLOAD


@pytest.mark.parametrize("status", [404, 410])
def test_missing_files_are_not_retried(status: int) -> None:
    transport, clock = FakeTransport(), FakeClock()
    transport.add(URL, Response(status, {}, ()))
    with pytest.raises(DataError, match="not found"):
        make(transport, clock).get_bytes(URL)
    assert len(transport.calls) == 1


def test_a_ban_stops_at_once() -> None:
    transport, clock = FakeTransport(), FakeClock()
    transport.add(URL, Response(418, {"Retry-After": "120"}, ()))
    with pytest.raises(DataError, match="blocked"):
        make(transport, clock).get_bytes(URL)
    assert len(transport.calls) == 1


def test_other_client_errors_are_not_retried() -> None:
    transport, clock = FakeTransport(), FakeClock()
    transport.add(URL, Response(403, {}, ()))
    with pytest.raises(DataError, match="HTTP 403"):
        make(transport, clock).get_bytes(URL)
    assert len(transport.calls) == 1


def test_get_bytes_refuses_oversized_bodies() -> None:
    transport, clock = FakeTransport(), FakeClock()
    transport.add(URL, ok(PAYLOAD))
    with pytest.raises(DataError, match="larger than"):
        make(transport, clock).get_bytes(URL, max_bytes=4)


def test_download_verifies_and_places_a_read_only_file(tmp_path: Path) -> None:
    transport, clock = FakeTransport(), FakeClock()
    transport.add(URL, ok(PAYLOAD))
    target = tmp_path / "raw" / "file.zip"
    assert make(transport, clock).download(URL, target, DIGEST.upper()) == target
    assert target.read_bytes() == PAYLOAD
    assert not target.stat().st_mode & stat.S_IWRITE
    assert list(target.parent.iterdir()) == [target]


def test_download_with_a_wrong_checksum_leaves_nothing(tmp_path: Path) -> None:
    transport, clock = FakeTransport(), FakeClock()
    transport.add(URL, ok(PAYLOAD))
    target = tmp_path / "file.zip"
    with pytest.raises(DataError, match="does not match its checksum"):
        make(transport, clock).download(URL, target, "0" * 64)
    assert list(tmp_path.iterdir()) == []
    assert len(transport.calls) == 1


def test_download_refuses_a_bad_digest_before_any_request(tmp_path: Path) -> None:
    transport = FakeTransport()
    with pytest.raises(DataError, match="SHA-256"):
        make(transport, FakeClock()).download(URL, tmp_path / "f.zip", "abc")
    assert transport.calls == []


def test_download_never_replaces_a_file(tmp_path: Path) -> None:
    transport = FakeTransport()
    target = tmp_path / "file.zip"
    target.write_bytes(b"already here")
    with pytest.raises(DataError, match="already exists"):
        make(transport, FakeClock()).download(URL, target, DIGEST)
    assert transport.calls == []
    assert target.read_bytes() == b"already here"


def test_download_failure_cleans_up_the_temporary_file(tmp_path: Path) -> None:
    transport, clock = FakeTransport(), FakeClock()
    transport.add(URL, Response(404, {}, ()))
    with pytest.raises(DataError):
        make(transport, clock).download(URL, tmp_path / "file.zip", DIGEST)
    assert list(tmp_path.iterdir()) == []


def test_policy_values_are_checked() -> None:
    with pytest.raises(ValueError, match="max_attempts"):
        FetchPolicy(max_attempts=0)
    with pytest.raises(ValueError, match="min_interval"):
        FetchPolicy(min_interval=-1.0)


class _FakeHttp:
    def __init__(self, data: bytes) -> None:
        self.status = 200
        self.headers = Message()
        self._data = [data, b""]
        self.closed = False

    def read(self, size: int) -> bytes:
        return self._data.pop(0)

    def close(self) -> None:
        self.closed = True


def test_urllib_transport_streams_the_body(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: dict[str, Any] = {}
    handle = _FakeHttp(PAYLOAD)

    def fake_urlopen(request: Any, timeout: float) -> _FakeHttp:
        seen["url"], seen["ua"], seen["timeout"] = (
            request.full_url,
            request.get_header("User-agent"),
            timeout,
        )
        return handle

    monkeypatch.setattr(fetch._OPENER, "open", fake_urlopen)
    response = fetch.urllib_transport(URL, {"User-Agent": USER_AGENT}, 5.0)
    assert response.status == 200
    assert b"".join(response.body) == PAYLOAD
    assert handle.closed
    assert seen == {"url": URL, "ua": USER_AGENT, "timeout": 5.0}


def test_urllib_transport_turns_http_errors_into_responses(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    headers = Message()
    headers["Retry-After"] = "7"

    def fake_urlopen(request: Any, timeout: float) -> Any:
        raise urllib.error.HTTPError(request.full_url, 429, "Too Many", headers, None)

    monkeypatch.setattr(fetch._OPENER, "open", fake_urlopen)
    response = fetch.urllib_transport(URL, {}, 5.0)
    assert (response.status, response.headers["Retry-After"]) == (429, "7")
    assert list(response.body) == []


def test_urllib_transport_refuses_other_schemes() -> None:
    with pytest.raises(DataError, match="https"):
        fetch.urllib_transport("file:///etc/hosts", {}, 1.0)


def test_a_cut_short_body_is_retried() -> None:
    clock = FakeClock()
    calls: list[int] = []

    def body() -> Iterator[bytes]:
        yield b"partial"
        raise http.client.IncompleteRead(b"partial", 100)

    def transport(url: str, headers: Any, timeout: float) -> Response:
        calls.append(1)
        return Response(200, {}, body()) if len(calls) == 1 else ok(PAYLOAD)

    fetcher = PoliteFetcher(
        transport, FetchPolicy(min_interval=0.0), sleep=clock.sleep, clock=clock.time
    )
    assert fetcher.get_bytes(URL) == PAYLOAD
    assert len(calls) == 2


def test_backoff_counts_toward_the_minimum_interval() -> None:
    transport, clock = FakeTransport(), FakeClock()
    transport.add(URL, Response(503, {}, ()), ok(PAYLOAD))
    fetcher = make(transport, clock, min_interval=1.0, backoff_base=2.0)
    fetcher.get_bytes(URL)
    assert clock.sleeps == [2.0]


def test_redirects_to_plain_http_are_refused() -> None:
    handler = fetch._HttpsOnlyRedirects()
    request = urllib.request.Request(URL)
    with pytest.raises(DataError, match="https"):
        handler.redirect_request(request, None, 302, "Found", Message(), "http://x/y.zip")
    followed = handler.redirect_request(request, None, 302, "Found", Message(), URL + "?v=2")
    assert followed is not None
    assert followed.full_url == URL + "?v=2"
