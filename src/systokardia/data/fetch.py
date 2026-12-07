"""Polite HTTP downloads (ADR 0004 decision 3). The only module that imports a network client.

Requests run one after another, never in parallel, with a minimum interval between them and a
descriptive User-Agent. Server errors, rate limits and dropped connections are retried with
exponential backoff that honours ``Retry-After``; a missing file is not retried, and HTTP 418
(the status Binance uses for an IP ban) stops at once. Downloads are written to a temporary
file, checked against the provider's SHA-256 and only then placed, read-only, so a file in the
cache is always verified and is fetched once.

Tests replace the transport with a fake, so they never touch the network.
"""

from __future__ import annotations

import contextlib
import hashlib
import http.client
import os
import re
import stat
import tempfile
import threading
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Iterable, Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from systokardia import __version__
from systokardia.core.errors import DataError
from systokardia.core.files import place_new_file

#: Sent with every request, so the provider can see who is downloading and why.
USER_AGENT = (
    f"systokardia/{__version__} (+https://github.com/Fashich/Systokardia; "
    "non-commercial research; sequential downloads)"
)
_SHA256 = re.compile(r"^[0-9a-fA-F]{64}$")
_CHUNK = 1 << 20
_NOT_FOUND = (404, 410)
_BANNED = 418
_RETRY = (429, 500, 502, 503, 504)


@dataclass(frozen=True)
class Response:
    """An HTTP response: status, headers and the body as an iterable of byte chunks."""

    status: int
    headers: Mapping[str, str]
    body: Iterable[bytes]


#: Sends one GET request: ``(url, headers, timeout) -> Response``.
Transport = Callable[[str, Mapping[str, str], float], Response]


def _check_https(url: str) -> None:
    if not url.startswith("https://"):
        raise DataError(f"only https URLs are fetched, not {url!r}")


class _HttpsOnlyRedirects(urllib.request.HTTPRedirectHandler):
    """Follow redirects only to https URLs, so a download never falls back to plain http."""

    def redirect_request(
        self,
        req: urllib.request.Request,
        fp: Any,
        code: int,
        msg: str,
        headers: Any,
        newurl: str,
    ) -> urllib.request.Request | None:
        _check_https(newurl)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


_OPENER = urllib.request.build_opener(_HttpsOnlyRedirects())


def urllib_transport(url: str, headers: Mapping[str, str], timeout: float) -> Response:
    """The default transport, built on :mod:`urllib.request`. HTTP errors become responses.

    Redirects are followed only to https URLs.
    """
    _check_https(url)
    request = urllib.request.Request(url, headers=dict(headers), method="GET")  # noqa: S310
    try:
        handle = _OPENER.open(request, timeout=timeout)
    except urllib.error.HTTPError as exc:
        exc.close()
        return Response(exc.code, dict(exc.headers.items()), ())

    def body() -> Iterator[bytes]:
        try:
            while chunk := handle.read(_CHUNK):
                yield chunk
        finally:
            handle.close()

    return Response(handle.status, dict(handle.headers.items()), body())


@dataclass(frozen=True)
class FetchPolicy:
    """How politely to fetch. The defaults keep to one request per second at most."""

    min_interval: float = 1.0
    max_attempts: int = 5
    backoff_base: float = 2.0
    backoff_max: float = 300.0
    timeout: float = 60.0

    def __post_init__(self) -> None:
        if self.max_attempts < 1:
            raise ValueError("max_attempts must be at least 1")
        for name in ("min_interval", "backoff_base", "backoff_max", "timeout"):
            if getattr(self, name) < 0:
                raise ValueError(f"{name} must not be negative")


class _RetryableError(Exception):
    def __init__(self, reason: str, wait: float | None = None) -> None:
        super().__init__(reason)
        self.wait = wait


def _retry_after(headers: Mapping[str, str]) -> float | None:
    for key, value in headers.items():
        if key.lower() == "retry-after":
            try:
                return max(0.0, float(value))
            except ValueError:
                return None
    return None


class PoliteFetcher:
    """Sequential, rate-limited, retrying HTTP GET with verified downloads."""

    def __init__(
        self,
        transport: Transport | None = None,
        policy: FetchPolicy | None = None,
        *,
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.monotonic,
        user_agent: str = USER_AGENT,
    ) -> None:
        self._transport = transport or urllib_transport
        self._policy = policy or FetchPolicy()
        self._sleep = sleep
        self._clock = clock
        self._headers = {"User-Agent": user_agent}
        self._lock = threading.Lock()
        self._last: float | None = None

    def get_bytes(self, url: str, *, max_bytes: int = 1 << 20) -> bytes:
        """Return a small file, such as a checksum file.

        Raises:
            DataError: if the file is missing, larger than ``max_bytes``, or cannot be fetched.
        """

        def collect(chunks: Iterable[bytes]) -> bytes:
            data = bytearray()
            for chunk in chunks:
                data.extend(chunk)
                if len(data) > max_bytes:
                    raise DataError(f"{url} is larger than {max_bytes} bytes")
            return bytes(data)

        return self._request(url, collect)

    def download(self, url: str, target: Path, sha256: str) -> Path:
        """Download ``url`` to ``target`` and place it only if it matches ``sha256``.

        Raises:
            DataError: if ``sha256`` is not a digest, ``target`` exists, the download fails,
                or the file does not match its checksum. Nothing is left behind on failure.
        """
        if not _SHA256.fullmatch(sha256):
            raise DataError(f"expected checksum {sha256!r} is not a SHA-256 digest")
        expected = sha256.lower()
        if target.exists():
            raise DataError(f"{target} already exists; downloaded files are never replaced")
        target.parent.mkdir(parents=True, exist_ok=True)
        handle, name = tempfile.mkstemp(
            dir=target.parent, prefix=f".{target.name}.", suffix=".part"
        )
        os.close(handle)
        temp = Path(name)

        def write(chunks: Iterable[bytes]) -> str:
            digest = hashlib.sha256()
            with temp.open("wb") as stream:
                for chunk in chunks:
                    stream.write(chunk)
                    digest.update(chunk)
                stream.flush()
                os.fsync(stream.fileno())
            return digest.hexdigest()

        try:
            actual = self._request(url, write)
            if actual != expected:
                raise DataError(
                    f"{target.name} does not match its checksum: got {actual}, expected {expected}"
                )
            try:
                place_new_file(temp, target)
            except FileExistsError as exc:
                raise DataError(
                    f"{target} already exists; downloaded files are never replaced"
                ) from exc
        finally:
            with contextlib.suppress(FileNotFoundError):
                temp.unlink()
        target.chmod(stat.S_IREAD | stat.S_IRGRP | stat.S_IROTH)
        return target

    def _request[T](self, url: str, consume: Callable[[Iterable[bytes]], T]) -> T:
        _check_https(url)
        policy = self._policy
        with self._lock:
            reason = ""
            for attempt in range(1, policy.max_attempts + 1):
                self._space()
                try:
                    return self._attempt(url, consume)
                except _RetryableError as retry:
                    reason = str(retry)
                    if attempt == policy.max_attempts:
                        break
                    backoff = policy.backoff_base * 2 ** (attempt - 1)
                    wait = retry.wait if retry.wait is not None else backoff
                    # The backoff counts toward the minimum interval before the next attempt.
                    self._sleep(min(wait, policy.backoff_max))
            raise DataError(f"giving up on {url} after {policy.max_attempts} attempts: {reason}")

    def _space(self) -> None:
        if self._last is not None:
            wait = self._policy.min_interval - (self._clock() - self._last)
            if wait > 0:
                self._sleep(wait)
        self._last = self._clock()

    def _attempt[T](self, url: str, consume: Callable[[Iterable[bytes]], T]) -> T:
        try:
            response = self._transport(url, self._headers, self._policy.timeout)
        except (OSError, http.client.HTTPException) as exc:
            raise _RetryableError(f"network error: {exc!r}") from exc
        status = response.status
        if status == 200:
            try:
                return consume(response.body)
            except (OSError, http.client.HTTPException) as exc:
                # IncompleteRead, for a body cut short, is an HTTPException, not an OSError.
                raise _RetryableError(f"download interrupted: {exc!r}") from exc
        if status in _NOT_FOUND:
            raise DataError(f"{url} not found (HTTP {status})")
        if status == _BANNED:
            raise DataError(
                f"{url}: the server has blocked this address (HTTP 418); stop and wait before "
                "trying again"
            )
        if status in _RETRY:
            raise _RetryableError(f"HTTP {status}", _retry_after(response.headers))
        raise DataError(f"{url} failed with HTTP {status}")
