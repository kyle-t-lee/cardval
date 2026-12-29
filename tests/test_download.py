import json
from datetime import date, timedelta

import httpx
import pytest

from cardval.ingest.download import (
    ARCHIVE_INTERVAL_SECONDS,
    COOLDOWN_SECONDS,
    MIN_INTERVAL_SECONDS,
    SEVEN_ZIP_MAGIC,
    USER_AGENT,
    DownloadError,
    TcgcsvClient,
    download_archives,
)

DAY = date(2024, 2, 8)
BODY = SEVEN_ZIP_MAGIC + b"rest"


class Server:
    """Stands in for tcgcsv.com. Archive replies are used in order, then BODY."""

    def __init__(self, *replies: httpx.Response | Exception) -> None:
        self.replies = list(replies)
        self.requests: list[httpx.Request] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        if request.url.path == "/last-updated.txt":
            return httpx.Response(200, text="2024-12-31T20:05:28+0000\n")
        reply = self.replies.pop(0) if self.replies else httpx.Response(200, content=BODY)
        if isinstance(reply, Exception):
            raise reply
        return reply


@pytest.fixture
def connect(paths):
    def make(server, sleeps=None, **kwargs):
        sleep = (sleeps if sleeps is not None else []).append
        transport = httpx.MockTransport(server)
        return TcgcsvClient(paths.request_ledger, transport=transport, sleep=sleep, **kwargs)

    return make


def test_never_downloads_an_archive_twice(paths, connect):
    server = Server()
    assert download_archives([DAY, DAY], paths, connect(server))["downloaded"] == [DAY]
    assert paths.archive(DAY).read_bytes() == BODY
    assert [r.url.path for r in server.requests] == [
        "/last-updated.txt",
        "/archive/tcgplayer/prices-2024-02-08.ppmd.7z",
    ]
    again = Server()
    assert download_archives([DAY], paths, connect(again))["cached"] == [DAY]
    assert again.requests == []


def test_throttles_names_itself_and_counts_requests(paths, connect):
    server, sleeps = Server(), []
    download_archives([DAY, DAY + timedelta(days=1)], paths, connect(server, sleeps))
    assert sleeps == [MIN_INTERVAL_SECONDS] + [ARCHIVE_INTERVAL_SECONDS] * 2
    assert {r.headers["user-agent"] for r in server.requests} == {USER_AGENT}
    assert list(json.loads(paths.request_ledger.read_text()).values()) == [3]


def test_daily_limit_survives_a_restart(paths, connect):
    download_archives([DAY], paths, connect(Server(), max_requests_per_day=3))
    server = Server()
    with pytest.raises(DownloadError, match="daily limit"):
        download_archives([DAY + timedelta(days=1)], paths, connect(server, max_requests_per_day=3))
    assert len(server.requests) == 1


def test_large_batch_needs_explicit_permission(paths, connect):
    days = [DAY + timedelta(days=n) for n in range(8)]
    server = Server()
    with pytest.raises(DownloadError, match="allow-backfill"):
        download_archives(days, paths, connect(server))
    assert server.requests == []
    result = download_archives(days, paths, connect(server), allow_backfill=True)
    assert result["downloaded"] == days


def test_stops_at_once_when_blocked(paths, connect):
    server = Server(httpx.Response(403))
    with pytest.raises(DownloadError, match="HTTP 403"):
        download_archives([DAY, DAY + timedelta(days=1)], paths, connect(server))
    assert len(server.requests) == 2


def limited():
    return httpx.Response(429, headers={"Retry-After": "600"})


def test_waits_once_when_rate_limited_then_continues(paths, connect):
    server, sleeps = Server(limited()), []
    assert download_archives([DAY], paths, connect(server, sleeps))["downloaded"] == [DAY]
    assert sleeps == [1, ARCHIVE_INTERVAL_SECONDS, COOLDOWN_SECONDS, ARCHIVE_INTERVAL_SECONDS]


def test_stops_when_still_limited_after_waiting(paths, connect):
    server = Server(limited(), limited())
    with pytest.raises(DownloadError, match="HTTP 429, retry after 600"):
        download_archives([DAY], paths, connect(server))
    assert len(server.requests) == 3


def test_waits_only_a_few_times_per_run(paths, connect):
    ok = [httpx.Response(200, content=BODY) for _ in range(2)]
    server = Server(limited(), ok[0], limited(), ok[1], limited())
    days = [DAY + timedelta(days=n) for n in range(4)]
    with pytest.raises(DownloadError, match="HTTP 429"):
        download_archives(days, paths, connect(server))
    assert [paths.archive(day).exists() for day in days] == [True, True, False, False]


def test_retries_temporary_failures_with_backoff(paths, connect):
    server, sleeps = Server(httpx.ConnectError("reset"), httpx.Response(503)), []
    assert download_archives([DAY], paths, connect(server, sleeps))["downloaded"] == [DAY]
    assert sleeps == [1, 90, 180, 360]


def test_missing_day_is_reported_and_the_rest_continue(paths, connect):
    next_day = DAY + timedelta(days=1)
    result = download_archives([DAY, next_day], paths, connect(Server(httpx.Response(404))))
    assert result == {"cached": [], "downloaded": [next_day], "not_found": [DAY]}


def test_does_not_cache_a_page_that_is_not_an_archive(paths, connect):
    with pytest.raises(DownloadError, match="not a 7z"):
        download_archives([DAY], paths, connect(Server(httpx.Response(200, text="<html>"))))
    assert list(paths.archives.iterdir()) == []


@pytest.mark.parametrize("day", [date(2024, 2, 7), date(2025, 1, 1)])
def test_rejects_days_outside_the_archive(paths, connect, day):
    server = Server()
    with pytest.raises(DownloadError):
        download_archives([day], paths, connect(server))
    assert not any("archive" in r.url.path for r in server.requests)
