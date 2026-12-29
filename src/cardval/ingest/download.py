"""Download daily archives from TCGCSV at most once each, within its usage limits.

https://tcgcsv.com/docs asks clients to name themselves, pause between requests, stay
under 10,000 requests a day, and never fetch an archive twice.
"""

import json
import time
from collections.abc import Callable
from datetime import UTC, date, datetime
from pathlib import Path

import httpx

from cardval.storage import DataPaths

BASE_URL = "https://tcgcsv.com"
USER_AGENT = "cardval/0.1.0"
FIRST_ARCHIVE = date(2024, 2, 8)
MIN_INTERVAL_SECONDS = 1.0
# Archives have a stricter, undocumented limit: at one a second, the site answered HTTP 429
# after 24 of them. This spacing is a cautious guess, not a published number.
ARCHIVE_INTERVAL_SECONDS = 30.0
MAX_REQUESTS_PER_DAY = 2_000
MAX_ATTEMPTS = 3
SMALL_BATCH = 7
PROGRESS_EVERY = 20
SEVEN_ZIP_MAGIC = b"7z\xbc\xaf\x27\x1c"


class DownloadError(RuntimeError):
    pass


class TcgcsvClient:
    """Throttled HTTP client whose daily request count survives restarts."""

    def __init__(
        self,
        ledger: Path,
        transport: httpx.BaseTransport | None = None,
        sleep: Callable[[float], None] = time.sleep,
        max_requests_per_day: int = MAX_REQUESTS_PER_DAY,
    ) -> None:
        self._http = httpx.Client(
            base_url=BASE_URL,
            headers={"User-Agent": USER_AGENT},
            timeout=60,
            transport=transport,
        )
        self._ledger = ledger
        self._sleep = sleep
        self._max_requests = max_requests_per_day

    def __enter__(self) -> "TcgcsvClient":
        return self

    def __exit__(self, *_: object) -> None:
        self._http.close()

    def _count_request(self) -> None:
        today = datetime.now(UTC).date().isoformat()
        counts = json.loads(self._ledger.read_text()) if self._ledger.exists() else {}
        if counts.get(today, 0) >= self._max_requests:
            raise DownloadError(f"daily limit of {self._max_requests} requests reached")
        counts[today] = counts.get(today, 0) + 1
        self._ledger.parent.mkdir(parents=True, exist_ok=True)
        tmp = self._ledger.with_suffix(".tmp")
        tmp.write_text(json.dumps(counts))
        tmp.replace(self._ledger)

    def get(self, path: str, interval: float = MIN_INTERVAL_SECONDS) -> bytes | None:
        """Return the body, or None on 404. Retries only network errors and 5xx."""
        problem = ""
        for attempt in range(1, MAX_ATTEMPTS + 1):
            self._count_request()
            # Waiting before every request also spaces out separate runs.
            self._sleep(interval * 2 ** (attempt - 1))
            try:
                response = self._http.get(path)
            except httpx.TransportError as exc:
                problem = repr(exc)
                continue
            if response.status_code == 200:
                return response.content
            if response.status_code == 404:
                return None
            problem = f"HTTP {response.status_code}"
            if wait := response.headers.get("retry-after"):
                problem += f", retry after {wait}"
            if response.status_code < 500:
                # 403 and 429 mean blocked or throttled: stop, don't push on.
                break
        raise DownloadError(f"{path}: {problem}")

    def latest_day(self) -> date:
        body = self.get("/last-updated.txt")
        if body is None:
            raise DownloadError("/last-updated.txt: HTTP 404")
        return datetime.fromisoformat(body.decode().strip()).date()


def download_archives(
    days: list[date], paths: DataPaths, client: TcgcsvClient, allow_backfill: bool = False
) -> dict[str, list[date]]:
    """Fetch archives that are not cached. Returns the days by outcome."""
    result: dict[str, list[date]] = {"cached": [], "downloaded": [], "not_found": []}
    wanted = []
    for day in sorted(set(days)):
        if day < FIRST_ARCHIVE:
            raise DownloadError(f"{day}: archives start {FIRST_ARCHIVE}")
        if paths.archive(day).exists():
            result["cached"].append(day)
        else:
            wanted.append(day)
    if not wanted:
        return result
    if len(wanted) > SMALL_BATCH and not allow_backfill:
        raise DownloadError(
            f"{len(wanted)} new archives requested; more than {SMALL_BATCH} needs --allow-backfill"
        )
    latest = client.latest_day()
    if wanted[-1] > latest:
        raise DownloadError(f"{wanted[-1]}: latest published day is {latest}")

    paths.archives.mkdir(parents=True, exist_ok=True)
    for day in wanted:
        target = paths.archive(day)
        body = client.get(f"/archive/tcgplayer/{target.name}", ARCHIVE_INTERVAL_SECONDS)
        if body is None:
            result["not_found"].append(day)
            continue
        if not body.startswith(SEVEN_ZIP_MAGIC):
            raise DownloadError(f"{day}: response is not a 7z archive")
        partial = target.with_name(target.name + ".part")
        partial.write_bytes(body)
        partial.replace(target)
        result["downloaded"].append(day)
        if len(result["downloaded"]) % PROGRESS_EVERY == 0:
            print(
                f"{len(result['downloaded'])} of {len(wanted)} downloaded, up to {day}", flush=True
            )
    return result
