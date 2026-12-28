"""Where ingestion keeps its files, all under one data directory."""

from dataclasses import dataclass
from datetime import date
from pathlib import Path


@dataclass(frozen=True)
class DataPaths:
    root: Path

    @property
    def archives(self) -> Path:
        return self.root / "raw" / "archives"

    @property
    def request_ledger(self) -> Path:
        return self.root / "raw" / "request_ledger.json"

    @property
    def prices(self) -> Path:
        return self.root / "parquet" / "prices"

    @property
    def ingest_log(self) -> Path:
        return self.root / "parquet" / "ingest_log.parquet"

    @property
    def quality_issues(self) -> Path:
        return self.root / "parquet" / "quality_issues.parquet"

    def archive(self, day: date) -> Path:
        return self.archives / f"prices-{day.isoformat()}.ppmd.7z"

    def price_file(self, day: date) -> Path:
        return self.prices / f"month={day:%Y-%m}" / f"{day.isoformat()}.parquet"


def archive_date(path: Path) -> date:
    """Parse the day out of an archive name such as prices-2024-02-08.ppmd.7z."""
    return date.fromisoformat(path.name.removeprefix("prices-").removesuffix(".ppmd.7z"))
