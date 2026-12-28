"""Where data files live, and how tables are written. Shared by every stage."""

from dataclasses import dataclass
from datetime import date
from pathlib import Path

import polars as pl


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
    def metadata(self) -> Path:
        """Raw metadata responses, one folder per snapshot day."""
        return self.root / "raw" / "metadata"

    @property
    def products(self) -> Path:
        return self.root / "parquet" / "products.parquet"

    @property
    def sets(self) -> Path:
        return self.root / "parquet" / "sets.parquet"

    @property
    def examples(self) -> Path:
        return self.root / "parquet" / "examples"

    @property
    def predictions(self) -> Path:
        return self.root / "parquet" / "predictions.parquet"

    @property
    def mlflow(self) -> Path:
        return self.root / "mlflow"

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


def write_parquet(frame: pl.DataFrame, target: Path) -> None:
    """Write through a temporary file so an interrupted run never leaves half a file."""
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(target.name + ".tmp")
    frame.write_parquet(tmp)
    tmp.replace(target)
