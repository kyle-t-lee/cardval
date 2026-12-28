import json
from collections.abc import Callable
from datetime import date
from pathlib import Path

import py7zr
import pytest

from cardval.ingest.paths import DataPaths

PPMD = [{"id": py7zr.FILTER_PPMD, "order": 6, "mem": 24}]


def price(product_id: int = 1, printing: str = "Normal", market: float | None = 2.0) -> dict:
    """One upstream price record, with the field names TCGCSV uses."""
    return {
        "productId": product_id,
        "lowPrice": 1,
        "midPrice": 2.5,
        "highPrice": 99.0,
        "marketPrice": market,
        "directLowPrice": None,
        "subTypeName": printing,
    }


def envelope(rows: list[dict]) -> dict:
    return {"success": True, "errors": [], "results": rows}


@pytest.fixture
def paths(tmp_path: Path) -> DataPaths:
    return DataPaths(tmp_path / "data")


@pytest.fixture
def make_archive(paths: DataPaths) -> Callable[..., Path]:
    """Write a small PPMd archive in the real layout: {date}/{category}/{group}/prices."""

    def make(day: str, files: dict[str, dict], folder: str | None = None) -> Path:
        target = paths.archive(date.fromisoformat(day))
        target.parent.mkdir(parents=True, exist_ok=True)
        with py7zr.SevenZipFile(target, "w", filters=PPMD) as archive:
            for group, payload in files.items():
                archive.writestr(json.dumps(payload), f"{folder or day}/{group}/prices")
        return target

    return make
