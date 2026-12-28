"""Turn one daily archive into a typed table of Pokemon prices."""

import json
import tempfile
from dataclasses import dataclass
from pathlib import Path

import polars as pl
import py7zr

from cardval.ingest.paths import archive_date

POKEMON_CATEGORY = "3"

COLUMNS = {
    "productId": ("product_id", pl.Int64),
    "subTypeName": ("printing", pl.String),
    "lowPrice": ("low_price", pl.Float64),
    "midPrice": ("mid_price", pl.Float64),
    "highPrice": ("high_price", pl.Float64),
    "marketPrice": ("market_price", pl.Float64),
    "directLowPrice": ("direct_low_price", pl.Float64),
}
PRICE_SCHEMA = {"date": pl.Date, "group_id": pl.Int64} | dict(COLUMNS.values())


class SchemaError(ValueError):
    """The archive does not look the way the parser expects."""


@dataclass(frozen=True)
class DayPrices:
    prices: pl.DataFrame
    group_count: int
    empty_group_count: int


def read_archive(archive: Path) -> DayPrices:
    """Read category 3 from an archive laid out as {date}/{category}/{group}/prices."""
    day = archive_date(archive)
    rows: list[dict] = []
    group_count = empty_group_count = 0
    with py7zr.SevenZipFile(archive) as seven_zip, tempfile.TemporaryDirectory() as tmp:
        members = [
            f"{day}/{POKEMON_CATEGORY}/{parts[2]}/prices"
            for name in seven_zip.getnames()
            if len(parts := name.split("/")) == 4
            and parts[1] == POKEMON_CATEGORY
            and parts[3] == "prices"
            and _check_day(parts[0], day.isoformat(), name)
        ]
        if not members:
            raise SchemaError("no Pokemon price files in archive")
        seven_zip.extract(path=tmp, targets=members)
        for member in sorted(members):
            group = _parse_group((Path(tmp) / member).read_bytes(), member)
            group_id = int(member.split("/")[2])
            group_count += 1
            empty_group_count += not group
            rows.extend({"date": day, "group_id": group_id, **row} for row in group)
    if not rows:
        raise SchemaError("no Pokemon prices in archive")
    prices = pl.DataFrame(rows, schema=PRICE_SCHEMA).sort("product_id", "printing", "group_id")
    return DayPrices(prices, group_count, empty_group_count)


def _check_day(found: str, expected: str, member: str) -> bool:
    if found != expected:
        raise SchemaError(f"{member}: folder date does not match archive date {expected}")
    return True


def _parse_group(body: bytes, member: str) -> list[dict]:
    payload = json.loads(body)
    if payload.get("success") is not True or payload.get("errors"):
        raise SchemaError(f"{member}: upstream reported an error")
    rows = []
    for record in payload["results"]:
        if record.keys() != COLUMNS.keys():
            raise SchemaError(f"{member}: unexpected fields {sorted(record.keys() ^ COLUMNS)}")
        if record["productId"] is None or record["subTypeName"] is None:
            raise SchemaError(f"{member}: null product or printing")
        rows.append({name: record[source] for source, (name, _) in COLUMNS.items()})
    return rows
