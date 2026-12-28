from datetime import date

import polars as pl
import pytest
from conftest import envelope, price

from cardval.ingest import store
from cardval.ingest.extract import PRICE_SCHEMA, SchemaError, read_archive
from cardval.ingest.store import ingest_archives, read_log

DAY = "2024-02-08"


def test_keeps_only_pokemon_and_types_columns(make_archive):
    archive = make_archive(
        DAY,
        {
            "3/604": envelope([price(1), price(1, "Holofoil", None)]),
            "3/609": envelope([]),
            "1/10": envelope([price(99)]),
            "85/30": envelope([price(98)]),
        },
    )
    day = read_archive(archive)
    assert day.prices.schema == pl.Schema(PRICE_SCHEMA)
    assert day.prices.select(
        "date", "group_id", "product_id", "printing", "market_price"
    ).rows() == [
        (date(2024, 2, 8), 604, 1, "Holofoil", None),
        (date(2024, 2, 8), 604, 1, "Normal", 2.0),
    ]
    assert (day.group_count, day.empty_group_count) == (2, 1)


def _without(field):
    return {k: v for k, v in price().items() if k != field}


@pytest.mark.parametrize(
    "payload",
    [
        envelope([_without("marketPrice")]),
        envelope([price() | {"condition": "NM"}]),
        envelope([price() | {"subTypeName": None}]),
        envelope([]),
        envelope([price()]) | {"success": False},
        envelope([price()]) | {"errors": ["boom"]},
    ],
    ids=["missing", "extra", "null-key", "no-prices", "unsuccessful", "errors"],
)
def test_rejects_unexpected_content(make_archive, payload):
    with pytest.raises(SchemaError):
        read_archive(make_archive(DAY, {"3/604": payload}))


def test_rejects_wrong_day_and_missing_category(make_archive):
    with pytest.raises(SchemaError, match="does not match"):
        read_archive(make_archive(DAY, {"3/604": envelope([price()])}, folder="2024-02-09"))
    with pytest.raises(SchemaError, match="no Pokemon price files"):
        read_archive(make_archive(DAY, {"1/604": envelope([price()])}))


def test_ingest_is_idempotent(paths, make_archive):
    for day in (DAY, "2024-03-09"):
        make_archive(day, {"3/604": envelope([price()])})
    assert ingest_archives(paths) == {"loaded": 2, "skipped": 0, "failed": 0}
    files = sorted(paths.root.rglob("*.parquet"))
    before = [(f, f.stat().st_mtime_ns) for f in files]
    assert paths.price_file(date(2024, 3, 9)) in files

    assert ingest_archives(paths) == {"loaded": 0, "skipped": 2, "failed": 0}
    assert [(f, f.stat().st_mtime_ns) for f in sorted(paths.root.rglob("*.parquet"))] == before


def test_reloads_only_when_needed(paths, make_archive, monkeypatch):
    make_archive(DAY, {"3/604": envelope([price()])})
    ingest_archives(paths)
    target = paths.price_file(date.fromisoformat(DAY))

    target.unlink()
    assert ingest_archives(paths)["loaded"] == 1

    make_archive(DAY, {"3/604": envelope([price(), price(2)])})
    assert ingest_archives(paths)["loaded"] == 1
    assert pl.read_parquet(target).height == 2

    monkeypatch.setattr(store, "PARSER_VERSION", store.PARSER_VERSION + 1)
    assert ingest_archives(paths)["loaded"] == 1
    assert read_log(paths).height == 1


def test_bad_archive_is_logged_and_others_load(paths, make_archive):
    make_archive(DAY, {"3/604": envelope([price()])})
    broken = make_archive("2024-02-09", {"3/604": envelope([price()])})
    ingest_archives(paths)
    broken.write_bytes(broken.read_bytes()[:60])
    make_archive("2024-02-10", {"3/604": envelope([price()])})

    assert ingest_archives(paths) == {"loaded": 1, "skipped": 1, "failed": 1}
    log = {str(r["date"]): r for r in read_log(paths).to_dicts()}
    assert log["2024-02-09"]["status"] == "failed"
    assert log["2024-02-09"]["error"]
    assert not paths.price_file(date(2024, 2, 9)).exists()

    make_archive("2024-02-09", {"3/604": envelope([price()])})
    assert ingest_archives(paths) == {"loaded": 1, "skipped": 2, "failed": 0}
