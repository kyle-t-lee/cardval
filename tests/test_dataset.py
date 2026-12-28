import math
from datetime import date, timedelta
from pathlib import Path

import polars as pl
import pytest
from polars.testing import assert_frame_equal

from cardval.dataset.build import TARGET_STATUSES, build_examples, weekly_forecast_dates
from cardval.dataset.cards import classify_products, load_release_dates
from cardval.dataset.examples import features_at, targets_at
from cardval.ingest.extract import PRICE_SCHEMA
from cardval.ingest.metadata import PRODUCT_SCHEMA, SET_SCHEMA
from cardval.storage import write_parquet

DAY = date(2024, 6, 1)
SNAPSHOT = date(2026, 1, 1)
RELEASES = pl.DataFrame({"group_id": [1], "release_date": [date(2024, 5, 1)]})
CARDS = pl.DataFrame({"product_id": [1, 2, 3], "rarity": ["Rare"] * 3, "kind": ["single"] * 3})


@pytest.fixture
def put(paths):
    """Write one day of prices, given as {product_id: price}, `offset` days from DAY."""

    def write(offset, prices, group_id=1):
        day = DAY + timedelta(days=offset)
        rows = [
            {
                "date": day,
                "group_id": group_id,
                "product_id": product_id,
                "printing": "Normal",
                "market_price": market,
            }
            for product_id, market in prices.items()
        ]
        write_parquet(pl.DataFrame(rows, schema=PRICE_SCHEMA), paths.price_file(day))

    return write


def features(paths, cards=CARDS, releases=RELEASES):
    return features_at(paths, DAY, cards, releases)


def feature(paths, name):
    return features(paths)[0][name].to_list()


def targets(paths, last_offset=60):
    return targets_at(paths, DAY, features(paths)[0], DAY + timedelta(days=last_offset))


# Leakage


@pytest.mark.parametrize("change", ["delete", "reprice", "corrupt", "add_series"])
def test_features_and_counts_ignore_everything_after_the_forecast_date(paths, put, change):
    for offset in range(-95, 41):
        put(offset, {1: 10 + offset % 7, 2: 5.0, 3: None if offset > 0 else 3.0})
    before, counts = features(paths)
    assert before.null_count().sum_horizontal().item() == 0, "every feature must be exercised"

    for offset in range(1, 41):
        if change == "delete":
            paths.price_file(DAY + timedelta(days=offset)).unlink()
        elif change == "reprice":
            put(offset, {1: 999.0, 2: 0.01, 3: 50.0})
        elif change == "corrupt":
            paths.price_file(DAY + timedelta(days=offset)).write_bytes(b"not parquet")
        else:
            put(offset, {1: 10.0, 2: 5.0, 3: 3.0, 4: 1.0})
    after, counts_after = features(paths)
    assert_frame_equal(before, after)
    assert counts == counts_after


def test_targets_ignore_everything_after_the_target_date(paths, put):
    for offset in range(41):
        put(offset, {1: 10.0 + offset})
    before = targets(paths)
    for offset in range(31, 41):
        paths.price_file(DAY + timedelta(days=offset)).write_bytes(b"not parquet")
    assert_frame_equal(before, targets(paths))


def test_target_columns_never_change_the_features(paths, put):
    for offset in range(-33, 31):
        put(offset, {1: 10.0 + offset / 10})
    plain = features(paths)[0]
    assert_frame_equal(targets(paths).select(plain.columns), plain)


# Which rows become examples


def test_counts_explain_every_row(paths, put):
    cards = pl.DataFrame(
        {
            "product_id": [1, 2, 3, 4],
            "rarity": ["Rare", None, "Code Card", "Promo"],
            "kind": ["single", "sealed", "code_card", "single"],
        }
    )
    put(0, {1: 10.0, 2: 90.0, 3: 0.1, 4: None, 5: 7.0})
    table, counts = features(paths, cards)
    assert table["product_id"].to_list() == [1]
    assert counts == {
        "rows": 5,
        "not_single": 2,
        "excluded_set": 0,
        "no_metadata": 1,
        "unpriced": 1,
        "examples": 1,
    }


@pytest.mark.parametrize("group_id", [2282, 1528, 2776])
def test_excluded_sets(paths, put, group_id):
    put(0, {1: 10.0}, group_id=group_id)
    table, counts = features(paths)
    assert table.is_empty()
    assert counts["excluded_set"] == 1


def test_duplicate_series_stop_the_build(paths, put):
    put(0, {1: 10.0})
    file = paths.price_file(DAY)
    frame = pl.read_parquet(file)
    write_parquet(pl.concat([frame, frame]), file)
    with pytest.raises(ValueError, match="duplicate series"):
        features(paths)


def test_classify_products():
    rows = [
        {"product_id": 1, "rarity": "Rare"},
        {"product_id": 2, "rarity": "None"},
        {"product_id": 3, "rarity": "Code Card"},
        {"product_id": 4, "rarity": None},
    ]
    kinds = classify_products(pl.DataFrame(rows, schema=PRODUCT_SCHEMA))["kind"].to_list()
    assert kinds == ["single", "single", "code_card", "sealed"]


# Feature values


@pytest.mark.parametrize(
    ("past", "expected"),
    [
        ({-30: 5.0, -31: 1.0}, math.log(2)),
        ({-33: 5.0}, math.log(2)),
        ({-31: 5.0, -30: None}, math.log(2)),
        ({-34: 5.0, -29: 5.0}, None),
    ],
    ids=["exact", "older-within-tolerance", "null-falls-back", "too-old-or-too-recent"],
)
def test_change_30d(paths, put, past, expected):
    put(0, {1: 10.0})
    for offset, market in past.items():
        put(offset, {1: market})
    assert feature(paths, "change_30d") == [pytest.approx(expected) if expected else None]


def test_days_unchanged(paths, put):
    put(-95, {1: 1.0, 2: 1.0})
    for offset in range(-90, 1):
        put(offset, {1: 10.0, 2: 5.0 if offset >= -4 else 6.0, 3: 3.0 if offset == 0 else None})
    assert feature(paths, "days_unchanged") == [90, 4, 0]


def test_price_that_returns_to_an_old_value_counts_from_the_return(paths, put):
    for offset, market in {-3: 5.0, -2: 6.0, -1: 5.0, 0: 5.0}.items():
        put(offset, {1: market})
    assert feature(paths, "days_unchanged") == [1]


@pytest.mark.parametrize(
    ("released", "age"),
    [(date(2024, 5, 2), 30), (date(2024, 7, 1), -30), (date(2026, 12, 28), None), (None, None)],
    ids=["released", "presale", "impossible-date", "unknown"],
)
def test_set_age(paths, put, released, age):
    put(0, {1: 10.0})
    releases = pl.DataFrame(
        {"group_id": [1], "release_date": [released]}, schema_overrides={"release_date": pl.Date}
    )
    assert features(paths, releases=releases)[0]["set_age_days"].to_list() == [age]


# Targets


def test_target_values_and_missing_prices(paths, put):
    put(0, {1: 10.0, 2: 10.0, 3: 10.0})
    for offset in range(1, 30):
        put(offset, {1: 10.0, 2: 5.0, 3: 10.0} if offset < 10 else {1: 10.0, 3: 10.0})
    put(30, {1: 20.0, 3: None})
    rows = {r["product_id"]: r for r in targets(paths).to_dicts()}

    assert rows[1]["target_date"] == DAY + timedelta(days=30)
    assert [rows[n]["target_status"] for n in (1, 2, 3)] == ["ok", "disappeared", "no_price"]
    assert rows[1]["target"] == pytest.approx(math.log(2))
    assert rows[2]["target"] is None
    assert rows[3]["target"] is None
    # The median covers days 24 to 30, so one odd final price does not move it.
    assert rows[1]["target_median"] == pytest.approx(0)
    assert rows[2]["target_median"] is None
    assert rows[2]["target_last_seen"] == pytest.approx(math.log(0.5))
    assert rows[3]["target_last_seen"] == pytest.approx(0)


@pytest.mark.parametrize(("last_offset", "status"), [(29, "pending"), (31, "no_archive")])
def test_no_target_without_the_target_day(paths, put, last_offset, status):
    put(0, {1: 10.0})
    put(last_offset, {1: 11.0})
    table = targets(paths, last_offset)
    assert table["target_status"].to_list() == [status]
    assert table.select(pl.col("^target(_median|_last_seen)?$")).row(0) == (None, None, None)


# Set dates and the whole build


def set_table():
    rows = [
        {"group_id": g, "set_name": f"Set {g}", "published_on": SNAPSHOT, "snapshot": SNAPSHOT}
        for g in (1, 2, 3)
    ]
    return pl.DataFrame(rows, schema=SET_SCHEMA)


def test_release_date_corrections(tmp_path):
    csv = tmp_path / "dates.csv"
    csv.write_text("group_id,set_name,release_date,source\n1,Set 1,2004-09-01,x\n2,Set 2,,x\n")
    dates = load_release_dates(set_table(), csv)["release_date"].to_list()
    assert dates == [date(2004, 9, 1), None, SNAPSHOT]
    csv.write_text("group_id,set_name,release_date,source\n9,Set 9,2004-09-01,x\n")
    with pytest.raises(ValueError, match="no such sets"):
        load_release_dates(set_table(), csv)


def test_weekly_dates_skip_missing_archives():
    days = [DAY + timedelta(days=n) for n in range(22) if n != 7]
    assert weekly_forecast_dates(days) == [DAY + timedelta(days=n) for n in (0, 14, 21)]


def test_build_is_repeatable_and_removes_old_files(paths, put, tmp_path):
    for offset in range(38):
        put(offset, {1: 10.0 + offset, 2: 5.0, 3: None})
    products = [
        {"product_id": 1, "rarity": "Rare"},
        {"product_id": 2, "rarity": None},
        {"product_id": 3, "rarity": "Rare"},
    ]
    write_parquet(pl.DataFrame(products, schema=PRODUCT_SCHEMA), paths.products)
    write_parquet(set_table(), paths.sets)
    csv: Path = tmp_path / "dates.csv"
    csv.write_text("group_id,set_name,release_date,source\n1,Set 1,2024-05-01,x\n")
    write_parquet(pl.DataFrame({"old": [1]}), paths.examples / "2020-01-01.parquet")

    summary = build_examples(paths, csv)
    left_out = ["not_single", "excluded_set", "no_metadata", "unpriced"]
    assert (summary["rows"] == summary.select(*left_out, "examples").sum_horizontal()).all()
    assert (summary["examples"] == summary.select(TARGET_STATUSES).sum_horizontal()).all()
    assert summary["unpriced"].to_list() == [1] * 6
    assert summary["ok"].to_list() == [1, 1, 0, 0, 0, 0]
    assert summary["pending"].to_list() == [0, 0, 1, 1, 1, 1]
    assert summary["not_single"].to_list() == [1] * 6
    files = sorted(paths.examples.iterdir())
    first = [f.read_bytes() for f in files]
    assert len(files) == 6
    assert_frame_equal(build_examples(paths, csv), summary)
    assert [f.read_bytes() for f in sorted(paths.examples.iterdir())] == first
