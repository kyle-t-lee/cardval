from datetime import date

import polars as pl
import pytest
from conftest import envelope, price

from cardval.cli import main
from cardval.ingest.extract import PRICE_SCHEMA
from cardval.ingest.quality import run_checks
from cardval.ingest.store import write_parquet


@pytest.fixture
def load(paths):
    """Write price tables directly from {day: {product_id: market price}}."""

    def write(days: dict[str, dict[int, float | None]], repeat: int = 1) -> None:
        for text, prices in days.items():
            day = date.fromisoformat(text)
            rows = [
                {
                    "date": day,
                    "group_id": 1,
                    "product_id": p,
                    "printing": "Normal",
                    "market_price": m,
                }
                for p, m in prices.items()
            ] * repeat
            write_parquet(pl.DataFrame(rows, schema=PRICE_SCHEMA), paths.price_file(day))

    return write


def found(paths, check):
    return run_checks(paths).filter(pl.col("check") == check)


def test_clean_data_has_no_findings(paths, load):
    load({"2024-02-08": {1: 2.0, 2: 5.0}, "2024-02-09": {1: 2.1, 2: 5.0}})
    assert run_checks(paths).is_empty()


def test_missing_days(paths, load):
    load({"2024-02-08": {1: 2.0}, "2024-02-09": {1: 2.1}, "2024-02-12": {1: 2.2}})
    [issue] = found(paths, "missing_days").to_dicts()
    assert issue["date"] == date(2024, 2, 10)
    assert issue["detail"] == "2 day(s) missing, through 2024-02-11"


def test_duplicates_and_nonpositive_prices_are_errors(paths, load):
    load({"2024-02-08": {1: 0.0}}, repeat=2)
    assert found(paths, "duplicates")["severity"].to_list() == ["error"]
    assert set(found(paths, "nonpositive_price")["severity"]) == {"error"}


def test_same_series_in_two_sets_is_a_duplicate(paths, load):
    load({"2024-02-08": {1: 2.0}})
    target = paths.price_file(date(2024, 2, 8))
    frame = pl.read_parquet(target)
    write_parquet(pl.concat([frame, frame.with_columns(group_id=pl.lit(2, pl.Int64))]), target)
    assert found(paths, "duplicates").height == 1


def test_nulls_and_rising_null_rate(paths, load):
    load({"2024-02-08": {1: 2.0, 2: 1.0}, "2024-02-09": {1: 2.1, 2: None}})
    assert found(paths, "null_market_price")["detail"].to_list() == ["1 of 2 rows (50.0%)"]
    assert found(paths, "null_rate_rise").height == 1


def test_row_count_drop(paths, load):
    full = {p: 2.0 for p in range(20)}
    load({"2024-02-08": full, "2024-02-09": {p: 2.1 for p in range(19)}})
    assert found(paths, "row_count_drop").is_empty()
    load({"2024-02-09": {p: 2.1 for p in range(18)}})
    assert found(paths, "row_count_drop").height == 1


def test_frozen_day(paths, load):
    load({"2024-02-08": {1: 2.0, 2: 3.0}, "2024-02-09": {1: 2.0, 2: 3.0}})
    assert found(paths, "frozen_day").height == 1


def test_price_jumps_up_and_down_but_not_for_cheap_cards(paths, load):
    load(
        {
            "2024-02-08": {1: 10.0, 2: 10.0, 3: 10.0, 4: 0.1},
            "2024-02-09": {1: 20.0, 2: 5.0, 3: 19.0, 4: 0.9},
        }
    )
    assert found(paths, "price_jump")["product_id"].to_list() == [1, 2]


def test_moves_across_a_long_gap_are_not_jumps(paths, load):
    load({"2024-02-08": {1: 10.0}, "2024-03-09": {1: 100.0}})
    assert found(paths, "price_jump").is_empty()


def test_cli_exit_codes(paths, make_archive, capsys):
    data = ["--data-dir", str(paths.root)]
    make_archive("2024-02-08", {"3/1": envelope([price()])})
    assert main([*data, "ingest"]) == 0
    assert main([*data, "quality"]) == 0
    make_archive("2024-02-09", {"3/1": {"success": False}})
    assert main([*data, "ingest"]) == 1
    assert main([*data, "quality"]) == 1
    assert "ERROR failed_archive: 1" in capsys.readouterr().out
