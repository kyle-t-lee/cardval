"""Write the examples table for a list of forecast dates."""

from datetime import date
from pathlib import Path

import polars as pl

from cardval.dataset.cards import classify_products, load_release_dates
from cardval.dataset.examples import (
    FORECAST_EVERY_DAYS,
    features_at,
    price_days,
    targets_at,
)
from cardval.storage import DataPaths, write_parquet

TARGET_STATUSES = ("ok", "disappeared", "no_price", "no_archive", "pending")


def weekly_forecast_dates(days: list[date]) -> list[date]:
    """Every seventh calendar day counted from the first archive, where an archive exists."""
    return [day for day in days if (day - days[0]).days % FORECAST_EVERY_DAYS == 0]


def build_examples(
    paths: DataPaths, corrections_csv: Path, forecast_dates: list[date] | None = None
) -> pl.DataFrame:
    """Rebuild all example files and return one summary row per forecast date."""
    days = price_days(paths)
    if not days:
        raise FileNotFoundError("no prices; run `cardval ingest` first")
    forecast_dates = sorted(set(forecast_dates or weekly_forecast_dates(days)))
    if missing := set(forecast_dates) - set(days):
        raise FileNotFoundError(f"no prices for {', '.join(map(str, sorted(missing)))}")
    cards = classify_products(pl.read_parquet(paths.products))
    releases = load_release_dates(pl.read_parquet(paths.sets), corrections_csv)

    for stale in paths.examples.glob("*.parquet"):
        stale.unlink()
    summary = []
    for day in forecast_dates:
        features, counts = features_at(paths, day, cards, releases)
        examples = targets_at(paths, day, features, days[-1])
        write_parquet(examples, paths.examples / f"{day.isoformat()}.parquet")
        statuses = dict(examples["target_status"].value_counts().iter_rows())
        summary.append(
            {"forecast_date": day}
            | counts
            | {"unknown_age": examples["set_age_days"].null_count()}
            | {name: statuses.get(name, 0) for name in TARGET_STATUSES}
        )
    return pl.DataFrame(summary)
