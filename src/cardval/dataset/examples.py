"""Build one table of features and targets per forecast date.

Leakage is prevented by construction: `features_at` opens only price files dated on or before
the forecast date, and `targets_at` is the only code that opens later ones.
"""

from datetime import date, timedelta

import polars as pl

from cardval.dataset.cards import EXCLUDED_SETS
from cardval.storage import DataPaths

HORIZON_DAYS = 30
TREND_DAYS = 30
TREND_TOLERANCE_DAYS = 3  # if the archive from 30 days ago is missing, accept one this much older
UNCHANGED_WINDOW_DAYS = 90
MEDIAN_WINDOW_DAYS = 7
MEDIAN_MIN_PRICES = 4
FORECAST_EVERY_DAYS = 7
MAX_PRESALE_DAYS = 180

SERIES = ["product_id", "printing"]


def price_days(paths: DataPaths) -> list[date]:
    return sorted(date.fromisoformat(f.stem) for f in paths.prices.glob("month=*/*.parquet"))


def read_prices(paths: DataPaths, first: date, last: date) -> pl.DataFrame:
    """Read market prices from the files dated first to last, and open no others."""
    days = [first + timedelta(days=n) for n in range((last - first).days + 1)]
    files = [file for day in days if (file := paths.price_file(day)).exists()]
    columns = {
        "date": pl.Date,
        "group_id": pl.Int64,
        "product_id": pl.Int64,
        "printing": pl.String,
        "market_price": pl.Float64,
    }
    if not files:
        return pl.DataFrame(schema=columns)
    return pl.read_parquet(files, columns=list(columns), hive_partitioning=False)


def features_at(
    paths: DataPaths, day: date, cards: pl.DataFrame, releases: pl.DataFrame
) -> tuple[pl.DataFrame, dict[str, int]]:
    """Features for every single priced on `day`, plus counts of the rows left out."""
    history = read_prices(paths, day - timedelta(days=UNCHANGED_WINDOW_DAYS), day)
    today = history.filter(pl.col("date") == day).join(
        cards, on="product_id", how="left", validate="m:1"
    )
    if today.select(SERIES).is_duplicated().any():
        raise ValueError(f"{day}: duplicate series; see `cardval quality`")

    is_single = pl.col("kind") == "single"
    in_excluded_set = pl.col("group_id").is_in(list(EXCLUDED_SETS))
    has_price = pl.col("market_price") > 0
    singles = today.filter(is_single & ~in_excluded_set)
    examples = singles.filter(has_price)
    counts = {
        "rows": today.height,
        "not_single": today.filter(pl.col("kind").is_in(["sealed", "code_card"])).height,
        "excluded_set": today.filter(is_single & in_excluded_set).height,
        "no_metadata": today["kind"].null_count(),
        "no_price": singles.height - examples.height,
        "examples": examples.height,
    }

    priced = history.filter(has_price).sort("date")
    past = _last_price(
        priced,
        day - timedelta(days=TREND_DAYS + TREND_TOLERANCE_DAYS),
        day - timedelta(days=TREND_DAYS),
    )
    age = (pl.lit(day) - pl.col("release_date")).dt.total_days()
    return (
        examples.join(past, on=SERIES, how="left", validate="1:1")
        .join(_days_unchanged(priced, day), on=SERIES, how="left", validate="1:1")
        .join(releases, on="group_id", how="left", validate="m:1")
        .select(
            forecast_date=pl.lit(day),
            product_id="product_id",
            printing="printing",
            group_id="group_id",
            rarity="rarity",
            market_price="market_price",
            change_30d=(pl.col("market_price") / pl.col("last_price")).log(),
            days_unchanged="days_unchanged",
            # A set priced long before its "release" has a wrong date, so its age is unknown.
            set_age_days=pl.when(age >= -MAX_PRESALE_DAYS).then(age),
        )
        .sort(SERIES),
        counts,
    )


def _last_price(priced: pl.DataFrame, first: date, last: date) -> pl.DataFrame:
    return (
        priced.filter(pl.col("date").is_between(first, last))
        .group_by(SERIES)
        .agg(last_price=pl.col("market_price").sort_by("date").last())
    )


def _days_unchanged(priced: pl.DataFrame, day: date) -> pl.DataFrame:
    """Days the current price has held, as far back as the window reaches."""
    current = priced.filter(pl.col("date") == day).select(*SERIES, current="market_price")
    runs = priced.join(current, on=SERIES, how="inner")
    differs = pl.col("market_price") != pl.col("current")
    last_other = pl.col("date").filter(differs).max()
    since = pl.col("date").filter((pl.col("date") > last_other) | last_other.is_null()).min()
    return runs.group_by(SERIES).agg(days_unchanged=(pl.lit(day) - since).dt.total_days())


def targets_at(paths: DataPaths, day: date, features: pl.DataFrame, last_day: date) -> pl.DataFrame:
    """Add the 30-day log price change. Only `target_status == "ok"` rows have a target."""
    target_day = day + timedelta(days=HORIZON_DAYS)
    base = features.with_columns(target_date=pl.lit(target_day))
    if target_day > last_day or not paths.price_file(target_day).exists():
        status = "pending" if target_day > last_day else "no_archive"
        empty = pl.lit(None, pl.Float64)
        return base.with_columns(
            target_status=pl.lit(status), target=empty, target_median=empty, target_last_seen=empty
        )

    future = read_prices(paths, day + timedelta(days=1), target_day)
    final = future.filter(pl.col("date") == target_day).select(
        *SERIES, final="market_price", listed=pl.lit(True)
    )
    priced = future.filter(pl.col("market_price") > 0)
    recent = pl.col("date") > target_day - timedelta(days=MEDIAN_WINDOW_DAYS)
    window = priced.group_by(SERIES).agg(
        median=pl.when(recent.sum() >= MEDIAN_MIN_PRICES).then(
            pl.col("market_price").filter(recent).median()
        ),
        last_seen=pl.col("market_price").sort_by("date").last(),
    )
    start = pl.col("market_price")
    status = (
        pl.when(pl.col("listed").is_null())
        .then(pl.lit("disappeared"))
        .when(pl.col("final").is_null() | (pl.col("final") <= 0))
        .then(pl.lit("no_price"))
        .otherwise(pl.lit("ok"))
    )
    return (
        base.join(final, on=SERIES, how="left", validate="1:1")
        .join(window, on=SERIES, how="left", validate="1:1")
        .with_columns(target_status=status)
        .with_columns(
            target=pl.when(pl.col("target_status") == "ok").then((pl.col("final") / start).log()),
            target_median=(pl.col("median") / start).log(),
            # Assumes a card with no later price kept its last known one.
            target_last_seen=(pl.col("last_seen").fill_null(start) / start).log(),
        )
        .drop("listed", "final", "median", "last_seen")
        .sort(SERIES)
    )
