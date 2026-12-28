"""Run every baseline through every fold."""

from dataclasses import dataclass
from datetime import date

import polars as pl

from cardval.dataset.examples import price_days
from cardval.forecast.baselines import NoChange, RecentTrend, SetAgeRarity, forecast
from cardval.forecast.segments import MIN_PRICE, add_segments
from cardval.forecast.splits import SEALED_FROM, make_folds
from cardval.storage import DataPaths, write_parquet

MODELS = (NoChange, RecentTrend, SetAgeRarity)

KEPT = [
    "forecast_date",
    "product_id",
    "printing",
    "market_price",
    "price_tier",
    "set_age",
    "target_status",
    "target",
    "target_median",
    "target_last_seen",
]


@dataclass(frozen=True)
class BacktestResult:
    predictions: pl.DataFrame
    folds: pl.DataFrame  # dates, training rows and fitted parameters


def load_examples(paths: DataPaths) -> pl.DataFrame:
    """Read example files dated before the sealed period, for cards at or above MIN_PRICE."""
    files = [
        file
        for file in sorted(paths.examples.glob("*.parquet"))
        if date.fromisoformat(file.stem) < SEALED_FROM
    ]
    if not files:
        raise FileNotFoundError("no examples; run `cardval dataset` first")
    return add_segments(
        pl.scan_parquet(files).filter(pl.col("market_price") >= MIN_PRICE).collect()
    )


def run_backtest(paths: DataPaths) -> BacktestResult:
    days = price_days(paths)
    examples = load_examples(paths)
    folds = make_folds(days[0], days[-1])
    if not folds:
        raise ValueError(
            f"no complete fold between {days[0]} and {days[-1]}: the first needs 270 days of prices"
        )
    predictions, summaries = [], []
    for fold in folds:
        train, test = fold.train(examples), fold.test(examples)
        if train.is_empty() or test["target"].count() == 0:
            raise ValueError(f"fold {fold.number} ({fold.test_start}) has no usable rows")
        summary = {
            "fold": fold.number,
            "test_start": fold.test_start,
            "test_end": fold.test_end,
            "last_train_outcome": train["target_date"].max(),
            "train_rows": train.height,
            "test_dates": test["forecast_date"].n_unique(),
        }
        for model_class in MODELS:
            model = model_class()
            # The model never receives the test outcomes.
            outcomes = [c for c in test.columns if c.startswith("target")]
            ranges = forecast(model, train, test.drop(outcomes))
            labels = {"fold": fold.number, "model": model.name}
            predictions.append(
                test.select(*(pl.lit(v).alias(k) for k, v in labels.items()), *KEPT).hstack(ranges)
            )
            summary |= {f"{model.name}_{k}": v for k, v in model.params().items()}
        summaries.append(summary)
    result = BacktestResult(pl.concat(predictions), pl.DataFrame(summaries))
    write_parquet(result.predictions, paths.predictions)
    return result
