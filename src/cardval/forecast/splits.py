"""Rolling, time-based backtest folds."""

from dataclasses import dataclass
from datetime import date, timedelta

import polars as pl

from cardval.dataset.examples import HORIZON_DAYS

MIN_HISTORY_DAYS = 180
TEST_DAYS = 30
# Six folds of the history up to 2026-12-28 start on or after this day and stay unseen until
# Phase 2. It is a fixed date because "the last six folds" would move as new archives arrive.
SEALED_FROM = date(2026, 5, 28)


@dataclass(frozen=True)
class Fold:
    number: int
    test_start: date
    test_end: date  # inclusive

    def train(self, examples: pl.DataFrame) -> pl.DataFrame:
        """Rows whose outcome was already known the day before the test period starts."""
        return examples.filter(
            (pl.col("target_date") < self.test_start) & (pl.col("target_status") == "ok")
        )

    def test(self, examples: pl.DataFrame) -> pl.DataFrame:
        return examples.filter(pl.col("forecast_date").is_between(self.test_start, self.test_end))


def make_folds(first_day: date, last_day: date) -> list[Fold]:
    """Back-to-back test periods that are unsealed and whose outcomes are all observed."""
    folds = []
    start = first_day + timedelta(days=MIN_HISTORY_DAYS + HORIZON_DAYS)
    while True:
        end = start + timedelta(days=TEST_DAYS - 1)
        if end >= SEALED_FROM or end + timedelta(days=HORIZON_DAYS) > last_day:
            return folds
        folds.append(Fold(len(folds) + 1, start, end))
        start = end + timedelta(days=1)
