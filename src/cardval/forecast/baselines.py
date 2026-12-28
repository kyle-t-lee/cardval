"""Three simple forecasters of the 30-day change in log price.

Each gives a point forecast. All share one way of adding a range: the 10th and 90th
percentile of their own training errors within a price tier. Differences between models
therefore come from the point forecast, not from how the range was made.
"""

from typing import Protocol

import numpy as np
import polars as pl

QUANTILES = {"p10": 0.1, "p50": 0.5, "p90": 0.9}
MIN_GROUP_ROWS = 200


class PointModel(Protocol):
    name: str

    def fit(self, train: pl.DataFrame) -> None: ...

    def predict(self, rows: pl.DataFrame) -> pl.Series: ...

    def params(self) -> dict[str, float]: ...


class NoChange:
    name = "no_change"

    def fit(self, train: pl.DataFrame) -> None:
        pass

    def predict(self, rows: pl.DataFrame) -> pl.Series:
        return pl.zeros(rows.height, dtype=pl.Float64, eager=True)

    def params(self) -> dict[str, float]:
        return {}


class RecentTrend:
    """A fitted fraction of the last 30 days' change; no change when that is unknown."""

    name = "recent_trend"

    def fit(self, train: pl.DataFrame) -> None:
        moved = train.filter(pl.col("change_30d") != 0)
        x, y = moved["change_30d"].to_numpy(), moved["target"].to_numpy()
        self.damping = weighted_median(y / x, np.abs(x)) if len(x) else 0.0

    def predict(self, rows: pl.DataFrame) -> pl.Series:
        return rows["change_30d"].fill_null(0.0) * self.damping

    def params(self) -> dict[str, float]:
        return {"damping": self.damping}


class SetAgeRarity:
    """Median past change for the same set age and rarity, or a broader group if rows are few."""

    name = "set_age_rarity"

    def fit(self, train: pl.DataFrame) -> None:
        self.by_both = _group_medians(train, ["set_age", "rarity"], "both")
        self.by_age = _group_medians(train, ["set_age"], "age")
        self.overall = train["target"].median()

    def predict(self, rows: pl.DataFrame) -> pl.Series:
        return (
            rows.select("set_age", "rarity")
            .join(self.by_both, on=["set_age", "rarity"], how="left", maintain_order="left")
            .join(self.by_age, on="set_age", how="left", maintain_order="left")
            .select(pl.coalesce("both", "age", pl.lit(self.overall)))
            .to_series()
        )

    def params(self) -> dict[str, float]:
        return {"overall_median": self.overall, "groups": float(self.by_both.height)}


def _group_medians(train: pl.DataFrame, keys: list[str], name: str) -> pl.DataFrame:
    return (
        train.group_by(keys)
        .agg(pl.col("target").median().alias(name), rows=pl.len())
        .filter(pl.col("rows") >= MIN_GROUP_ROWS)
        .drop("rows")
    )


def weighted_median(values: np.ndarray, weights: np.ndarray) -> float:
    """The b that minimises sum(weights * |values - b|).

    With values y/x and weights |x| this is the slope through zero with the lowest absolute
    error, which matches the metric and is not thrown off by a few extreme moves.
    """
    order = np.argsort(values)
    cumulative = np.cumsum(weights[order])
    return float(values[order][np.searchsorted(cumulative, cumulative[-1] / 2)])


def forecast(model: PointModel, train: pl.DataFrame, test: pl.DataFrame) -> pl.DataFrame:
    """Fit on `train`, then return p10, p50 and p90 for each row of `test`, in order."""
    model.fit(train)
    errors = train.select("price_tier", error=pl.col("target") - model.predict(train))

    def spread(name: str) -> pl.Expr:
        return pl.col("error").quantile(QUANTILES[name], "linear")

    # Clipping keeps p10 <= p50 <= p90 even if training errors were one-sided.
    ranges = errors.group_by("price_tier").agg(
        low=spread("p10").clip(upper_bound=0), high=spread("p90").clip(lower_bound=0)
    )
    overall = errors.select(low=spread("p10"), high=spread("p90")).row(0)
    return (
        test.select("price_tier", p50=model.predict(test))
        .join(ranges, on="price_tier", how="left", maintain_order="left")
        .select(
            p10=pl.col("p50") + pl.col("low").fill_null(min(overall[0], 0)),
            p50="p50",
            p90=pl.col("p50") + pl.col("high").fill_null(max(overall[1], 0)),
        )
    )
