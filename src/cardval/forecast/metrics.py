"""Score forecasts. Rows are averaged within a fold, then folds are averaged equally."""

import numpy as np
import polars as pl

from cardval.forecast.baselines import QUANTILES, NoChange

BOOTSTRAP_SAMPLES = 2_000
# Outcomes of one fold run 30 days into the next, so neighbouring folds are resampled in pairs.
BOOTSTRAP_BLOCK = 2
MIN_FOLDS_FOR_INTERVAL = 8


def _pinball(name: str) -> pl.Expr:
    quantile = QUANTILES[name]
    miss = pl.col("target") - pl.col(name)
    return pl.max_horizontal(quantile * miss, (quantile - 1) * miss).mean()


SCORES = {
    "mae": (pl.col("target") - pl.col("p50")).abs().mean(),
    "pinball_p10": _pinball("p10"),
    "pinball_p50": _pinball("p50"),
    "pinball_p90": _pinball("p90"),
    "coverage": pl.col("target").is_between(pl.col("p10"), pl.col("p90")).mean(),
    "width": (pl.col("p90") - pl.col("p10")).mean(),
    "rows": pl.len(),
}


def score_folds(predictions: pl.DataFrame, by: list[str] | None = None) -> pl.DataFrame:
    """One row of scores per model and fold (and segment), over rows with an outcome."""
    return (
        predictions.filter(pl.col("target").is_not_null())
        .group_by("model", "fold", *(by or []))
        .agg(**SCORES)
        .with_columns(pinball=pl.mean_horizontal("pinball_p10", "pinball_p50", "pinball_p90"))
        .sort("model", "fold", *(by or []))
    )


def average_folds(scores: pl.DataFrame, by: list[str] | None = None) -> pl.DataFrame:
    names = [name for name in (*SCORES, "pinball") if name != "rows"]
    return (
        scores.group_by("model", *(by or []))
        .agg(pl.col(names).mean(), pl.col("rows").sum(), folds=pl.len())
        .sort("model", *(by or []))
    )


def compare_with_no_change(
    scores: pl.DataFrame, metric: str, seed: int = 0
) -> dict[str, dict[str, float | str | None]]:
    """Mean difference from no change per model, with a 95% bootstrap interval over folds."""
    wide = scores.pivot(on="model", index="fold", values=metric).sort("fold")
    result = {}
    for model in wide.columns[1:]:
        if model == NoChange.name:
            continue
        difference = (wide[model] - wide[NoChange.name]).to_numpy()
        low, high = _bootstrap_interval(difference, seed)
        if low is None:
            verdict = "too few folds"
        elif high < 0:
            verdict = "better"
        elif low > 0:
            verdict = "worse"
        else:
            verdict = "no clear difference"
        result[model] = {
            "difference": float(difference.mean()),
            "low": low,
            "high": high,
            "verdict": verdict,
        }
    return result


def _bootstrap_interval(values: np.ndarray, seed: int) -> tuple[float | None, float | None]:
    n = len(values)
    if n < MIN_FOLDS_FOR_INTERVAL:
        return None, None
    blocks = -(-n // BOOTSTRAP_BLOCK)
    starts = np.random.default_rng(seed).integers(0, n, size=(BOOTSTRAP_SAMPLES, blocks))
    picks = (starts[:, :, None] + np.arange(BOOTSTRAP_BLOCK)).reshape(BOOTSTRAP_SAMPLES, -1) % n
    low, high = np.quantile(values[picks[:, :n]].mean(axis=1), [0.025, 0.975])
    mean, widen = values.mean(), _small_sample_factor(n / BOOTSTRAP_BLOCK)
    return float(mean + (low - mean) * widen), float(mean + (high - mean) * widen)


def _small_sample_factor(blocks: float) -> float:
    """Widening that plain bootstrap intervals need when there are few independent blocks.

    They ignore the uncertainty in the spread itself: this restores the n/(n-1) variance
    correction and swaps the normal 97.5% point for (approximately) the Student t one.
    """
    z = 1.96
    freedom = blocks - 1
    t = z + (z**3 + z) / (4 * freedom)
    return t / z * (blocks / freedom) ** 0.5
