"""Turn backtest predictions into the printed tables."""

from collections.abc import Sequence

import polars as pl

from cardval.forecast.backtest import MODELS, BacktestResult
from cardval.forecast.metrics import average_folds, compare_with_no_change, score_folds
from cardval.forecast.segments import PRICE_TIERS, SET_AGES

NAMES = [model.name for model in MODELS]


def format_report(result: BacktestResult) -> str:
    predictions, folds = result.predictions, result.folds
    return "\n\n".join(
        [
            f"{folds.height} folds, tested {folds['test_start'][0]} to {folds['test_end'][-1]}.\n"
            "Each fold counts equally. Lower is better, except coverage (goal 80%).",
            _headline("Singles at $1 or more", predictions),
            _headline("Singles at $5 or more", predictions.filter(pl.col("market_price") >= 5)),
            _segments("MAE by price", predictions, "price_tier", PRICE_TIERS),
            _segments("MAE by set age", predictions, "set_age", SET_AGES),
            _segments(
                "P10-P90 coverage by price", predictions, "price_tier", PRICE_TIERS, "coverage"
            ),
            _missing(predictions),
            _by_fold(result),
        ]
    )


def _headline(title: str, predictions: pl.DataFrame) -> str:
    if predictions["target"].count() == 0:
        return f"{title}\nno rows"
    scores = score_folds(predictions)
    average = {row["model"]: row for row in average_folds(scores).to_dicts()}
    rows = []
    for name in NAMES:
        row = average[name]
        rows.append(
            [
                name,
                f"{row['mae']:.4f}",
                f"{row['pinball']:.4f}",
                *(f"{row[f'pinball_{q}']:.4f}" for q in ("p10", "p50", "p90")),
                f"{row['coverage']:.1%}",
                f"{row['width']:.3f}",
            ]
        )
    header = ["model", "MAE", "pinball", "at P10", "at P50", "at P90", "coverage", "width"]
    lines = [f"{title} ({average[NAMES[0]]['rows']:,} forecasts)", _table(header, rows)]
    for metric in ("mae", "pinball"):
        for name, c in compare_with_no_change(scores, metric).items():
            interval = "" if c["low"] is None else f" (95% {c['low']:+.4f} to {c['high']:+.4f})"
            label = metric.upper() if metric == "mae" else metric
            lines.append(
                f"{name} vs no_change, {label}: {c['difference']:+.4f}{interval}: {c['verdict']}"
            )
    return "\n".join(lines)


def _segments(
    title: str, predictions: pl.DataFrame, column: str, order: list[str], metric: str = "mae"
) -> str:
    average = average_folds(score_folds(predictions, [column]), [column])
    cells = {(r["model"], r[column]): r for r in average.to_dicts()}
    rows = []
    for value in order:
        if (NAMES[0], value) not in cells:
            continue
        found = [cells[name, value] for name in NAMES]
        shown = [f"{r[metric]:.1%}" if metric == "coverage" else f"{r[metric]:.4f}" for r in found]
        rows.append([value, *shown, f"{found[0]['rows']:,}", str(found[0]["folds"])])
    return f"{title}\n{_table(['', *NAMES, 'forecasts', 'folds'], rows)}"


def _missing(predictions: pl.DataFrame) -> str:
    one = predictions.filter(pl.col("model") == NAMES[0])
    counts = dict(one["target_status"].value_counts(sort=True).iter_rows())
    total = sum(counts.values())
    lines = [
        "Outcomes: "
        + ", ".join(f"{name} {count:,} ({count / total:.2%})" for name, count in counts.items()),
        "MAE under other ways of measuring the outcome",
    ]
    rows = []
    for column, label in (
        ("target", "price on day 30 (headline)"),
        ("target_last_seen", "missing cards keep last price"),
        ("target_median", "median of days 24-30"),
    ):
        scored = predictions.with_columns(target=pl.col(column))
        if scored["target"].count() == 0:
            continue
        average = {r["model"]: r["mae"] for r in average_folds(score_folds(scored)).to_dicts()}
        rows.append([label, *(f"{average[name]:.4f}" for name in NAMES)])
    return "\n".join([*lines, _table(["", *NAMES], rows)])


def _by_fold(result: BacktestResult) -> str:
    scores = score_folds(result.predictions).pivot(on="model", index="fold", values="mae")
    rows = [
        [
            str(r["fold"]),
            str(r["test_start"]),
            str(r["last_train_outcome"]),
            f"{r['train_rows']:,}",
            str(r["test_dates"]),
            *(f"{r[name]:.4f}" for name in NAMES),
            f"{r['recent_trend_damping']:+.3f}",
        ]
        for r in result.folds.join(scores, on="fold").sort("fold").to_dicts()
    ]
    header = ["fold", "test start", "train until", "train rows", "dates", *NAMES, "damping"]
    return f"MAE by fold\n{_table(header, rows)}"


def _table(header: Sequence[str], rows: list[list[str]]) -> str:
    widths = [max(len(row[i]) for row in [header, *rows]) for i in range(len(header))]
    return "\n".join(
        "  ".join(
            cell.ljust(width) if i == 0 else cell.rjust(width)
            for i, (cell, width) in enumerate(zip(row, widths, strict=True))
        )
        for row in [header, *rows]
    )
