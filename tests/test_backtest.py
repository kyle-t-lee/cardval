"""The backtest on synthetic markets where the right answer is known."""

import json
from datetime import date, timedelta
from itertools import pairwise

import numpy as np
import polars as pl
import pytest
from conftest import envelope, price
from polars.testing import assert_frame_equal

from cardval.cli import main
from cardval.forecast.backtest import run_backtest
from cardval.forecast.baselines import NoChange, RecentTrend, SetAgeRarity, forecast
from cardval.forecast.metrics import (
    _bootstrap_interval,
    average_folds,
    compare_with_no_change,
    score_folds,
)
from cardval.forecast.segments import add_segments
from cardval.forecast.splits import SEALED_FROM, make_folds
from cardval.storage import write_parquet

FIRST = date(2024, 2, 8)
LAST = date(2026, 12, 28)
SERIES = 300
RANGE = ["p10", "p50", "p90"]


def market(kind: str, last: date = LAST) -> pl.DataFrame:
    """Weekly examples. Noise is independent, so only the planted effect is predictable."""
    rng = np.random.default_rng(7)
    frames = []
    for offset in range(0, (last - FIRST).days + 1, 7):
        day = FIRST + timedelta(days=offset)
        change = rng.normal(0, 0.1, SERIES)
        new = np.arange(SERIES) < 60
        effect = {"random": 0.0, "trend": 0.5 * change, "new_sets_fall": np.where(new, -0.3, 0.0)}
        observed = day + timedelta(days=30) <= last
        target = effect[kind] + rng.normal(0, 0.1, SERIES)
        frames.append(
            pl.DataFrame(
                {
                    "forecast_date": [day] * SERIES,
                    "product_id": range(SERIES),
                    "printing": ["Normal"] * SERIES,
                    "rarity": ["Rare"] * SERIES,
                    "market_price": np.tile([0.5, 2.0, 10.0, 50.0, 200.0], SERIES // 5),
                    "change_30d": change,
                    "set_age_days": np.where(new, 30, 3000),
                    "target_date": [day + timedelta(days=30)] * SERIES,
                    "target_status": ["ok" if observed else "pending"] * SERIES,
                    "target": target if observed else [None] * SERIES,
                    "target_median": target if observed else [None] * SERIES,
                    "target_last_seen": target if observed else [None] * SERIES,
                },
                schema_overrides={
                    c: pl.Float64 for c in ("target", "target_median", "target_last_seen")
                },
            )
        )
    return pl.concat(frames)


def save(paths, examples: pl.DataFrame, last: date = LAST) -> None:
    for (day,), rows in examples.group_by("forecast_date"):
        write_parquet(rows, paths.examples / f"{day}.parquet")
    for day in (FIRST, last):  # the backtest reads only the first and last dates of these
        paths.price_file(day).parent.mkdir(parents=True, exist_ok=True)
        paths.price_file(day).touch()


def compare(result, metric="mae"):
    return compare_with_no_change(score_folds(result.predictions), metric)


# Splits and leakage


def test_folds_cover_the_open_period_without_overlap():
    folds = make_folds(FIRST, LAST)
    assert len(folds) == 21
    assert folds[0].test_start == FIRST + timedelta(days=210)
    for before, after in pairwise(folds):
        assert after.test_start == before.test_end + timedelta(days=1)
    assert folds[-1].test_end == SEALED_FROM - timedelta(days=1)
    assert make_folds(FIRST, FIRST + timedelta(days=268)) == []
    assert len(make_folds(FIRST, FIRST + timedelta(days=269))) == 1


def test_training_outcomes_are_known_before_each_test_period():
    examples = market("random")
    for fold in make_folds(FIRST, LAST):
        train, test = fold.train(examples), fold.test(examples)
        assert train["target_date"].max() < fold.test_start <= test["forecast_date"].min()
        assert train["target"].null_count() == 0


def test_outcomes_from_the_test_period_on_never_change_a_forecast(paths):
    examples = market("trend")
    save(paths, examples)
    before = run_backtest(paths).predictions
    for number in (1, 10):
        start = make_folds(FIRST, LAST)[number - 1].test_start
        changed = examples.with_columns(
            pl.when(pl.col("target_date") >= start)
            .then(pl.col(c) * -9 + 3)
            .otherwise(pl.col(c))
            .alias(c)
            for c in ("target", "target_median", "target_last_seen")
        )
        save(paths, changed)
        after = run_backtest(paths).predictions
        in_fold = pl.col("fold") == number
        assert_frame_equal(before.filter(in_fold)[RANGE], after.filter(in_fold)[RANGE])
        assert not before.filter(in_fold)["target"].equals(after.filter(in_fold)["target"])


def test_sealed_examples_are_never_opened(paths):
    save(paths, market("random"))
    sealed = [f for f in paths.examples.iterdir() if date.fromisoformat(f.stem) >= SEALED_FROM]
    assert sealed
    for file in sealed:
        file.write_bytes(b"not parquet")
    assert run_backtest(paths).predictions["forecast_date"].max() < SEALED_FROM


# Known markets


def test_nothing_beats_no_change_in_a_random_market(paths):
    save(paths, market("random"))
    result = run_backtest(paths)
    assert all(c["verdict"] != "better" for c in compare(result).values())
    scores = average_folds(score_folds(result.predictions))
    assert scores["coverage"].to_list() == pytest.approx([0.8] * 3, abs=0.02)


def test_trend_wins_only_where_there_is_a_trend(paths):
    save(paths, market("trend"))
    result = run_backtest(paths)
    for metric in ("mae", "pinball"):
        verdicts = {name: c["verdict"] for name, c in compare(result, metric).items()}
        assert verdicts["recent_trend"] == "better"
        assert verdicts["set_age_rarity"] != "better"
    assert result.folds["recent_trend_damping"].to_list() == pytest.approx([0.5] * 21, abs=0.03)


def test_set_age_wins_only_where_new_sets_fall(paths):
    save(paths, market("new_sets_fall"))
    result = run_backtest(paths)
    verdicts = {name: c["verdict"] for name, c in compare(result).items()}
    assert verdicts["set_age_rarity"] == "better"
    assert verdicts["recent_trend"] != "better"


def test_cheap_cards_are_left_out(paths):
    save(paths, market("random"))
    assert run_backtest(paths).predictions["market_price"].min() == 2.0


def test_too_little_history_is_an_error(paths, capsys):
    last = FIRST + timedelta(days=100)
    save(paths, market("random", last), last)
    assert main(["--data-dir", str(paths.root), "backtest"]) == 1
    assert "no complete fold" in capsys.readouterr().err


# Baselines


def rows(**columns) -> pl.DataFrame:
    n = len(next(iter(columns.values())))
    base = {"market_price": [2.0] * n, "set_age_days": [3000] * n, "rarity": ["Rare"] * n}
    return add_segments(pl.DataFrame(base | columns, strict=False))


def test_damping_minimises_absolute_error():
    rng = np.random.default_rng(1)
    x = rng.normal(0, 0.2, 500)
    y = 0.3 * x + rng.standard_t(2, 500) * 0.05
    model = RecentTrend()
    model.fit(rows(change_30d=x, target=y))
    grid = np.linspace(-1, 1, 4001)
    best = grid[np.abs(y[:, None] - x[:, None] * grid).mean(axis=0).argmin()]
    assert model.damping == pytest.approx(best, abs=0.001)


def test_trend_falls_back_to_no_change():
    model = RecentTrend()
    model.fit(rows(change_30d=[0.2, None, 0.0], target=[0.1, 5.0, 5.0]))
    assert model.predict(rows(change_30d=[None, 1.0])).to_list() == pytest.approx([0.0, 0.5])
    model.fit(rows(change_30d=pl.Series([None], dtype=pl.Float64), target=[0.1]))
    assert model.damping == 0.0


def test_set_age_rarity_uses_broader_groups_when_rows_are_few():
    groups = [("Rare", 3000, 0.1, 200), ("Promo", 3000, 0.9, 199), ("Rare", 30, -0.5, 10)]
    train = pl.concat(
        rows(rarity=[r] * n, set_age_days=[age] * n, target=[y] * n) for r, age, y, n in groups
    )
    model = SetAgeRarity()
    model.fit(train)
    wanted = rows(rarity=["Promo", "Rare", "Rare"], set_age_days=[3000, 3000, 30])
    # Promo has 199 rows, so it uses its age group. New sets have 10, so they use the overall.
    assert model.predict(wanted).to_list() == pytest.approx([0.1, 0.1, 0.1])


def test_ranges_follow_price_tier_errors_and_stay_ordered():
    spread = np.linspace(-1, 1, 101)
    train = rows(
        market_price=[2.0] * 101 + [50.0] * 101, target=np.concatenate([spread, spread / 10 + 1])
    )
    out = forecast(NoChange(), train, rows(market_price=[50.0, 2.0, 500.0]))
    assert out.row(1) == pytest.approx((-0.8, 0.0, 0.8))
    assert out.row(0) == pytest.approx((0.0, 0.0, 1.08))
    assert (out["p10"] <= out["p50"]).all()
    assert (out["p50"] <= out["p90"]).all()
    assert out.null_count().sum_horizontal().item() == 0


# Metrics


def test_scores_match_hand_calculation():
    predictions = pl.DataFrame(
        {
            "model": ["m"] * 4,
            "fold": [1, 1, 1, 2],
            "p10": [-1.0] * 4,
            "p50": [0.0] * 4,
            "p90": [1.0] * 4,
            "target": [2.0, 0.0, None, -0.5],
        }
    )
    first, second = score_folds(predictions).to_dicts()
    assert first["rows"] == 2
    assert first["mae"] == pytest.approx(1.0)
    assert first["coverage"] == pytest.approx(0.5)
    assert first["pinball_p10"] == pytest.approx((0.1 * 3 + 0.1 * 1) / 2)
    assert first["pinball_p90"] == pytest.approx((0.9 * 1 + 0.1 * 1) / 2)
    assert second["mae"] == pytest.approx(0.5)
    # Fold 1 has more rows but the same weight.
    assert average_folds(score_folds(predictions))["mae"].item() == pytest.approx(0.75)


@pytest.mark.parametrize(
    ("differences", "verdict"),
    [
        ([-0.02, -0.01] * 5, "better"),
        ([0.02, 0.01] * 5, "worse"),
        ([-0.02, 0.02, 0.01, -0.01] * 3, "no clear difference"),
        ([-0.02] * 7, "too few folds"),
    ],
)
def test_verdicts(differences, verdict):
    scores = pl.DataFrame(
        {
            "model": ["no_change"] * len(differences) + ["other"] * len(differences),
            "fold": [*range(len(differences))] * 2,
            "mae": [0.1] * len(differences) + [0.1 + d for d in differences],
        }
    )
    assert compare_with_no_change(scores, "mae")["other"]["verdict"] == verdict


def test_a_useless_model_is_rarely_called_better():
    rng = np.random.default_rng(5)
    trials = 600
    called_better = 0
    for _ in range(trials):
        noise = rng.normal(size=22)
        # Neighbouring folds share outcomes, so their differences are correlated.
        _, high = _bootstrap_interval(noise[1:] + 0.6 * noise[:-1], seed=0)
        called_better += high < 0
    assert called_better / trials < 0.05  # nominally 0.025


# The one command


def test_rebuild_from_cached_archives(paths, make_archive, tmp_path, capsys):
    rng = np.random.default_rng(3)
    # Forecast dates are every 7th day; their targets and trends need days 2 past each.
    for offset in range(0, 271):
        if offset % 7 in (0, 2) or offset == 270:
            prices = [price(n, market=float(m)) for n, m in enumerate(rng.uniform(4, 6, 8))]
            make_archive(str(FIRST + timedelta(days=offset)), {"3/1": envelope(prices)})
    products = [
        {"productId": n, "name": "Card", "extendedData": [{"name": "Rarity", "value": "Rare"}]}
        for n in range(8)
    ]
    groups = [{"groupId": 1, "name": "Set", "publishedOn": "2020-01-01T00:00:00"}]
    snapshot = paths.metadata / "2026-01-01"
    (snapshot / "products").mkdir(parents=True)
    (snapshot / "groups.json").write_text(json.dumps(envelope(groups)))
    (snapshot / "products" / "1.json").write_text(json.dumps(envelope(products)))
    dates = tmp_path / "dates.csv"
    dates.write_text("group_id,set_name,release_date,source\n")

    command = ["--data-dir", str(paths.root), "--set-dates", str(dates), "rebuild"]
    assert main(command) == 0
    first = capsys.readouterr().out
    assert "1 folds" in first
    for name in ("no_change", "recent_trend", "set_age_rarity"):
        assert name in first
    assert not paths.request_ledger.exists(), "rebuild must not contact TCGCSV"
    assert (paths.mlflow / "mlflow.db").exists()

    assert main(command) == 0
    second = capsys.readouterr().out
    assert second.split("\n\n", 1)[1] == first.split("\n\n", 1)[1]
