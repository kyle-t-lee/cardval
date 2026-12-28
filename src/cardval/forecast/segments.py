"""Price tiers and set-age groups, used both by baselines and in reports."""

import polars as pl

MIN_PRICE = 1.0


def _band(column: str, bounds: list[tuple[float, str]], top: str) -> pl.Expr:
    value = pl.col(column)
    expr = pl.when(value.is_null()).then(pl.lit("unknown"))
    for upper, label in bounds:
        expr = expr.when(value < upper).then(pl.lit(label))
    return expr.otherwise(pl.lit(top))


PRICE_TIERS = ["$1-5", "$5-20", "$20-100", "$100+"]
SET_AGES = ["<90 days", "90d-1y", "1-5y", "5y+", "unknown"]


def add_segments(examples: pl.DataFrame) -> pl.DataFrame:
    """Label rows using only what was known on the forecast date."""
    return examples.with_columns(
        price_tier=_band("market_price", [(5, "$1-5"), (20, "$5-20"), (100, "$20-100")], "$100+"),
        set_age=_band("set_age_days", [(90, "<90 days"), (365, "90d-1y"), (1825, "1-5y")], "5y+"),
    )
