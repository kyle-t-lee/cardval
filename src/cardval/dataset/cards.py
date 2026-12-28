"""Decide which products are raw single cards, and when each set was released."""

import csv
from datetime import date
from pathlib import Path

import polars as pl

# Sets of cards that are not standard playable singles.
EXCLUDED_SETS = {
    2282: "World Championship Decks",
    1528: "Jumbo Cards",
    2776: "First Partner Pack (oversized cards)",
}


def classify_products(products: pl.DataFrame) -> pl.DataFrame:
    """Label each product. TCGplayer gives singles and code cards a rarity, sealed items none."""
    rarity = pl.col("rarity")
    kind = (
        pl.when(rarity.is_null())
        .then(pl.lit("sealed"))
        .when(rarity == "Code Card")
        .then(pl.lit("code_card"))
        .otherwise(pl.lit("single"))
    )
    return products.select("product_id", "rarity", kind=kind)


def load_release_dates(sets: pl.DataFrame, corrections_csv: Path) -> pl.DataFrame:
    """Use TCGplayer's date unless the file corrects it. An empty correction means unknown."""
    with corrections_csv.open(newline="") as file:
        corrections = {
            int(row["group_id"]): date.fromisoformat(row["release_date"])
            if row["release_date"]
            else None
            for row in csv.DictReader(file)
        }
    unknown = corrections.keys() - set(sets["group_id"])
    if unknown:
        raise ValueError(f"{corrections_csv.name}: no such sets {sorted(unknown)}")
    dates = [
        corrections.get(row["group_id"], row["published_on"]) for row in sets.iter_rows(named=True)
    ]
    return sets.select("group_id", release_date=pl.Series(dates, dtype=pl.Date))
