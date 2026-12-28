"""Fetch set and product metadata, and turn it into the `sets` and `products` tables.

TCGCSV only serves today's metadata, so there is no history of what a rarity or name used
to be. Snapshots are kept because products deleted upstream disappear from later ones.
"""

import json
from datetime import UTC, date, datetime
from pathlib import Path

import polars as pl

from cardval.ingest.download import TcgcsvClient
from cardval.ingest.extract import POKEMON_CATEGORY, SchemaError
from cardval.storage import DataPaths, write_parquet

SET_SCHEMA = {
    "group_id": pl.Int64,
    "set_name": pl.String,
    "published_on": pl.Date,
    "snapshot": pl.Date,
}
PRODUCT_SCHEMA = {
    "product_id": pl.Int64,
    "name": pl.String,
    "rarity": pl.String,
    "number": pl.String,
    "snapshot": pl.Date,
}


def fetch_metadata(paths: DataPaths, client: TcgcsvClient, refresh: bool = False) -> Path:
    """Complete the latest snapshot, or start today's. Files already saved are not refetched."""
    snapshots = sorted(paths.metadata.glob("*-*-*"))
    today = paths.metadata / datetime.now(UTC).date().isoformat()
    snapshot = today if refresh or not snapshots else snapshots[-1]
    groups = _fetch(client, f"/tcgplayer/{POKEMON_CATEGORY}/groups", snapshot / "groups.json")
    for group in groups:
        group_id = group["groupId"]
        _fetch(
            client,
            f"/tcgplayer/{POKEMON_CATEGORY}/{group_id}/products",
            snapshot / "products" / f"{group_id}.json",
        )
    return snapshot


def _fetch(client: TcgcsvClient, url: str, target: Path) -> list[dict]:
    if target.exists():
        return _results(target)
    body = client.get(url)
    if body is None:
        raise SchemaError(f"{url}: HTTP 404")
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_name(target.name + ".part")
    partial.write_bytes(body)
    results = _results(partial)
    partial.replace(target)
    return results


def _results(path: Path) -> list[dict]:
    payload = json.loads(path.read_bytes())
    if payload.get("success") is not True or payload.get("errors"):
        raise SchemaError(f"{path.name}: upstream reported an error")
    return payload["results"]


def build_metadata_tables(paths: DataPaths) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Combine all snapshots, keeping the newest version of each set and product."""
    sets: dict[int, dict] = {}
    products: dict[int, dict] = {}
    for folder in sorted(paths.metadata.glob("*-*-*")):
        snapshot = date.fromisoformat(folder.name)
        for group in _results(folder / "groups.json"):
            sets[group["groupId"]] = {
                "group_id": group["groupId"],
                "set_name": group["name"],
                "published_on": date.fromisoformat(group["publishedOn"][:10]),
                "snapshot": snapshot,
            }
        for file in sorted((folder / "products").glob("*.json")):
            for product in _results(file):
                extended = {item["name"]: item["value"] for item in product["extendedData"]}
                products[product["productId"]] = {
                    "product_id": product["productId"],
                    "name": product["name"],
                    "rarity": extended.get("Rarity"),
                    "number": extended.get("Number"),
                    "snapshot": snapshot,
                }
    if not sets:
        raise FileNotFoundError("no metadata snapshot; run `cardval metadata` first")
    set_table = pl.DataFrame(list(sets.values()), schema=SET_SCHEMA).sort("group_id")
    product_table = pl.DataFrame(list(products.values()), schema=PRODUCT_SCHEMA).sort("product_id")
    write_parquet(set_table, paths.sets)
    write_parquet(product_table, paths.products)
    return set_table, product_table
