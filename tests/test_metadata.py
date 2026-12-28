import json
from datetime import date

import httpx
import pytest

from cardval.ingest.download import DownloadError, TcgcsvClient
from cardval.ingest.metadata import build_metadata_tables, fetch_metadata


def group(group_id, published="2024-01-26"):
    return {"groupId": group_id, "name": f"Set {group_id}", "publishedOn": f"{published}T00:00:00"}


def product(product_id, rarity=None, name="Card"):
    extended = [{"name": "Rarity", "value": rarity}] if rarity else []
    return {"productId": product_id, "name": name, "extendedData": extended}


def save(paths, day, groups, products):
    folder = paths.metadata / day
    (folder / "products").mkdir(parents=True)
    body = {"success": True, "errors": []}
    (folder / "groups.json").write_text(json.dumps(body | {"results": groups}))
    for group_id, items in products.items():
        file = folder / "products" / f"{group_id}.json"
        file.write_text(json.dumps(body | {"results": items}))


def client(paths, handler):
    transport = httpx.MockTransport(handler)
    return TcgcsvClient(paths.request_ledger, transport=transport, sleep=lambda _: None)


def test_fetch_resumes_and_never_repeats_a_request(paths):
    seen = []

    def handler(request):
        seen.append(request.url.path)
        if request.url.path.endswith("/groups"):
            return httpx.Response(200, json={"success": True, "results": [group(1), group(2)]})
        if len(seen) == 3:
            return httpx.Response(429)
        return httpx.Response(200, json={"success": True, "results": [product(10)]})

    with pytest.raises(DownloadError):
        fetch_metadata(paths, client(paths, handler))
    fetch_metadata(paths, client(paths, handler))
    fetch_metadata(paths, client(paths, handler))
    assert seen == [
        "/tcgplayer/3/groups",
        "/tcgplayer/3/1/products",
        "/tcgplayer/3/2/products",
        "/tcgplayer/3/2/products",
    ]


def test_newest_snapshot_wins_and_deleted_products_are_kept(paths):
    save(paths, "2026-01-01", [group(1)], {1: [product(10, "Rare"), product(11, "Promo")]})
    save(paths, "2026-02-01", [group(1, "2024-02-01")], {1: [product(10, "Ultra Rare")]})
    sets, products = build_metadata_tables(paths)
    assert sets["published_on"].to_list() == [date(2024, 2, 1)]
    assert products.select("product_id", "rarity").rows() == [(10, "Ultra Rare"), (11, "Promo")]
