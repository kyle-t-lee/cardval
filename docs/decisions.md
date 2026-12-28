# Decisions

Approved by the owner on 2026-12-28 unless marked otherwise.

## 1. Forecast target
**Chosen:** log market price on day D+30 minus log market price on day D.
**Alternatives:** median price around D+30 (less noisy, but blurs what is predicted; kept as a
sensitivity check); low price (closer to a real listing, but not adjusted for condition).

## 2. Backtest splits
**Chosen:** expanding training window, 30-day test folds, weekly forecast dates, at least 180 days of
history. The last 6 folds stay sealed until Phase 2.
**Alternatives:** fixed-length window (adapts faster, less data); daily forecast dates (more rows, but
heavily overlapping targets add little information).

## 3. Metrics
**Chosen:** every fold counts equally. MAE on log price against no change, with bootstrap intervals
over folds; pinball loss at P10/P50/P90; 80% interval coverage reported with interval width.
**Alternative:** every row counts equally, which lets today's larger catalogue dominate.

## 4. Which cards
**Chosen:** store everything in category 3. Headline results cover singles at $1 or more on the
forecast date, with $5 or more reported separately. World Championship and jumbo cards are excluded.
**Alternatives:** all prices (nearly half of rows are under $1, where one cent is a large log move);
$5 or more only (closest to resale, but less data).

## 5. Series key
**Chosen:** `(product_id, printing)`.
**Alternative:** include the set. Rejected because 42 products changed set across the seven sample days.

## 6. Price storage
**Chosen:** one Parquet file per day in monthly folders, plus an ingest log with each archive's
checksum. Days can be rebuilt independently, and rerunning is a no-op.
**Alternatives:** one file per month (fewer files, but adding a day rewrites the month); a DuckDB
database file (one writer at a time, so no parallel loading).

## 7. Unexpected data
**Chosen:** an archive with missing or extra fields fails and is logged; other days still load.
Suspicious prices are flagged and never changed.
**Alternative:** drop or clip outliers on load. Rejected because it hides real moves, and spotting an
outlier often needs later prices, which would leak.

## 8. Reading archives
**Chosen:** `py7zr`, so no system 7-Zip is needed locally or in CI.
**Alternative:** the `7z` command, an extra system dependency.

## 9. Which products are singles
**Chosen:** a product is a single if it has a rarity other than "Code Card". Checked against all 222 sets:
nothing without a rarity was a card. First Partner Pack is excluded with the jumbo cards, because its
cards are oversized. Products sold as a set of V-UNION pieces are kept.
**Alternative:** match words in product names. Rejected as fragile ("G Booster" is a card).
*Made during milestone 2; pending owner review.*

## 10. Set release dates
**Chosen:** TCGplayer's `publishedOn`, corrected by `reference/set_dates.csv`. For 14 sets it only
showed the day we fetched it. Sets that mix cards from many years have no age. If a set was priced more
than 180 days before its supposed release, its age is treated as unknown.
**Alternative:** first day seen in the archive. Rejected because the archive starts in 2024.
*Made during milestone 2; pending owner review.*

## 11. Cards that disappear or lose their price
**Chosen:** no target, and each case is counted by reason in `target_status`. `target_last_seen` assumes
the last known price held, for a sensitivity check. `target_median` uses the 7 days ending on D+30, not
centred on it, so it is known at the same time as the main target and the split rules stay the same.
**Alternatives:** fill in the last price as the real target (invents outcomes); drop silently (hides
survivorship bias).
*Made during milestone 2; pending owner review.*

## 12. Features built so far
**Chosen:** only what the baselines and reports need: price, 30-day change, days unchanged, set age and
rarity. If the archive from exactly 30 days ago is missing, one up to 3 days older is used.
**Alternative:** build the LightGBM features now. Left for Phase 2.
*Made during milestone 2; pending owner review.*

## Known limitations

- **Condition:** TCGCSV has no per-condition prices. Market price is treated as a general raw price; for
  older cards it can reflect played copies.
- **Volume:** there is no sales count, so thin trading can only be inferred from unchanged prices.
- **Metadata history:** rarity, names and set dates are today's values applied to past dates, a small
  leak. Products deleted before our first metadata snapshot cannot be classified, so they are left out
  and counted (118 of 37,234 rows on 2024-02-08).
- **Archive cache:** where the full history will be stored is not decided yet.
