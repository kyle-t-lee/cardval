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
*Made during milestone 2; reviewed by the owner before milestone 3.*

## 10. Set release dates
**Chosen:** TCGplayer's `publishedOn`, corrected by `reference/set_dates.csv`. For 14 sets it only
showed the day we fetched it. Sets that mix cards from many years have no age. If a set was priced more
than 180 days before its supposed release, its age is treated as unknown.
**Alternative:** first day seen in the archive. Rejected because the archive starts in 2024.
*Made during milestone 2; reviewed by the owner before milestone 3.*

## 11. Cards that disappear or lose their price
**Chosen:** no target, and each case is counted by reason in `target_status`. `target_last_seen` assumes
the last known price held, for a sensitivity check. `target_median` uses the 7 days ending on D+30, not
centred on it, so it is known at the same time as the main target and the split rules stay the same.
**Alternatives:** fill in the last price as the real target (invents outcomes); drop silently (hides
survivorship bias).
*Made during milestone 2; reviewed by the owner before milestone 3.*

## 12. Features built so far
**Chosen:** only what the baselines and reports need: price, 30-day change, days unchanged, set age and
rarity. If the archive from exactly 30 days ago is missing, one up to 3 days older is used.
**Alternative:** build the LightGBM features now. Left for Phase 2.
*Made during milestone 2; reviewed by the owner before milestone 3.*

## 13. Sealed test period
**Chosen:** the last 6 folds start on a fixed date, 2026-05-28, and the backtest never opens example
files from then on. "The last 6 folds" would drift open as new archives arrive. Outcomes of the last
open fold still run up to 30 days into the sealed period.
**Alternative:** leave a 30-day gap before the sealed period, at the cost of one open fold.
*Made during milestone 3; pending owner review.*

## 14. Baseline details
**Chosen:** trend is `damping x last 30 days' change`, with the damping that minimises absolute error on
training data. Set-age/rarity is a median that falls back to set age, then to everything, below 200 rows.
All three get P10 and P90 from their own training errors by price tier, so they differ only in the point
forecast. Models train on the same $1+ cards they are scored on.
**Alternatives:** undamped trend (a weak opponent); least squares (pulled around by extreme moves);
ranges by set age as well (likely better for new sets, but few rows).
*Made during milestone 3; pending owner review.*

## 15. When a model counts as better
**Chosen:** the 95% interval of its fold-by-fold difference from no change must be entirely below zero.
Folds are resampled in neighbouring pairs, because one fold's outcomes run into the next, and the
interval is widened for the small number of folds. In simulations with 21 folds, a useless model was
called better 2.3% of the time with independent folds and 4.1% with strongly correlated ones; without
the widening it was 5% to 7%.
**Alternative:** plain bootstrap over folds. Rejected because of those false positives.
*Made during milestone 3; pending owner review.*

## 16. Experiment tracking
**Chosen:** `mlflow-skinny` with a local SQLite file and telemetry off. Predictions in Parquet are the
source of truth.
**Alternatives:** full `mlflow` (649 MB installed against 94 MB); plain-folder storage (no longer
supported by current MLflow).
*Made during milestone 3; pending owner review.*

## 17. Download pace
**Chosen:** 90 seconds between archives and 1 second between other requests. TCGCSV does not publish its
archive limit. It answered HTTP 429 after 24 archives at one a second, and after 46 at one per 30
seconds, which fits roughly one a minute after a short burst. On a 429 the downloader waits 30 minutes
and tries once more. It stops if refused again straight away, on the third 429 of a run, or on any 403.
**Alternatives:** faster batches with pauses (the docs warn of bans for heavy archive use); always
stopping on a 429 (safest, but a day-long run then needs watching).
*Made during milestone 4; pending owner review.*

## Known limitations

- **Condition:** TCGCSV has no per-condition prices. Market price is treated as a general raw price; for
  older cards it can reflect played copies.
- **Volume:** there is no sales count, so thin trading can only be inferred from unchanged prices.
- **Metadata history:** rarity, names and set dates are today's values applied to past dates, a small
  leak. Products deleted before our first metadata snapshot cannot be classified, so they are left out
  and counted (118 of 37,234 rows on 2024-02-08).
- **Archive cache:** where the full history will be stored is not decided yet.
