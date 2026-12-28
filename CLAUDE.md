# cardval

Forecasts raw Pokemon card prices 30 days out. Phase 1 is the data pipeline, baselines and backtest.
Decisions and their alternatives are in `docs/decisions.md`; add an entry for each major one.

## Commands

- `uv sync`: install
- `uv run pytest`, `uv run ruff check`, `uv run ruff format`: all must pass before review
- `uv run cardval download START [END]`: fetch archives that are not cached
- `uv run cardval ingest`: load cached archives into Parquet (safe to repeat)
- `uv run cardval metadata`: fetch set and product details once (`--refresh` starts a new snapshot)
- `uv run cardval dataset`: build features and targets for each weekly forecast date
- `uv run cardval backtest`: score the baselines and print the results
- `uv run cardval rebuild`: ingest, dataset and backtest in one go, from cached files only
- `uv run cardval quality`: print the data quality report

## Data rules

- TCGCSV is the only price source. Never delete `data/raw/archives` or download a day twice.
- Ask the owner before using `--allow-backfill`.
- Tests and CI use synthetic archives and never contact TCGCSV. Nothing under `data/` is committed.
- A series is `(product_id, printing)`. The set is not part of the key, because products move sets.
- Raw single cards only: no sealed product, no graded cards.

## Leakage rules

- A forecast for day D may use only archives dated D or earlier.
- `features_at` opens only price files dated D or earlier. Only `targets_at` opens later ones.
- Choose which cards to forecast from what was known on D, never from later prices.
- `quality_issues` is diagnostic. Never use it as a feature or filter.
- Split by time only. Every training target must be observed before the test period starts.
- Never evaluate on forecast dates from 2026-05-28 on (`SEALED_FROM`) before Phase 2, and never move that date.
- Every feature needs a test showing that changing data after D does not change it.

## Conventions

- `cardval.dataset` and `cardval.forecast` never import `cardval.ingest`; they meet at the Parquet tables.
- Polars for transforms, DuckDB for checks and ad hoc queries.
- No placeholder code for later phases.
- Never invent results. If a model does not beat the baseline, say so.
