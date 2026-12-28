# cardval

Forecasts the price of raw Pokemon cards 30 days out, with an uncertainty range. Work in progress:
the pipeline, baselines and backtest are built, but have not yet run on the full price history, so there
are no results to report.

```bash
uv sync
uv run cardval download 2024-02-08 2024-02-14
uv run cardval metadata
uv run cardval rebuild
```

The backtest needs at least 270 days of prices. `rebuild` uses cached files only and makes no requests.

Design choices and known limitations are in [docs/decisions.md](docs/decisions.md).
Price data comes from [TCGCSV](https://tcgcsv.com). It is downloaded locally, not included here.
