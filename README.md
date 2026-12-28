# cardval

Forecasts the price of raw Pokemon cards 30 days out, with an uncertainty range. Work in progress:
the data pipeline, features and targets are built; the baselines and backtest are next.

```bash
uv sync
uv run cardval download 2024-02-08 2024-02-14
uv run cardval ingest
uv run cardval quality
uv run cardval metadata
uv run cardval dataset
```

Design choices and known limitations are in [docs/decisions.md](docs/decisions.md).
Price data comes from [TCGCSV](https://tcgcsv.com). It is downloaded locally, not included here.
