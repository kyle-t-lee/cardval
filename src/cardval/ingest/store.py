"""Load cached archives into Parquet, one file per day, skipping days already loaded."""

import hashlib
import multiprocessing
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import polars as pl

from cardval.ingest.extract import read_archive
from cardval.ingest.paths import DataPaths, archive_date

# Increase when extract.py changes its output, so existing days are rebuilt.
PARSER_VERSION = 1

LOG_SCHEMA = {
    "date": pl.Date,
    "status": pl.String,
    "sha256": pl.String,
    "parser_version": pl.Int64,
    "row_count": pl.Int64,
    "group_count": pl.Int64,
    "empty_group_count": pl.Int64,
    "error": pl.String,
}


def write_parquet(frame: pl.DataFrame, target: Path) -> None:
    """Write through a temporary file so an interrupted run never leaves half a file."""
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(target.name + ".tmp")
    frame.write_parquet(tmp)
    tmp.replace(target)


def read_log(paths: DataPaths) -> pl.DataFrame:
    if paths.ingest_log.exists():
        return pl.read_parquet(paths.ingest_log)
    return pl.DataFrame(schema=LOG_SCHEMA)


def ingest_archives(paths: DataPaths, workers: int | None = None) -> dict[str, int]:
    """Load every new or changed archive. A bad archive is logged and the rest continue."""
    done = {row["date"]: row for row in read_log(paths).to_dicts()}
    jobs, skipped = [], 0
    for archive in sorted(paths.archives.glob("prices-*.ppmd.7z")):
        day = archive_date(archive)
        with archive.open("rb") as file:
            sha256 = hashlib.file_digest(file, "sha256").hexdigest()
        previous = done.get(day)
        if (
            previous
            and previous["status"] == "ok"
            and previous["sha256"] == sha256
            and previous["parser_version"] == PARSER_VERSION
            and paths.price_file(day).exists()
        ):
            skipped += 1
        else:
            jobs.append((archive, paths.price_file(day), sha256))

    loaded = failed = 0
    if jobs:
        workers = min(workers or min(4, os.cpu_count() or 1), len(jobs))
        # Polars is multithreaded, and forking a multithreaded process can deadlock.
        context = multiprocessing.get_context("spawn")
        with ProcessPoolExecutor(workers, mp_context=context) as pool:
            for entry in pool.map(_ingest_one, *zip(*jobs, strict=True)):
                done[entry["date"]] = entry
                loaded += entry["status"] == "ok"
                failed += entry["status"] == "failed"
                # Saved after each day, so an interrupted backfill resumes where it stopped.
                log = pl.DataFrame(list(done.values()), schema=LOG_SCHEMA).sort("date")
                write_parquet(log, paths.ingest_log)
    return {"loaded": loaded, "skipped": skipped, "failed": failed}


def _ingest_one(archive: Path, target: Path, sha256: str) -> dict:
    entry = dict.fromkeys(LOG_SCHEMA) | {
        "date": archive_date(archive),
        "sha256": sha256,
        "parser_version": PARSER_VERSION,
    }
    try:
        day = read_archive(archive)
    except Exception as exc:  # py7zr raises many types for damaged files
        # A stale table must not stand in for an archive that no longer parses.
        target.unlink(missing_ok=True)
        return entry | {"status": "failed", "error": f"{type(exc).__name__}: {exc}"}
    write_parquet(day.prices, target)
    return entry | {
        "status": "ok",
        "row_count": day.prices.height,
        "group_count": day.group_count,
        "empty_group_count": day.empty_group_count,
    }
