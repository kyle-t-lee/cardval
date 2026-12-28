"""Command line entry point."""

import argparse
import sys
from datetime import date, timedelta
from pathlib import Path

from cardval.ingest.download import DownloadError, TcgcsvClient, download_archives
from cardval.ingest.paths import DataPaths
from cardval.ingest.quality import format_report, run_checks
from cardval.ingest.store import ingest_archives, read_log


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="cardval")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    commands = parser.add_subparsers(dest="command", required=True)

    download = commands.add_parser("download", help="fetch daily archives that are not cached")
    download.add_argument("start", type=date.fromisoformat)
    download.add_argument("end", type=date.fromisoformat, nargs="?", help="inclusive")
    download.add_argument("--allow-backfill", action="store_true", help="permit over 7 new days")

    ingest = commands.add_parser("ingest", help="load cached archives into Parquet")
    ingest.add_argument("--workers", type=int)

    commands.add_parser("quality", help="check the loaded prices and print a report")

    args = parser.parse_args(argv)
    paths = DataPaths(args.data_dir)
    if args.command == "download":
        return _download(args, paths)
    if args.command == "ingest":
        result = ingest_archives(paths, args.workers)
        print(", ".join(f"{name} {count}" for name, count in result.items()))
        return 1 if result["failed"] else 0
    issues = run_checks(paths)
    print(format_report(read_log(paths), issues))
    return 1 if (issues["severity"] == "error").any() else 0


def _download(args: argparse.Namespace, paths: DataPaths) -> int:
    end = args.end or args.start
    days = [args.start + timedelta(days=n) for n in range((end - args.start).days + 1)]
    if not days:
        print("error: end is before start", file=sys.stderr)
        return 2
    try:
        with TcgcsvClient(paths.request_ledger) as client:
            result = download_archives(days, paths, client, args.allow_backfill)
    except DownloadError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    print(", ".join(f"{name} {len(found)}" for name, found in result.items()))
    if result["not_found"]:
        print("not published:", ", ".join(map(str, result["not_found"])))
    return 0
