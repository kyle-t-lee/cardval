"""Data quality checks over the ingested price tables.

Findings are diagnostics. Nothing here changes or removes a price, and forecasting code
must not use them as features or filters: a jump is often only recognisable from what the
price did afterwards.
"""

import duckdb
import polars as pl

from cardval.ingest.paths import DataPaths
from cardval.ingest.store import read_log, write_parquet

JUMP_FACTOR = 2.0
JUMP_MIN_PRICE = 1.0
MAX_GAP_DAYS = 3  # only compare days this close; larger gaps make big moves normal
NULL_RATE_RISE = 0.02
ROW_DROP = 0.05

LOG_COUNTS = ("row_count", "group_count", "empty_group_count")

ISSUE_SCHEMA = {
    "check": pl.String,
    "severity": pl.String,
    "date": pl.Date,
    "product_id": pl.Int64,
    "printing": pl.String,
    "detail": pl.String,
}

CHECKS = {
    "missing_days": """
        SELECT 'warning', prev + 1, NULL, NULL,
               (date - prev - 1) || ' day(s) missing, through ' || (date - 1)
        FROM day_pairs WHERE date - prev > 1""",
    "duplicates": """
        SELECT 'error', date, product_id, printing, count(*) || ' rows'
        FROM prices GROUP BY date, product_id, printing HAVING count(*) > 1""",
    "nonpositive_price": """
        SELECT 'error', date, product_id, printing, 'market price ' || market_price
        FROM prices WHERE market_price <= 0""",
    "null_market_price": """
        SELECT 'info', date, NULL, NULL,
               nulls || ' of ' || n || ' rows (' || round(100.0 * nulls / n, 1) || '%)'
        FROM days WHERE nulls > 0""",
    "null_rate_rise": f"""
        SELECT 'warning', date, NULL, NULL,
               'null rate ' || round(100.0 * prev_nulls / prev_n, 1) || '% to '
               || round(100.0 * nulls / n, 1) || '%'
        FROM day_pairs
        WHERE date - prev <= {MAX_GAP_DAYS}
          AND nulls / n - prev_nulls / prev_n > {NULL_RATE_RISE}""",
    "row_count_drop": f"""
        SELECT 'warning', date, NULL, NULL, prev_n || ' rows to ' || n
        FROM day_pairs
        WHERE date - prev <= {MAX_GAP_DAYS} AND n < prev_n * (1 - {ROW_DROP})""",
    "frozen_day": """
        SELECT 'warning', date, NULL, NULL, 'no price changed since ' || any_value(prev)
        FROM moves GROUP BY date HAVING bool_and(price = prev_price)""",
    "price_jump": f"""
        SELECT 'warning', date, product_id, printing,
               printf('%.2f to %.2f since %s', prev_price, price, prev)
        FROM moves
        WHERE greatest(price, prev_price) >= {JUMP_MIN_PRICE}
          AND greatest(price / prev_price, prev_price / price) >= {JUMP_FACTOR}""",
}

VIEWS = f"""
CREATE TABLE days AS
    SELECT date, count(*) AS n, count(*) FILTER (market_price IS NULL) AS nulls
    FROM prices GROUP BY date;
CREATE TABLE day_pairs AS
    SELECT * FROM (
        SELECT *, lag(date) OVER w AS prev, lag(n) OVER w AS prev_n, lag(nulls) OVER w AS prev_nulls
        FROM days WINDOW w AS (ORDER BY date)
    ) WHERE prev IS NOT NULL;
CREATE VIEW moves AS
    SELECT cur.date, pair.prev, cur.product_id, cur.printing,
           cur.market_price AS price, old.market_price AS prev_price
    FROM day_pairs AS pair
    JOIN prices AS cur ON cur.date = pair.date
    JOIN prices AS old
      ON old.date = pair.prev
     AND old.product_id = cur.product_id
     AND old.printing = cur.printing
    WHERE pair.date - pair.prev <= {MAX_GAP_DAYS}
      AND cur.market_price > 0 AND old.market_price > 0;
"""


def run_checks(paths: DataPaths) -> pl.DataFrame:
    """Run every check, save the findings, and return them."""
    found = [_failed_archives(paths)]
    if any(paths.prices.glob("month=*/*.parquet")):
        with duckdb.connect() as db:
            db.from_parquet(
                str(paths.prices / "month=*" / "*.parquet"), hive_partitioning=False
            ).create_view("prices")
            db.execute(VIEWS)
            for name, sql in CHECKS.items():
                rows = [(name, *row) for row in db.execute(sql).fetchall()]
                found.append(pl.DataFrame(rows, schema=ISSUE_SCHEMA, orient="row"))
    issues = pl.concat(found).sort("check", "date", "product_id", "printing")
    write_parquet(issues, paths.quality_issues)
    return issues


def _failed_archives(paths: DataPaths) -> pl.DataFrame:
    failed = read_log(paths).filter(pl.col("status") == "failed")
    rows = [
        ("failed_archive", "error", r["date"], None, None, r["error"]) for r in failed.to_dicts()
    ]
    return pl.DataFrame(rows, schema=ISSUE_SCHEMA, orient="row")


def format_report(log: pl.DataFrame, issues: pl.DataFrame, examples: int = 5) -> str:
    lines = [f"{'date':<12}{'status':<8}{'rows':>8}{'sets':>6}{'empty':>7}"]
    for r in log.to_dicts():
        counts = [r[k] if r[k] is not None else "-" for k in LOG_COUNTS]
        lines.append(f"{r['date']!s:<12}{r['status']:<8}{counts[0]:>8}{counts[1]:>6}{counts[2]:>7}")
    for (check, severity), group in issues.group_by("check", "severity", maintain_order=True):
        lines.append(f"\n{severity.upper()} {check}: {group.height}")
        for r in group.head(examples).to_dicts():
            series = f" {r['product_id']} {r['printing']}" if r["product_id"] else ""
            lines.append(f"  {r['date']}{series}: {r['detail']}")
        if group.height > examples:
            lines.append(f"  ... {group.height - examples} more in quality_issues.parquet")
    clean = [c for c in ("failed_archive", *CHECKS) if c not in set(issues["check"])]
    lines.append(f"\nNo findings: {', '.join(clean) or 'none'}")
    return "\n".join(lines)
