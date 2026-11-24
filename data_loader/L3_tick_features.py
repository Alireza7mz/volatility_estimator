


from __future__ import annotations

import time
from datetime import datetime, timedelta

import polars as pl

from config import (
    MICRO_TICKS_DIR,
    ASSETS,
    SESSION_TZ,
    SESSION_CUTOFF_HOUR,
)


# ======================================================================================
# Stage 1 - Tick-Level Feature Engineering
# ======================================================================================
# Loads the raw Parquet checkpoint (DuckDB-cleaned EURUSD quote ticks),
# computes tick-level microstructure features + session_date,
# validates, and saves a monthly-partitioned Parquet checkpoint.
#
# Changes vs. the previous version of this file:
#   [FIX 1] Months are now cut by SESSION_DATE, not by calendar month of the UTC
#           timestamp. A session crosses UTC midnight, so the old cut split the session
#           that straddles each month boundary across two files (each half looked like
#           a short session: first-tick resets, partial daily aggregates, duplicated
#           session_date across files). Each month is now read with a +/- PAD_DAYS
#           window, features are computed on whole sessions, and only rows whose
#           session_date belongs to the month are kept.
#   [FIX 2] Month filtering uses datetime range predicates (row-group pruning) instead
#           of strftime() on all 370M rows once per month.
#   [FIX 3] sort() is now stable (maintain_order=True) so the dedupe keeps a
#           deterministic row when timestamps tie.
#   [FIX 4] Validation extended: update-classification identity per session, first-tick
#           resets, value ranges, and an outlier-quote warning.
#   [FIX 5] Raw schema check (load_raw_ticks) is actually used.
#
# Input:  MICRO_TICKS_DIR / "{asset}_raw_ticks.parquet"
# Output: MICRO_TICKS_DIR / "{asset}_ticks_enriched" / "YYYY-MM.parquet"   (YYYY-MM = session_date month)
# ======================================================================================


# ======================================================================================
# 1. Constants & Schema
# ======================================================================================

TICK_FEATURE_COLUMNS: list[str] = [
    "timestamp",
    "time_delta",
    "bid_price",
    "bid_size",
    "ask_price",
    "ask_size",
    "spread",
    "raw_ofi",
    "obi",
    "abs_obi",
    "mid_price",
    "micro_price",
    "tick_return",
    "notional_volume",
    "tick_direction",
    "bid_px_chg",
    "ask_px_chg",
    "px_chg",
    "size_only",
    "dup_quote",
]

REQUIRED_RAW_COLUMNS: list[str] = [
    "timestamp",
    "bid_price",
    "bid_size",
    "ask_price",
    "ask_size",
]

SESS = "session_date"

# Days of raw data read on each side of a month so that sessions crossing the month
# boundary are complete. 2 is enough (a session lasts ~24h; weekends add up to 2 days
# of closed market that are filtered anyway).
PAD_DAYS = 2

# Warn if a single tick moves the micro price by more than this (log return).
OUTLIER_TICK_RETURN = 0.005  # 50 bp


# ======================================================================================
# 2. Data Loading
# ======================================================================================

def load_raw_ticks(asset: str) -> pl.LazyFrame:
    """Load the raw Parquet checkpoint, rename to canonical names, verify columns."""
    raw_path = MICRO_TICKS_DIR / f"{asset}_raw_ticks.parquet"

    if not raw_path.exists():
        raise FileNotFoundError(
            f"[Stage 1] Raw Parquet not found at {raw_path}. "
            f"Run the DuckDB cleaner first."
        )

    lf = pl.scan_parquet(raw_path.as_posix())
    lf = lf.rename({"bid": "bid_price", "ask": "ask_price"})

    available = set(lf.collect_schema().names())
    missing = [c for c in REQUIRED_RAW_COLUMNS if c not in available]
    if missing:
        raise ValueError(
            f"[Stage 1] Missing required columns in {raw_path.name}: {missing}. "
            f"Available: {sorted(available)}"
        )
    return lf


# ======================================================================================
# 3. Tick Feature Computation
# ======================================================================================

def compute_tick_features(lf: pl.LazyFrame) -> pl.LazyFrame:
    """
    Compute tick-level features + session_date.

    Steps:
        a) Sort by timestamp ascending (stable); deduplicate.
        b) Sanity filter: ask > bid > 0 and sizes > 0.
        b2) Drop closed-market quotes (Fri >= 17:00 ET through Sun < 17:00 ET).
        d) Compute FX-aware session_date (NY 17:00 ET boundary).
        c) Compute session-aware features (all shift(1) scoped by session_date).
        e) Reset tick_return at each new session.
    """
    # -- (a) Sort + deduplicate -------------------------------------------------------
    lf = lf.sort("timestamp", maintain_order=True)
    lf = lf.unique(subset=["timestamp"], keep="first", maintain_order=True)

    # -- (b) Sanity filter ------------------------------------------------------------
    lf = lf.filter(
        (pl.col("ask_price") > pl.col("bid_price"))
        & (pl.col("bid_price") > 0)
        & (pl.col("bid_size") > 0)
        & (pl.col("ask_size") > 0)
    )

    # -- (b2) Drop closed-market quotes (Fri >= 17:00 ET through Sun < 17:00 ET) ------
    _et = (
        pl.col("timestamp")
        .dt.replace_time_zone("UTC")
        .dt.convert_time_zone(SESSION_TZ)
        .dt.replace_time_zone(None)
    )
    lf = lf.filter(
        ~(
            ((_et.dt.weekday() == 5) & (_et.dt.hour() >= SESSION_CUTOFF_HOUR))
            | (_et.dt.weekday() == 6)
            | ((_et.dt.weekday() == 7) & (_et.dt.hour() < SESSION_CUTOFF_HOUR))
        )
    )

    # -- (d) Session assignment (FX-week aware) ---------------------------------------
    lf = lf.with_columns(
        pl.col("timestamp")
        .dt.replace_time_zone("UTC")
        .dt.convert_time_zone(SESSION_TZ)
        .dt.replace_time_zone(None)
        .alias("_ts_local")
    )
    lf = lf.with_columns(
        pl.col("_ts_local").dt.date().alias("_et_date"),
        pl.col("_ts_local").dt.hour().alias("_et_hour"),
        pl.col("_ts_local").dt.weekday().alias("_et_weekday"),
    )
    lf = lf.with_columns(
        pl.when(pl.col("_et_weekday") == 6)
        .then(pl.col("_et_date") + pl.duration(days=2))
        .when((pl.col("_et_weekday") == 7) & (pl.col("_et_hour") < SESSION_CUTOFF_HOUR))
        .then(pl.col("_et_date") + pl.duration(days=1))
        .when((pl.col("_et_weekday") == 5) & (pl.col("_et_hour") >= SESSION_CUTOFF_HOUR))
        .then(pl.col("_et_date"))
        .when(pl.col("_et_hour") >= SESSION_CUTOFF_HOUR)
        .then(pl.col("_et_date") + pl.duration(days=1))
        .otherwise(pl.col("_et_date"))
        .alias("session_date")
    ).drop(["_ts_local", "_et_date", "_et_hour", "_et_weekday"])

    # -- (c) Session-aware features ---------------------------------------------------

    # time_delta: sub-second precision, reset at session start
    lf = lf.with_columns(
        (pl.col("timestamp").diff().over(SESS).dt.total_microseconds() / 1e6)
        .fill_null(0.0)
        .alias("time_delta")
    )

    # spread
    lf = lf.with_columns(
        (pl.col("ask_price") - pl.col("bid_price")).alias("spread")
    )

    # previous quote, WITHIN session
    lf = lf.with_columns(
        pl.col("bid_price").shift(1).over(SESS).alias("_bid_price_prev"),
        pl.col("ask_price").shift(1).over(SESS).alias("_ask_price_prev"),
        pl.col("bid_size").shift(1).over(SESS).alias("_bid_size_prev"),
        pl.col("ask_size").shift(1).over(SESS).alias("_ask_size_prev"),
    )

    # raw_ofi: Cont, Kukanov, Stoikov (2014)
    lf = lf.with_columns(
        pl.when(pl.col("bid_price") > pl.col("_bid_price_prev"))
        .then(pl.col("bid_size"))
        .when(pl.col("bid_price") == pl.col("_bid_price_prev"))
        .then(pl.col("bid_size") - pl.col("_bid_size_prev"))
        .when(pl.col("bid_price") < pl.col("_bid_price_prev"))
        .then(-pl.col("_bid_size_prev"))
        .otherwise(0.0)
        .alias("_e_bid")
    )
    lf = lf.with_columns(
        pl.when(pl.col("ask_price") > pl.col("_ask_price_prev"))
        .then(-pl.col("_ask_size_prev"))
        .when(pl.col("ask_price") == pl.col("_ask_price_prev"))
        .then(pl.col("ask_size") - pl.col("_ask_size_prev"))
        .when(pl.col("ask_price") < pl.col("_ask_price_prev"))
        .then(pl.col("ask_size"))
        .otherwise(0.0)
        .alias("_e_ask")
    )
    lf = lf.with_columns(
        (pl.col("_e_bid") - pl.col("_e_ask")).alias("raw_ofi")
    )

    # obi
    lf = lf.with_columns(
        ((pl.col("bid_size") - pl.col("ask_size"))
         / (pl.col("bid_size") + pl.col("ask_size")).replace(0.0, None))
        .fill_null(0.0)
        .alias("obi")
    )

    # mid_price
    lf = lf.with_columns(
        ((pl.col("ask_price") + pl.col("bid_price")) / 2.0).alias("mid_price")
    )

    # micro_price
    lf = lf.with_columns(
        ((pl.col("bid_size") * pl.col("ask_price") + pl.col("ask_size") * pl.col("bid_price"))
         / (pl.col("bid_size") + pl.col("ask_size")).replace(0.0, None))
        .fill_null(pl.col("mid_price"))
        .alias("micro_price")
    )

    # tick_return (raw, before session reset)
    lf = lf.with_columns(
        pl.col("micro_price").log().alias("_log_micro")
    )
    lf = lf.with_columns(
        (pl.col("_log_micro") - pl.col("_log_micro").shift(1).over(SESS))
        .alias("_tick_return_raw")
    )

    # notional_volume (quoted depth x micro price; NOT traded volume)
    lf = lf.with_columns(
        ((pl.col("bid_size") + pl.col("ask_size")) / 2.0 * pl.col("micro_price"))
        .alias("notional_volume")
    )

    # tick_direction: sign of micro_price change, forward-filled within session
    lf = lf.with_columns(
        pl.when(pl.col("micro_price") > pl.col("micro_price").shift(1).over(SESS)).then(1)
        .when(pl.col("micro_price") < pl.col("micro_price").shift(1).over(SESS)).then(-1)
        .otherwise(None)
        .alias("_tick_dir_raw")
    )
    lf = lf.with_columns(
        pl.col("_tick_dir_raw").forward_fill().over(SESS).fill_null(1).alias("tick_direction")
    )

    # -- (c2) quote-change flags ------------------------------------------------------
    lf = lf.with_columns(
        pl.col("_bid_price_prev").is_not_null().alias("_has_prev"),
        (pl.col("bid_price") != pl.col("_bid_price_prev")).fill_null(False).alias("_bid_px_chg"),
        (pl.col("ask_price") != pl.col("_ask_price_prev")).fill_null(False).alias("_ask_px_chg"),
        (
            (pl.col("bid_size") != pl.col("_bid_size_prev"))
            | (pl.col("ask_size") != pl.col("_ask_size_prev"))
        ).fill_null(False).alias("_size_chg"),
    )
    lf = lf.with_columns(
        (pl.col("_bid_px_chg") | pl.col("_ask_px_chg")).alias("_px_chg"),
    )
    lf = lf.with_columns(
        pl.col("_bid_px_chg").cast(pl.Int8).alias("bid_px_chg"),
        pl.col("_ask_px_chg").cast(pl.Int8).alias("ask_px_chg"),
        pl.col("_px_chg").cast(pl.Int8).alias("px_chg"),
        ((~pl.col("_px_chg")) & pl.col("_size_chg")).cast(pl.Int8).alias("size_only"),
        (pl.col("_has_prev") & ~pl.col("_px_chg") & ~pl.col("_size_chg"))
            .cast(pl.Int8).alias("dup_quote"),
        pl.col("obi").abs().alias("abs_obi"),
    )

    # -- (e) First tick of each session: tick_return = 0.0 -----------------------------
    lf = lf.with_columns(
        pl.col("_tick_return_raw").fill_null(0.0).alias("tick_return")
    )

    # -- Cleanup + column order -------------------------------------------------------
    lf = lf.drop([
        "_bid_price_prev", "_ask_price_prev", "_bid_size_prev", "_ask_size_prev",
        "_e_bid", "_e_ask", "_log_micro", "_tick_return_raw", "_tick_dir_raw",
        "_has_prev", "_bid_px_chg", "_ask_px_chg", "_size_chg", "_px_chg",
    ])

    return lf.select(TICK_FEATURE_COLUMNS + ["session_date"])


# ======================================================================================
# 4. Validation
# ======================================================================================

def validate_ticks(df: pl.DataFrame) -> None:
    """Validate the enriched tick frame before saving."""
    print(f"\n{'='*60}")
    print("STAGE 1 - TICK VALIDATION")
    print(f"{'='*60}")
    print(f"  Total ticks: {len(df):,}")

    # 1. No nulls
    null_exprs = [pl.col(c).is_null().sum().alias(c) for c in TICK_FEATURE_COLUMNS + [SESS]]
    null_counts = df.select(null_exprs).row(0, named=True)
    total_nulls = sum(null_counts.values())
    if total_nulls > 0:
        for col, count in null_counts.items():
            if count > 0:
                print(f"  WARNING: {col} has {count:,} null values")
        raise AssertionError(f"Stage 1: {total_nulls:,} nulls in feature columns")
    print("  No nulls: PASS")

    # 2. tick_direction in {-1, +1}
    unique_dirs = df.select(pl.col("tick_direction").unique()).to_series().to_list()
    assert set(unique_dirs).issubset({-1, 1}), f"tick_direction invalid: {unique_dirs}"
    print(f"  tick_direction in {{-1, +1}}: PASS ({sorted(unique_dirs)})")

    # 3. Timestamp ordered
    assert df["timestamp"].is_sorted(), "Timestamps are not sorted ascending"
    print("  Timestamp ascending: PASS")

    # 4. Binary flags
    for col in ("bid_px_chg", "ask_px_chg", "px_chg", "size_only", "dup_quote"):
        uniq = df.select(pl.col(col).unique()).to_series().to_list()
        assert set(uniq).issubset({0, 1}), f"{col} non-binary: {uniq}"
    print("  binary flags in {0, 1}: PASS")

    # 5. Value ranges
    assert df.select((pl.col("spread") > 0).all()).item(), "spread must be > 0"
    assert df.select((pl.col("time_delta") >= 0).all()).item(), "negative time_delta"
    assert df.select(pl.col("abs_obi").is_between(0.0, 1.0).all()).item(), "abs_obi outside [0,1]"
    assert df.select((pl.col("bid_px_chg") <= pl.col("px_chg")).all()).item(), "bid_px_chg > px_chg"
    assert df.select((pl.col("ask_px_chg") <= pl.col("px_chg")).all()).item(), "ask_px_chg > px_chg"
    print("  value ranges and flag consistency: PASS")

    # 6. Per-session identities
    per_sess = df.group_by(SESS, maintain_order=True).agg(
        pl.len().alias("n"),
        (pl.col("px_chg").sum() + pl.col("size_only").sum() + pl.col("dup_quote").sum()).alias("classified"),
        pl.col("time_delta").first().alias("td0"),
        pl.col("tick_return").first().alias("tr0"),
        pl.col("raw_ofi").first().alias("ofi0"),
    )
    bad = per_sess.filter((pl.col("n") - pl.col("classified")) != 1)
    assert bad.height == 0, f"update classification does not add up in sessions:\n{bad}"
    assert per_sess.filter((pl.col("td0") != 0) | (pl.col("tr0") != 0) | (pl.col("ofi0") != 0)).height == 0, \
        "first tick of a session is not reset"
    print(f"  per-session identities ({per_sess.height} sessions): PASS")

    # 7. Outlier-quote warning (does not fail the run)
    max_abs_ret = df.select(pl.col("tick_return").abs().max()).item()
    max_spread = df.select(pl.col("spread").max()).item()
    flag = "  <-- CHECK" if max_abs_ret > OUTLIER_TICK_RETURN else ""
    print(f"  max |tick_return|: {max_abs_ret:.6f}{flag}")
    print(f"  max spread: {max_spread:.6f}")

    print(f"  session_date range: {df[SESS].min()} -> {df[SESS].max()}")
    print(f"{'='*60}\n")


# ======================================================================================
# 5. Month Iteration, Save Checkpoint
# ======================================================================================

def _month_iter(first: datetime, last: datetime):
    y, m = first.year, first.month
    while (y, m) <= (last.year, last.month):
        yield y, m
        m += 1
        if m == 13:
            y, m = y + 1, 1


def process_and_save_by_month(asset: str) -> None:
    """
    Process month by month (by SESSION_DATE month), reading a padded UTC window so that
    every session is computed whole.
    """
    lf_raw = load_raw_ticks(asset)

    bounds = lf_raw.select(
        pl.col("timestamp").min().alias("lo"),
        pl.col("timestamp").max().alias("hi"),
    ).collect().row(0, named=True)
    print(f"[Stage 1] Raw data spans {bounds['lo']} -> {bounds['hi']}")

    output_dir = MICRO_TICKS_DIR / f"{asset}_ticks_enriched"
    output_dir.mkdir(parents=True, exist_ok=True)

    total_ticks_processed = 0

    for y, m in _month_iter(bounds["lo"], bounds["hi"]):
        month_str = f"{y:04d}-{m:02d}"
        t0 = time.time()

        start = datetime(y, m, 1)
        end = datetime(y + 1, 1, 1) if m == 12 else datetime(y, m + 1, 1)
        lo = start - timedelta(days=PAD_DAYS)
        hi = end + timedelta(days=PAD_DAYS)

        lf_win = lf_raw.filter(
            (pl.col("timestamp") >= lo) & (pl.col("timestamp") < hi)
        )

        lf_feat = compute_tick_features(lf_win).filter(
            pl.col(SESS).is_between(start.date(), (end - timedelta(days=1)).date())
        )

        df_month = lf_feat.collect()

        if df_month.height == 0:
            print(f"[Stage 1] {month_str}: no ticks (missing month?) - skipped")
            continue

        print(f"\n[Stage 1] Month: {month_str}")
        validate_ticks(df_month)

        output_path = output_dir / f"{asset}_{month_str}.parquet"
        df_month.write_parquet(output_path.as_posix(), compression="zstd")

        total_ticks_processed += len(df_month)
        print(f"  [Checkpoint] {month_str}: {len(df_month):,} ticks -> {output_path.name} ({time.time() - t0:.2f}s)")

    print(f"\n[Stage 1] All months saved! Total ticks processed: {total_ticks_processed:,}")


# ======================================================================================
# 6. Main
# ======================================================================================

def main() -> None:
    total_start = time.time()

    for asset in ASSETS:
        print(f"\n{'#'*60}")
        print(f"# Stage 1 - {asset}")
        print(f"{'#'*60}")
        process_and_save_by_month(asset)

    print(f"\n{'#'*60}")
    print(f"# Stage 1 complete in {time.time() - total_start:.2f}s")
    print(f"{'#'*60}")


if __name__ == "__main__":
    main()