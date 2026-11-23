


from __future__ import annotations

import time
from pathlib import Path

import polars as pl

from config import (
    MICRO_TICKS_DIR,
    ASSETS,
    SESSION_TZ,
    SESSION_CUTOFF_HOUR,
)






# Stage 1 — Tick-Level Feature Engineering


"""
Loads the raw Parquet checkpoint (DuckDB-cleaned EURUSD quote ticks),
computes 15 tick-level microstructure features + session_date,
validates, and saves a monthly-partitioned Parquet checkpoint.

Input:  MICRO_TICKS_DIR / "{asset}_raw_ticks.parquet"
Output: MICRO_TICKS_DIR / "{asset}_ticks_enriched" / "YYYY-MM.parquet"

All configuration is imported from config.py. No hardcoded paths.
"""



# ====================================================================================== 1. Constants & Schema


# Canonical tick feature columns (15 total, in order)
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
    "mid_price",
    "micro_price",
    "micro_drift",
    "tick_return",
    "notional_volume",
    "tick_direction",
]

# Required raw columns (after loading the raw Parquet)
REQUIRED_RAW_COLUMNS: list[str] = [
    "timestamp",
    "bid_price",
    "bid_size",
    "ask_price",
    "ask_size",
]



# ====================================================================================== 2. Data Loading



def load_raw_ticks(asset: str) -> pl.LazyFrame:
    """
    Load the raw Parquet checkpoint for the given asset.

    Expected raw schema (from DuckDB cleaner):
        timestamp (Datetime, no timezone, UTC wall-clock),
        bid       (Float64),
        ask       (Float64),
        bid_size  (Float64),
        ask_size  (Float64)

    After rename:
        timestamp, bid_price, bid_size, ask_price, ask_size

    Args:
        asset: Asset symbol (e.g., "EURUSD").

    Returns:
        LazyFrame with canonical column names.

    Raises:
        FileNotFoundError: If the raw Parquet file is missing.
        ValueError: If a required column is missing after rename.
    """
    raw_path = MICRO_TICKS_DIR / f"{asset}_raw_ticks.parquet"

    if not raw_path.exists():
        raise FileNotFoundError(
            f"[Stage 1] Raw Parquet not found at {raw_path}. "
            f"Run the DuckDB cleaner first."
        )

    lf = pl.scan_parquet(raw_path.as_posix())

    # Rename raw DuckDB columns to canonical names
    lf = lf.rename({
        "bid": "bid_price",
        "ask": "ask_price",
    })

    # Verify required columns exist
    available = set(lf.collect_schema().names())
    missing = [c for c in REQUIRED_RAW_COLUMNS if c not in available]
    if missing:
        raise ValueError(
            f"[Stage 1] Missing required columns in {raw_path.name}: {missing}. "
            f"Available: {sorted(available)}"
        )

    return lf



# ====================================================================================== 3. Tick Feature Computation





def compute_tick_features(lf: pl.LazyFrame) -> pl.LazyFrame:
    """
    Compute the 15 tick-level features + session_date.

    Steps:
        a) Sort by timestamp ascending; deduplicate.
        b) Sanity filter: ask > bid > 0 and sizes > 0.
        c) Compute 15 vectorized features (no row loops).
        d) Compute FX-aware session_date (NY 17:00 ET boundary).

    Args:
        lf: LazyFrame with the 5 raw columns.

    Returns:
        LazyFrame with 15 features + session_date.
    """
    # ── (a) Sort + deduplicate ──────────────────────────────────────────────

    lf = lf.sort("timestamp")
    lf = lf.unique(subset=["timestamp"], keep="first", maintain_order=True)

    # ── (b) Sanity filter ───────────────────────────────────────────────────

    lf = lf.filter(
        (pl.col("ask_price") > pl.col("bid_price"))
        & (pl.col("bid_price") > 0)
        & (pl.col("bid_size") > 0)
        & (pl.col("ask_size") > 0)
    )
        # ── (b2) Drop closed-market quotes (Fri >= 17:00 ET through Sun < 17:00 ET) ──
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

    # ── (c) Compute 15 features ─────────────────────────────────────────────

    # 02. time_delta: seconds since previous tick
    lf = lf.with_columns(
        pl.col("timestamp").diff().dt.total_seconds().fill_null(0.0).alias("time_delta")
    )

    # 07. spread
    lf = lf.with_columns(
        (pl.col("ask_price") - pl.col("bid_price")).alias("spread")
    )

    # 08. raw_ofi: Cont et al. (2014) order flow imbalance
    lf = lf.with_columns(
        pl.col("bid_price").shift(1).alias("_bid_price_prev"),
        pl.col("ask_price").shift(1).alias("_ask_price_prev"),
        pl.col("bid_size").shift(1).alias("_bid_size_prev"),
        pl.col("ask_size").shift(1).alias("_ask_size_prev"),
    )

    # e_bid: bid up -> bid_size[t]; unchanged -> diff; down -> -bid_size[t-1]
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

    # e_ask: ask up -> -ask_size[t-1]; unchanged -> diff; down -> ask_size[t]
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

    # 09. obi: order book imbalance
    lf = lf.with_columns(
        (
            (pl.col("bid_size") - pl.col("ask_size"))
            / (pl.col("bid_size") + pl.col("ask_size")).replace(0.0, None)
        )
        .fill_null(0.0)
        .alias("obi")
    )

    # 10. mid_price
    lf = lf.with_columns(
        ((pl.col("ask_price") + pl.col("bid_price")) / 2.0).alias("mid_price")
    )

    # 11. micro_price
    lf = lf.with_columns(
        (
            (pl.col("bid_size") * pl.col("ask_price") + pl.col("ask_size") * pl.col("bid_price"))
            / (pl.col("bid_size") + pl.col("ask_size")).replace(0.0, None)
        )
        .fill_null(pl.col("mid_price"))
        .alias("micro_price")
    )

    # 12. micro_drift
    lf = lf.with_columns(
        (pl.col("micro_price") - pl.col("mid_price")).alias("micro_drift")
    )

    # 13. tick_return (raw, before session reset)
    lf = lf.with_columns(
        pl.col("micro_price").log().alias("_log_micro")
    )
    lf = lf.with_columns(
        (pl.col("_log_micro") - pl.col("_log_micro").shift(1)).alias("_tick_return_raw")
    )

    # 14. notional_volume
    lf = lf.with_columns(
        ((pl.col("bid_size") + pl.col("ask_size")) / 2.0 * pl.col("micro_price"))
        .alias("notional_volume")
    )

    # 15. tick_direction: Lee-Ready state-persistent
    lf = lf.with_columns(
        pl.when(pl.col("micro_price") > pl.col("micro_price").shift(1))
        .then(1)
        .when(pl.col("micro_price") < pl.col("micro_price").shift(1))
        .then(-1)
        .otherwise(None)
        .alias("_tick_dir_raw")
    )
    lf = lf.with_columns(
        pl.col("_tick_dir_raw").forward_fill().fill_null(1).alias("tick_direction")
    )

    # ── (d) Session assignment (FX-week aware) ──────────────────────────────
    #
    # FX week: Sunday 17:00 ET -> Friday 17:00 ET.
    # Weekend ticks (Sat, Sun before 17:00) belong to Monday's session.
    # Friday ticks at/after 17:00 are the last of Friday's session.
    #
    # Note: timestamp is stored as naive UTC.
    # We attach UTC, convert to ET, and strip the timezone to get local ET hour.
    
    lf = lf.with_columns(
        pl.col("timestamp")
        .dt.replace_time_zone("UTC")
        .dt.convert_time_zone(SESSION_TZ)
        .dt.replace_time_zone(None)
        .alias("_ts_local")
    )

    # Extract ET date, hour, and weekday as helper columns
    lf = lf.with_columns(
        pl.col("_ts_local").dt.date().alias("_et_date"),
        pl.col("_ts_local").dt.hour().alias("_et_hour"),
        pl.col("_ts_local").dt.weekday().alias("_et_weekday"),  # Mon=1..Sun=7
    )

    # Build session_date with FX-week awareness
    lf = lf.with_columns(
        pl.when(
            # Saturday -> Monday (weekend ticks)
            pl.col("_et_weekday") == 6
        )
        .then(pl.col("_et_date") + pl.duration(days=2))
        
        .when(
            # Sunday before 17:00 -> Monday (pre-market ticks)
            (pl.col("_et_weekday") == 7) & (pl.col("_et_hour") < SESSION_CUTOFF_HOUR)
        )
        .then(pl.col("_et_date") + pl.duration(days=1))
        
        .when(
            # Friday at/after 17:00 -> stays Friday (market closed)
            (pl.col("_et_weekday") == 5) & (pl.col("_et_hour") >= SESSION_CUTOFF_HOUR)
        )
        .then(pl.col("_et_date"))
        
        .when(
            # All other days at/after 17:00 -> next day
            pl.col("_et_hour") >= SESSION_CUTOFF_HOUR
        )
        .then(pl.col("_et_date") + pl.duration(days=1))
        
        .otherwise(pl.col("_et_date"))
        .alias("session_date")
    )

    # ── First tick of each session: tick_return = 0.0 ───────────────────────

    lf = lf.with_columns(
        pl.when(pl.col("session_date") != pl.col("session_date").shift(1))
        .then(0.0)
        .otherwise(pl.col("_tick_return_raw"))
        .fill_null(0.0)
        .alias("tick_return")
    )

    # ── Cleanup + column order ──────────────────────────────────────────────
    # We also drop the ET helper columns created in the session_date block.

    lf = lf.drop([
        "_bid_price_prev", "_ask_price_prev", "_bid_size_prev", "_ask_size_prev",
        "_e_bid", "_e_ask", "_log_micro", "_tick_return_raw", "_tick_dir_raw",
        "_ts_local", "_et_date", "_et_hour", "_et_weekday",
    ])

    lf = lf.select(TICK_FEATURE_COLUMNS + ["session_date"])

    return lf





# ====================================================================================== 4. Validation


def validate_ticks(df: pl.DataFrame) -> None:
    """
    Validate the enriched tick frame before saving.

    Checks:
        1. No nulls in any of the 15 feature columns.
        2. tick_direction in {-1, +1}.
        3. Timestamp strictly monotonic ascending.
        4. session_date is never null.
        5. tick_return is never null.

    Args:
        df: Enriched tick DataFrame.

    Raises:
        AssertionError: If any check fails.
    """
    print(f"\n{'='*60}")
    print("STAGE 1 — TICK VALIDATION")
    print(f"{'='*60}")
    print(f"  Total ticks: {len(df):,}")

    # 1. No nulls in the 15 feature columns
    null_exprs = [
        pl.col(c).is_null().sum().alias(c) for c in TICK_FEATURE_COLUMNS
    ]
    null_counts = df.select(null_exprs).row(0, named=True)
    total_nulls = sum(null_counts.values())
    if total_nulls > 0:
        for col, count in null_counts.items():
            if count > 0:
                print(f"  WARNING: {col} has {count:,} null values")
        raise AssertionError(f"Stage 1: {total_nulls:,} nulls in feature columns")
    print("  No nulls in feature columns: PASS")

    # 2. tick_direction in {-1, +1}
    unique_dirs = (
        df.select(pl.col("tick_direction").unique()).to_series().to_list()
    )
    assert set(unique_dirs).issubset({-1, 1}), (
        f"tick_direction contains invalid values: {unique_dirs}"
    )
    print(f"  tick_direction in {{-1, +1}}: PASS ({sorted(unique_dirs)})")

    # 3. Timestamp strictly monotonic
    ts = df.select(pl.col("timestamp")).to_series()
    assert ts.is_sorted(), "Timestamps are not sorted ascending"
    print("  Timestamp monotonic ascending: PASS")

    # 4. session_date not null
    null_sd = df.select(pl.col("session_date").is_null().sum()).item()
    assert null_sd == 0, f"session_date has {null_sd:,} nulls"
    print("  session_date not null: PASS")

    # 5. tick_return not null
    null_tr = df.select(pl.col("tick_return").is_null().sum()).item()
    assert null_tr == 0, f"tick_return has {null_tr:,} nulls"
    print("  tick_return not null: PASS")

    # Info: session_date range
    min_sd = df.select(pl.col("session_date").min()).item()
    max_sd = df.select(pl.col("session_date").max()).item()
    print(f"  session_date range: {min_sd} -> {max_sd}")

    print(f"{'='*60}\n")



# ====================================================================================== 5. Save Checkpoint & Stream Processing


def process_and_save_by_month(asset: str) -> None:
    """
    Process data month by month to avoid loading all 370M+ rows into RAM at once.
    """
    raw_path = MICRO_TICKS_DIR / f"{asset}_raw_ticks.parquet"
    
    if not raw_path.exists():
        raise FileNotFoundError(f"[Stage 1] Raw Parquet not found at {raw_path}.")

    # Get all unique months present in the raw data
    print(f"[Stage 1] Scanning available months in raw data...")
    lf = pl.scan_parquet(raw_path.as_posix())
    unique_months = (
        lf.select(pl.col("timestamp").dt.strftime("%Y-%m"))
        .unique()
        .collect()["timestamp"]
        .sort()
        .to_list()
    )

    output_dir = MICRO_TICKS_DIR / f"{asset}_ticks_enriched"
    output_dir.mkdir(parents=True, exist_ok=True)

    total_ticks_processed = 0

    for month_str in unique_months:
        t0 = time.time()
        print(f"\n[Stage 1] Processing month: {month_str}...")

        # 1. Filter the raw Parquet for this specific month
        lf_month = pl.scan_parquet(raw_path.as_posix()).filter(
            pl.col("timestamp").dt.strftime("%Y-%m") == month_str
        )

        # 2. Rename and compute features for this month ONLY
        lf_month = lf_month.rename({
            "bid": "bid_price",
            "ask": "ask_price",
        })
        
        lf_features = compute_tick_features(lf_month)
        
        # 3. Collect into RAM (this will now only be ~1-2M rows, very safe)
        df_month = lf_features.collect()

        # 4. Validate this month's data
        validate_ticks(df_month)

        # 5. Save to Parquet
        output_path = output_dir / f"{month_str}.parquet"
        df_month.write_parquet(output_path.as_posix(), compression="zstd")
        
        total_ticks_processed += len(df_month)
        print(f"  [Checkpoint] {month_str}: {len(df_month):,} ticks -> {output_path.name} ({time.time() - t0:.2f}s)")

    print(f"\n[Stage 1] All months saved! Total ticks processed: {total_ticks_processed:,}")


# ====================================================================================== 6. Main


def main() -> None:
    """Run Stage 1 for all configured assets."""
    total_start = time.time()

    for asset in ASSETS:
        print(f"\n{'#'*60}")
        print(f"# Stage 1 — {asset}")
        print(f"{'#'*60}")

        process_and_save_by_month(asset)

    print(f"\n{'#'*60}")
    print(f"# Stage 1 complete in {time.time() - total_start:.2f}s")
    print(f"{'#'*60}")


if __name__ == "__main__":
    main()