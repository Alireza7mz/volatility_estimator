
"""
Stage 2B — Intraday Time Bars

Groups enriched tick data into fixed intraday time bars (e.g., 5m, 1h),
aggregates microstructure features, and saves the results as monthly Parquet files.

Bars are anchored to the FX session open (17:00 ET) and grouped by `session_date`
and a time slot. The `session_date` label (computed in Stage 1) is preserved
as it is the only correct key for downstream daily aggregation.

Input:  MICRO_TICKS_DIR / "{asset}_ticks_enriched" / "YYYY-MM.parquet"
Output: RESAMPLED_DIR / "time_bars_{timeframe}" / "{asset}_time_bars_{timeframe}_YYYY-MM.parquet"

Usage:
    python -m data_loader.D2_time_builder
"""

from __future__ import annotations

import time
from pathlib import Path

import polars as pl

from config import (
    ASSETS,
    MICRO_TICKS_DIR,
    TIME_BAR_TIMEFRAME,
    SESSION_TZ,
    SESSION_CUTOFF_HOUR,
    time_bars_path,
)


# =============================================================================
# 1. Constants & Schema
# =============================================================================

# Bar schema: exactly 27 columns (no is_session_close)
BAR_SCHEMA: list[str] = [
    "bar_id",
    "start_time",
    "end_time",
    "session_date",
    "duration_seconds",
    "tick_count",
    "buy_ticks",
    "sell_ticks",
    "open",
    "high",
    "low",
    "close",
    "avg_spread",
    "min_spread",
    "max_spread",
    "std_spread",
    "avg_micro_price",
    "sum_raw_ofi",
    "abs_ofi",
    "avg_obi",
    "buy_volume",
    "sell_volume",
    "volume_delta",
    "total_notional_volume",
    "vwap",
    "intra_bar_var",
    "path_length",
]

# Shared aggregation rules
_BAR_AGGREGATIONS: list[pl.Expr] = [
    pl.col("timestamp").min().alias("start_time"),
    pl.col("timestamp").max().alias("end_time"),
    pl.col("timestamp").count().cast(pl.Int32).alias("tick_count"),
    (pl.col("tick_direction") == 1).sum().cast(pl.Int32).alias("buy_ticks"),
    (pl.col("tick_direction") == -1).sum().cast(pl.Int32).alias("sell_ticks"),
    pl.col("micro_price").first().alias("open"),
    pl.col("micro_price").max().alias("high"),
    pl.col("micro_price").min().alias("low"),
    pl.col("micro_price").last().alias("close"),
    pl.col("spread").mean().alias("avg_spread"),
    pl.col("spread").min().alias("min_spread"),
    pl.col("spread").max().alias("max_spread"),
    pl.col("spread").std(ddof=0).alias("std_spread"),
    pl.col("micro_price").mean().alias("avg_micro_price"),
    pl.col("raw_ofi").sum().alias("sum_raw_ofi"),
    pl.col("obi").mean().alias("avg_obi"),
    pl.when(pl.col("tick_direction") == 1)
    .then(pl.col("notional_volume"))
    .otherwise(0.0)
    .sum()
    .alias("buy_volume"),
    pl.when(pl.col("tick_direction") == -1)
    .then(pl.col("notional_volume"))
    .otherwise(0.0)
    .sum()
    .alias("sell_volume"),
    pl.col("notional_volume").sum().alias("total_notional_volume"),
    (pl.col("micro_price") * pl.col("notional_volume")).sum().alias("_vwap_num"),
    (pl.col("tick_return") ** 2).sum().alias("_rv_sq_sum"),   # sum of squared returns = RV
    pl.col("tick_return").abs().sum().alias("path_length"),
]


# =============================================================================
# 2. Data Loading
# =============================================================================

def list_enriched_files(asset: str) -> list[Path]:
    """Sorted monthly enriched tick files for the asset (one chunk each)."""
    enriched_dir = MICRO_TICKS_DIR / f"{asset}_ticks_enriched"
    files = sorted(enriched_dir.glob("*.parquet"))
    if not files:
        raise FileNotFoundError(
            f"[Stage 2B] No enriched tick files found at {enriched_dir}. "
            f"Run 01_tick_features.py first."
        )
    return files


# =============================================================================
# 3. Time Bar Construction (Intraday only)
# =============================================================================

def _build_intraday_bars(lf: pl.LazyFrame, timeframe: str) -> pl.LazyFrame:
    """
    Build intraday bars anchored to the session open (17:00 ET).
    """
    if timeframe.endswith("m"):
        minutes = int(timeframe[:-1])
    elif timeframe.endswith("h"):
        minutes = int(timeframe[:-1]) * 60
    else:
        raise ValueError(f"Unsupported intraday timeframe: {timeframe}")

    # timestamp (no tz) -> UTC -> ET -> local (no tz)
    lf = lf.with_columns(
        pl.col("timestamp")
        .dt.replace_time_zone("UTC")
        .dt.convert_time_zone(SESSION_TZ)
        .dt.replace_time_zone(None)
        .alias("_ts_local")
    )

    # Minutes since midnight (ET)
    lf = lf.with_columns(
        (
            pl.col("_ts_local").dt.hour().cast(pl.Int32) * 60
            + pl.col("_ts_local").dt.minute().cast(pl.Int32)
            + pl.col("_ts_local").dt.second() / 60.0
            + pl.col("_ts_local").dt.microsecond() / 1e6 / 60.0
        ).alias("_minutes_since_midnight")
    )

    # Minutes since session open (modulo 24h)
    lf = lf.with_columns(
        (
            pl.col("_minutes_since_midnight")
            - SESSION_CUTOFF_HOUR * 60
            + 24 * 60
        )
        .mod(24 * 60)
        .alias("_minutes_since_open")
    )

    # Slot index
    lf = lf.with_columns(
        (pl.col("_minutes_since_open") / minutes)
        .floor()
        .cast(pl.Int64)
        .alias("_slot_index")
    )

    # Group by (session_date, slot_index)
    bars = lf.group_by(["session_date", "_slot_index"]).agg(_BAR_AGGREGATIONS)
    bars = bars.drop("_slot_index")

    # Derived columns
    bars = bars.with_columns([
        (pl.col("end_time") - pl.col("start_time"))
        .dt.total_seconds()
        .alias("duration_seconds"),
        pl.col("sum_raw_ofi").abs().alias("abs_ofi"),
        (pl.col("buy_volume") - pl.col("sell_volume")).alias("volume_delta"),
        pl.when(pl.col("total_notional_volume") > 0)
        .then(pl.col("_vwap_num") / pl.col("total_notional_volume"))
        .otherwise(pl.col("close"))
        .alias("vwap"),
        pl.col("_rv_sq_sum").alias("intra_bar_var"),
        pl.when(pl.col("tick_count") == 1)
        .then(0.0)
        .otherwise(pl.col("std_spread").fill_null(0.0))
        .alias("std_spread"),
    ])

    # Drop intermediate columns
    bars = bars.drop(["_vwap_num", "_rv_sq_sum"])
    return bars


# =============================================================================
# 4. Validation
# =============================================================================

def validate_time_bars(df: pl.DataFrame) -> None:
    """Validate the constructed intraday time bars."""
    print(f"\n{'='*60}")
    print(f"STAGE 2B — TIME BAR VALIDATION (Intraday)")
    print(f"{'='*60}")
    print(f"  Total bars: {len(df):,}")

    # 1. No nulls
    null_exprs = [pl.col(c).is_null().sum().alias(c) for c in BAR_SCHEMA]
    null_counts = df.select(null_exprs).row(0, named=True)
    if sum(null_counts.values()) > 0:
        raise AssertionError(f"Stage 2B: nulls in bar schema")
    print("  No nulls in bar schema: PASS")

    # 2. buy_ticks + sell_ticks == tick_count
    bad = df.filter(pl.col("buy_ticks") + pl.col("sell_ticks") != pl.col("tick_count"))
    assert bad.height == 0, "buy_ticks + sell_ticks != tick_count"
    print("  buy_ticks + sell_ticks == tick_count: PASS")

    # 3. start_time <= end_time
    bad = df.filter(pl.col("start_time") > pl.col("end_time"))
    assert bad.height == 0, "start_time > end_time"
    print("  start_time <= end_time: PASS")

    # 4. intra_bar_var >= 0
    bad = df.filter(pl.col("intra_bar_var") < 0)
    assert bad.height == 0, "negative intra_bar_var"
    print("  intra_bar_var >= 0: PASS")

    # 5. tick_count >= 1
    bad = df.filter(pl.col("tick_count") < 1)
    assert bad.height == 0, f"{bad.height} bars have tick_count < 1"
    print("  tick_count >= 1: PASS")

    # 6. bar_id strictly increasing
    bar_ids = df.select(pl.col("bar_id")).to_series()
    assert bar_ids.is_sorted(), "bar_id is not sorted"
    assert bar_ids.n_unique() == len(bar_ids), "bar_id has duplicates"
    print("  bar_id strictly increasing: PASS")

    # 7. session_date matches ET session of end_time
    _end_et = pl.col("end_time").dt.replace_time_zone("UTC").dt.convert_time_zone(SESSION_TZ)
    bad = df.filter(
        pl.col("session_date")
        != pl.when(_end_et.dt.hour() >= SESSION_CUTOFF_HOUR)
        .then(_end_et.dt.date() + pl.duration(days=1))
        .otherwise(_end_et.dt.date())
    )
    assert bad.height == 0, f"{bad.height} bars have incorrect session_date"
    print("  session_date matches ET session of end_time: PASS")

    # 8. duration_seconds < 300 (a 5m bar cannot span 5 minutes or more)
    bad = df.filter(pl.col("duration_seconds") >= 300)
    assert bad.height == 0, f"{bad.height} bars have duration_seconds >= 300"
    print("  duration_seconds < 300: PASS")

    print(f"{'='*60}\n")


# =============================================================================
# 5. Save Checkpoint
# =============================================================================

def save_monthly_bars(df: pl.DataFrame, asset: str, timeframe: str, month_str: str) -> None:
    """Save one month's time bars as a single Parquet file."""
    output_path = time_bars_path(asset, month_str, timeframe)
    df.write_parquet(output_path.as_posix(), compression="zstd")
    print(f"  [Time Bars {timeframe}] {month_str}: {len(df):,} bars -> {output_path.name}")


# =============================================================================
# 6. Main
# =============================================================================

def main() -> None:
    """Run Stage 2B (Intraday only) for all configured assets."""
    total_start = time.time()

    for asset in ASSETS:
        print(f"\n{'#'*60}")
        print(f"# Stage 2B — Time Bars ({TIME_BAR_TIMEFRAME}) — {asset}")
        print(f"{'#'*60}")

        files = list_enriched_files(asset)
        print(f"[Stage 2B] {len(files)} monthly tick files for {asset}")

        bar_id_offset = 0
        for f in files:
            month_str = f.stem

            t1 = time.time()
            lf = pl.scan_parquet(f.as_posix()).sort("timestamp")
            
            # Build intraday bars directly
            bars = _build_intraday_bars(lf, TIME_BAR_TIMEFRAME)

            # Sort and assign global bar_id
            bars = bars.sort(["session_date", "start_time"])
            bars = bars.with_row_index("bar_id", offset=bar_id_offset + 1)

            # Cast types
            bars = bars.with_columns(
                pl.col("bar_id").cast(pl.Int64),
                pl.col("tick_count").cast(pl.Int32),
                pl.col("buy_ticks").cast(pl.Int32),
                pl.col("sell_ticks").cast(pl.Int32),
                pl.col("duration_seconds").cast(pl.Float64),
            )

            # Select final schema
            bars = bars.select(BAR_SCHEMA)

            df = bars.collect()
            print(f"[Stage 2B] {month_str}: built {len(df):,} bars in {time.time() - t1:.2f}s")
            if df.height == 0:
                continue
                
            bar_id_offset += df.height

            # Validate
            validate_time_bars(df)

            # Save
            save_monthly_bars(df, asset, TIME_BAR_TIMEFRAME, month_str)
            del df, bars, lf

        print(f"[Stage 2B] {asset}: {bar_id_offset:,} bars total")

    print(f"\n{'#'*60}")
    print(f"# Stage 2B complete in {time.time() - total_start:.2f}s")
    print(f"{'#'*60}")


if __name__ == "__main__":
    main()