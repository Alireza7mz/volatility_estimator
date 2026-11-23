



"""
Build Daily Bars from 5m Bars

Loads all 5m monthly files into memory, calculates 5m log-returns (session-aware),
aggregates to daily bars by `session_date`, and saves the result partitioned by month.

Key Features:
    - Loads all data at once to properly handle sessions that straddle month boundaries.
    - Sorts by `start_time` to ensure correct log-returns and OHLC logic.
    - Zeros out returns at session boundaries (overnight/weekend gaps excluded from RV).
    - Replaces tick-based `intra_bar_var` and `path_length` with 5m-based `rv_5m` and `path_length_5m`.
    - Adds 5m-based semivariances (`rv_pos_5m`, `rv_neg_5m`) and bipower variation (`bpv_5m`).
    - Includes a zero-notional guard for VWAP.
"""

from __future__ import annotations

import math
import time
from pathlib import Path

import polars as pl

from config import RESAMPLED_DIR


# =============================================================================
# Aggregation Rules (excluding tick-based rv/var and path_length)
# =============================================================================

_SUM_COLS = [
    "duration_seconds",
    "tick_count",
    "buy_ticks",
    "sell_ticks",
    "buy_volume",
    "sell_volume",
    "volume_delta",
    "total_notional_volume",
    "sum_raw_ofi",
    "abs_ofi",
    "rv_5m",
    "path_length_5m",
    "rv_pos_5m",
    "rv_neg_5m",
]

_INT_SUM_COLS = {
    "tick_count",
    "buy_ticks",
    "sell_ticks",
}


def build_daily_bars():
    bars_dir = RESAMPLED_DIR / "time_bars_5m"
    out_dir = RESAMPLED_DIR / "time_bars_1d"
    out_dir.mkdir(parents=True, exist_ok=True)

    files = sorted(bars_dir.glob("EURUSD_*.parquet"))
    if not files:
        raise FileNotFoundError(f"No 5m files found in {bars_dir}")

    print(f"Found {len(files)} monthly 5m files. Loading all into memory...")
    t0 = time.time()

    # -------------------------------------------------------------------------
    # 1. Load ALL 5m data at once and sort
    # -------------------------------------------------------------------------
    df5 = (
        pl.read_parquet([f.as_posix() for f in files])
        .sort("start_time", maintain_order=True)
    )

    # Ensure no duplicate timestamps (sanity check)
    if not df5["start_time"].is_unique().all():
        raise ValueError("Duplicate start_time found in 5m data!")

    print(f"Loaded {len(df5):,} 5m bars in {time.time() - t0:.2f}s. Computing returns...")

    # -------------------------------------------------------------------------
    # 2. Calculate 5m log returns and session-aware features
    # -------------------------------------------------------------------------
    df5 = df5.with_columns(
        (pl.col("close") / pl.col("close").shift(1)).log().alias("_ret_5m_raw"),
        # First bar of the entire dataset is treated as a new session
        (pl.col("session_date") != pl.col("session_date").shift(1))
        .fill_null(True)
        .alias("_is_new_session"),
    ).with_columns(
        # Zero out returns at session boundaries
        pl.when(pl.col("_is_new_session")).then(0.0).otherwise(pl.col("_ret_5m_raw")).alias("ret_5m"),
        pl.when(pl.col("_is_new_session")).then(0.0).otherwise(pl.col("_ret_5m_raw").pow(2)).alias("rv_5m"),
        pl.when(pl.col("_is_new_session")).then(0.0).otherwise(pl.col("_ret_5m_raw").abs()).alias("path_length_5m"),
    ).with_columns(
        # Semivariances from the session-zeroed return (rv_pos_5m + rv_neg_5m == rv_5m)
        pl.when(pl.col("ret_5m") > 0).then(pl.col("ret_5m").pow(2)).otherwise(0.0).alias("rv_pos_5m"),
        pl.when(pl.col("ret_5m") < 0).then(pl.col("ret_5m").pow(2)).otherwise(0.0).alias("rv_neg_5m"),
        # Adjacent absolute-return product for bipower variation.
        # Automatically 0 at session boundaries because ret_5m is 0 there.
        (pl.col("ret_5m").abs() * pl.col("ret_5m").abs().shift(1)).fill_null(0.0).alias("_bpv_term"),
    ).drop(["_ret_5m_raw", "_is_new_session"])

    # -------------------------------------------------------------------------
    # 3. Define aggregation expressions
    # -------------------------------------------------------------------------
    n = pl.col("tick_count").cast(pl.Float64)
    notional = pl.col("total_notional_volume")
    m = pl.col("avg_spread")
    s = pl.col("std_spread")

    # Pooled variance formula for std_spread
    pooled_var = (n * (s**2 + m**2)).sum() / n.sum() - ((n * m).sum() / n.sum()) ** 2

    aggs = [
        pl.col("start_time").min().alias("start_time"),
        pl.col("end_time").max().alias("end_time"),
        pl.len().cast(pl.Int32).alias("n_bars_5m"),

        # OHLC
        pl.col("open").first().alias("open"),
        pl.col("high").max().alias("high"),
        pl.col("low").min().alias("low"),
        pl.col("close").last().alias("close"),

        # Additive
        *[
            pl.col(c).cast(pl.Int64).sum().alias(c) if c in _INT_SUM_COLS else pl.col(c).sum().alias(c)
            for c in _SUM_COLS
        ],

        # Bipower variation: (pi/2) * sum of adjacent |r| products
        (pl.col("_bpv_term").sum() * (math.pi / 2)).alias("bpv_5m"),

        # Extremes
        pl.col("min_spread").min().alias("min_spread"),
        pl.col("max_spread").max().alias("max_spread"),

        # Tick-weighted means
        ((pl.col("avg_spread") * n).sum() / n.sum()).alias("avg_spread"),
        ((pl.col("avg_micro_price") * n).sum() / n.sum()).alias("avg_micro_price"),
        ((pl.col("avg_obi") * n).sum() / n.sum()).alias("avg_obi"),

        # Pooled std
        pooled_var.clip(lower_bound=0.0).sqrt().alias("std_spread"),

        # VWAP (with zero-notional guard)
        pl.when(notional.sum() > 0)
        .then((pl.col("vwap") * notional).sum() / notional.sum())
        .otherwise(pl.col("close").last())
        .alias("vwap"),
    ]

    # -------------------------------------------------------------------------
    # 4. Aggregate to daily globally
    # -------------------------------------------------------------------------
    print("Aggregating to daily bars...")
    daily = (
        df5.group_by("session_date", maintain_order=True)
        .agg(aggs)
        .sort("session_date")
    )

    # Enforce exact column order
    daily = daily.select([
        "session_date",
        "start_time",
        "end_time",
        "n_bars_5m",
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
        "rv_5m",
        "path_length_5m",
        "rv_pos_5m",
        "rv_neg_5m",
        "bpv_5m",
    ])

    # -------------------------------------------------------------------------
    # 5. Partition and save by month
    # -------------------------------------------------------------------------
    print("Saving partitioned files...")
    daily = daily.with_columns(pl.col("session_date").dt.strftime("%Y-%m").alias("_ym"))

    for (month_str,), g in daily.group_by("_ym", maintain_order=True):
        out_path = out_dir / f"EURUSD_time_bars_1d_{month_str}.parquet"
        g.drop("_ym").write_parquet(out_path.as_posix(), compression="zstd")
        print(f"  [{month_str}] Saved {len(g):,} daily bars -> {out_path.name}")

    print(f"\nDone in {time.time() - t0:.2f}s. Total daily bars: {len(daily):,}")


if __name__ == "__main__":
    total_t0 = time.time()
    build_daily_bars()
    print(f"\nAll tasks completed in {time.time() - total_t0:.2f}s")


