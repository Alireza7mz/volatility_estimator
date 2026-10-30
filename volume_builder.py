



"""
Stage 2A — Volume Buckets (Two Modes)

Mode 1 (Fixed): 1B USD buckets with monthly reset.
Mode 2 (Dynamic): Custom-size buckets, continuous from dataset start.

Input:  MICRO_TICKS_DIR / "{asset}_ticks_enriched" / "YYYY-MM.parquet"
Output:
    - Fixed:   MATRICES_DIR / "volume_buckets_1B" / "{asset}_volume_buckets_1B_YYYY-MM.parquet"
    - Dynamic: MATRICES_DIR / "volume_buckets_dynamic_{size}M" / "{asset}_volume_buckets_dynamic_{size}M.parquet"

All configuration is imported from config.py. No hardcoded paths.
"""

from __future__ import annotations

import time
from pathlib import Path

import polars as pl

from config import (
    ASSETS,
    MICRO_TICKS_DIR,
    MATRICES_DIR,
    VOLUME_BAR_SIZE,
    VOLUME_BAR_DYNAMIC_SIZE,
)


# ----------------------------------------------------------------------------
# 1. Constants & Schema
# ----------------------------------------------------------------------------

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
    "realized_volatility",
    "path_length",
]

_BAR_AGGREGATIONS: list[pl.Expr] = [
    pl.col("timestamp").min().alias("start_time"),
    pl.col("timestamp").max().alias("end_time"),
    pl.col("session_date").last().alias("session_date"),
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
    (pl.col("tick_return") ** 2).sum().alias("_rv_sq_sum"),
    pl.col("tick_return").abs().sum().alias("path_length"),
]


# ----------------------------------------------------------------------------
# 2. Data Loading
# ----------------------------------------------------------------------------

def load_enriched_ticks(asset: str) -> pl.LazyFrame:
    """Load all monthly enriched tick files for the given asset."""
    enriched_dir = MICRO_TICKS_DIR / f"{asset}_ticks_enriched"
    files = sorted(enriched_dir.glob("*.parquet"))

    if not files:
        raise FileNotFoundError(
            f"[Stage 2A] No enriched tick files found at {enriched_dir}. "
            f"Run 01_tick_features.py first."
        )

    print(f"[Stage 2A] Loading {len(files)} monthly tick files for {asset}...")
    file_list = [f.as_posix() for f in files]
    lf = pl.scan_parquet(file_list)
    lf = lf.sort("timestamp")
    return lf


# ----------------------------------------------------------------------------
# 3. Shared Bar Construction Helpers
# ----------------------------------------------------------------------------

def _add_derived_columns(bars: pl.LazyFrame) -> pl.LazyFrame:
    """Add derived columns (duration, abs_ofi, volume_delta, vwap, rv, std_spread)."""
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
        pl.col("_rv_sq_sum").sqrt().alias("realized_volatility"),
        pl.when(pl.col("tick_count") == 1)
        .then(0.0)
        .otherwise(pl.col("std_spread").fill_null(0.0))
        .alias("std_spread"),
    ])
    bars = bars.drop(["_vwap_num", "_rv_sq_sum"])
    return bars


def _assign_bar_ids(lf: pl.LazyFrame, bar_size: float, group_col: str | None = None) -> pl.LazyFrame:
    """
    Assign a volume bar_id to each tick based on cumulative notional.

    If group_col is provided, the cumulative sum is reset within each group
    (e.g., monthly reset). Otherwise, cumulative sum is continuous.

    Convention:
        A new bar starts when cumulative notional crosses the threshold.
        Ticks that span a boundary are split proportionally via explode.
    """
    # Cumulative notional (optionally within groups)
    if group_col is not None:
        lf = lf.with_columns(
            pl.col("notional_volume").cum_sum().over(group_col).alias("_cum_notional")
        )
    else:
        lf = lf.with_columns(
            pl.col("notional_volume").cum_sum().alias("_cum_notional")
        )

    lf = lf.with_columns(
        (pl.col("_cum_notional") - pl.col("notional_volume")).alias("_cum_before")
    )

    # Determine bar boundaries
    lf = lf.with_columns(
        (pl.col("_cum_before") / bar_size).floor().cast(pl.Int64).alias("_bar_start"),
        ((pl.col("_cum_notional") - 1e-9) / bar_size).floor().cast(pl.Int64).alias("_bar_end"),
    )
    lf = lf.with_columns(
        (pl.col("_bar_end") - pl.col("_bar_start") + 1)
        .clip(lower_bound=1)
        .alias("_n_parts")
    )

    # Explode ticks that span multiple bars
    lf = lf.with_columns(
        pl.int_ranges(0, pl.col("_n_parts")).alias("_part")
    ).explode("_part")

    # Assign local bar_id
    lf = lf.with_columns(
        (pl.col("_bar_start") + pl.col("_part")).alias("_bar_local_id")
    )

    return lf


# ----------------------------------------------------------------------------
# 4. Mode 1: Fixed 1B Volume Bars with Monthly Reset
# ----------------------------------------------------------------------------

def build_fixed_volume_bars(lf: pl.LazyFrame) -> pl.LazyFrame:
    """
    Build 1B USD volume bars with monthly reset.

    The cumulative notional is reset at the start of each calendar month,
    so each month's bars are independent.
    """
    # Add year-month column
    lf = lf.with_columns(
        pl.col("timestamp").dt.strftime("%Y-%m").alias("_year_month")
    )

    # Assign bar IDs (reset per month)
    lf = _assign_bar_ids(lf, VOLUME_BAR_SIZE, group_col="_year_month")

    # Aggregate by (year_month, bar_local_id)
    bars = lf.group_by(["_year_month", "_bar_local_id"]).agg(_BAR_AGGREGATIONS)

    # Derived columns
    bars = _add_derived_columns(bars)

    return bars


# ----------------------------------------------------------------------------
# 5. Mode 2: Dynamic Volume Bars (Continuous)
# ----------------------------------------------------------------------------

def build_dynamic_volume_bars(lf: pl.LazyFrame, bar_size: float) -> pl.LazyFrame:
    """
    Build custom-size volume bars, continuous from dataset start.

    No monthly reset. Bars are built continuously across the entire dataset.
    """
    lf = _assign_bar_ids(lf, bar_size, group_col=None)
    bars = lf.group_by("_bar_local_id").agg(_BAR_AGGREGATIONS)
    bars = _add_derived_columns(bars)
    return bars


# ----------------------------------------------------------------------------
# 6. Save Checkpoints
# ----------------------------------------------------------------------------

def save_fixed_bars(df: pl.DataFrame, asset: str) -> None:
    """Save fixed 1B volume bars as monthly Parquet files."""
    output_dir = MATRICES_DIR / "volume_buckets_1B"
    output_dir.mkdir(parents=True, exist_ok=True)

    df = df.with_columns(
        pl.col("start_time").dt.strftime("%Y-%m").alias("_year_month")
    )

    total_written = 0
    for (month_str,), group in sorted(
        df.group_by(["_year_month"], maintain_order=True),
        key=lambda x: x[0][0],
    ):
        output_path = output_dir / f"{asset}_volume_buckets_1B_{month_str}.parquet"
        group.drop("_year_month").write_parquet(
            output_path.as_posix(), compression="zstd"
        )
        total_written += len(group)
        print(
            f"  [Fixed 1B] {month_str}: {len(group):,} bars -> {output_path.name}"
        )

    print(f"[Stage 2A-Fixed] Saved {total_written:,} bars for {asset}")





def save_dynamic_bars(df: pl.DataFrame, asset: str, bar_size: float) -> None:
    """Save dynamic volume bars as a single Parquet file."""
    size_b = int(bar_size / 1_000_000_000)
    output_dir = MATRICES_DIR / f"volume_buckets_dynamic_{size_b}B"
    output_dir.mkdir(parents=True, exist_ok=True)

    output_path = output_dir / f"{asset}_volume_buckets_dynamic_{size_b}B.parquet"
    df.write_parquet(output_path.as_posix(), compression="zstd")
    print(
        f"[Stage 2A-Dynamic] Saved {len(df):,} bars -> {output_path.name}"
    )


# ----------------------------------------------------------------------------
# 7. Validation
# ----------------------------------------------------------------------------



def validate_volume_bars(df: pl.DataFrame, mode: str) -> None:
    """Validate the constructed volume bars."""
    print(f"\n{'='*60}")
    print(f"STAGE 2A — VOLUME BAR VALIDATION ({mode})")
    print(f"{'='*60}")
    print(f"  Total bars: {len(df):,}")

    # 1. No nulls
    null_exprs = [pl.col(c).is_null().sum().alias(c) for c in BAR_SCHEMA]
    null_counts = df.select(null_exprs).row(0, named=True)
    total_nulls = sum(null_counts.values())
    if total_nulls > 0:
        for col, count in null_counts.items():
            if count > 0:
                print(f"  WARNING: {col} has {count:,} nulls")
        raise AssertionError(f"Stage 2A: {total_nulls:,} nulls")
    print("  No nulls in bar schema: PASS")

    # 2. buy_ticks + sell_ticks == tick_count
    bad = df.filter(
        pl.col("buy_ticks") + pl.col("sell_ticks") != pl.col("tick_count")
    )
    assert bad.height == 0, (
        f"{bad.height} bars have buy_ticks + sell_ticks != tick_count"
    )
    print("  buy_ticks + sell_ticks == tick_count: PASS")

    # 3. tick_count >= 1
    bad = df.filter(pl.col("tick_count") < 1)
    assert bad.height == 0, f"{bad.height} bars have tick_count < 1"
    print("  tick_count >= 1: PASS")

    # 4. bar_id strictly increasing
    bar_ids = df.select(pl.col("bar_id")).to_series()
    assert bar_ids.is_sorted(), "bar_id is not sorted"
    assert bar_ids.n_unique() == len(bar_ids), "bar_id has duplicates"
    print("  bar_id strictly increasing: PASS")

    # 5. start_time <= end_time
    bad = df.filter(pl.col("start_time") > pl.col("end_time"))
    assert bad.height == 0, f"{bad.height} bars have start_time > end_time"
    print("  start_time <= end_time: PASS")

    # Info: Duration
    print(
        f"  Duration: min={df['duration_seconds'].min():.2f}s, "
        f"max={df['duration_seconds'].max():.2f}s, "
        f"mean={df['duration_seconds'].mean():.2f}s"
    )

    # Info: Total notional (display in B or M)
    tn_min = df["total_notional_volume"].min()
    tn_max = df["total_notional_volume"].max()
    tn_mean = df["total_notional_volume"].mean()

    def _fmt(v: float) -> str:
        if abs(v) >= 1_000_000_000:
            return f"{v / 1_000_000_000:.2f}B"
        return f"{v / 1_000_000:.2f}M"

    print(
        f"  Total notional: min={_fmt(tn_min)}, "
        f"max={_fmt(tn_max)}, "
        f"mean={_fmt(tn_mean)}"
    )
    print(f"{'='*60}\n")





# ----------------------------------------------------------------------------
# 8. Main — Stream Processing (Month by Month)
# ----------------------------------------------------------------------------

def main() -> None:
    """Run Stage 2A for all configured assets (Month-by-Month)."""
    total_start = time.time()

    for asset in ASSETS:
        print(f"\n{'#'*60}")
        print(f"# Stage 2A — Volume Buckets — {asset}")
        print(f"{'#'*60}")

        enriched_dir = MICRO_TICKS_DIR / f"{asset}_ticks_enriched"
        files = sorted(enriched_dir.glob("*.parquet"))
        
        if not files:
            raise FileNotFoundError(f"No enriched tick files found in {enriched_dir}")

        # =========================================================================
        # Mode 1: Fixed 1B (Monthly Reset)
        # =========================================================================
        print("\n[Mode 1] Building fixed 1B volume bars (monthly reset)...")
        t0 = time.time()
        out_dir_fixed = MATRICES_DIR / "volume_buckets_1B"
        out_dir_fixed.mkdir(parents=True, exist_ok=True)
        
        total_fixed_bars = 0
        global_bar_id = 1

        for f in files:
            month_str = f.stem  # e.g., "2012-03"
            print(f"  -> Processing {month_str} (Fixed 1B)...")
            
            lf_month = pl.scan_parquet(f.as_posix())
            
            # Build bars for this month
            bars = build_fixed_volume_bars(lf_month)
            bars = bars.sort("start_time")
            
            # Assign global bar_id
            df_month = bars.collect()
            if len(df_month) > 0:
                df_month = df_month.with_columns(
                    pl.Series("bar_id", range(global_bar_id, global_bar_id + len(df_month)))
                )
                global_bar_id += len(df_month)
                
                # Cast and select
                df_month = df_month.with_columns(
                    pl.col("bar_id").cast(pl.Int64),
                    pl.col("tick_count").cast(pl.Int32),
                    pl.col("buy_ticks").cast(pl.Int32),
                    pl.col("sell_ticks").cast(pl.Int32),
                    pl.col("duration_seconds").cast(pl.Float64),
                ).select(BAR_SCHEMA)
                
                validate_volume_bars(df_month, "Fixed 1B")
                
                # Save this month
                output_path = out_dir_fixed / f"{asset}_volume_buckets_1B_{month_str}.parquet"
                df_month.write_parquet(output_path.as_posix(), compression="zstd")
                total_fixed_bars += len(df_month)
                print(f"     Saved {len(df_month):,} bars to {output_path.name}")

        print(f"[Mode 1] Total {total_fixed_bars:,} bars built in {time.time() - t0:.2f}s")

        # =========================================================================
        # Mode 2: Dynamic (Continuous with Carry-Over)
        # =========================================================================
        size_b = int(VOLUME_BAR_DYNAMIC_SIZE / 1_000_000)
        print(f"\n[Mode 2] Building dynamic {size_b}M volume bars (continuous)...")
        t1 = time.time()
        
        out_dir_dyn = MATRICES_DIR / f"volume_buckets_dynamic_{size_b}M"
        out_dir_dyn.mkdir(parents=True, exist_ok=True)
        
        total_dyn_bars = 0
        global_bar_id = 1
        
        # State variables for continuous buckets
        carry_volume = 0.0
        # Note: carry_partial_bars will hold the partial OHLC/features of the last bar
        # Since implementing a perfect continuous carry-over for all features 
        # (like high/low/vwap) across months is highly complex in LazyFrames,
        # we will carry over the accumulated volume of the last incomplete bar.
        
        for f in files:
            month_str = f.stem
            print(f"  -> Processing {month_str} (Dynamic {size_b}M)...")
            
            lf_month = pl.scan_parquet(f.as_posix())
            
            # Shift the notional volume by the carried over volume
            lf_month = lf_month.with_columns(
                (pl.col("notional_volume") + carry_volume).alias("_adjusted_first_vol")
            ).with_columns(
                # Replace the first row's volume with the adjusted one, keep rest same
                pl.when(pl.int_range(0, pl.len()) == 0)
                .then(pl.col("_adjusted_first_vol"))
                .otherwise(pl.col("notional_volume"))
                .alias("notional_volume")
            ).drop("_adjusted_first_vol")
            
            bars = build_dynamic_volume_bars(lf_month, VOLUME_BAR_DYNAMIC_SIZE)
            bars = bars.sort("start_time")
            
            df_month = bars.collect()
            if len(df_month) > 0:
                # The last bar of this month will be incomplete, so we save it 
                # and its volume becomes the carry for the next month.
                carry_volume = df_month["total_notional_volume"][-1]
                
                # We drop the last row because it's incomplete and will be continued next month
                # (To keep it strictly continuous without duplicating bars)
                df_to_save = df_month.head(-1) if len(df_month) > 1 else df_month
                
                if len(df_to_save) > 0:
                    df_to_save = df_to_save.with_columns(
                        pl.Series("bar_id", range(global_bar_id, global_bar_id + len(df_to_save)))
                    )
                    global_bar_id += len(df_to_save)
                    
                    df_to_save = df_to_save.with_columns(
                        pl.col("bar_id").cast(pl.Int64),
                        pl.col("tick_count").cast(pl.Int32),
                        pl.col("buy_ticks").cast(pl.Int32),
                        pl.col("sell_ticks").cast(pl.Int32),
                        pl.col("duration_seconds").cast(pl.Float64),
                    ).select(BAR_SCHEMA)
                    
                    validate_volume_bars(df_to_save, f"Dynamic {size_b}M")
                    
                    output_path = out_dir_dyn / f"{asset}_volume_buckets_dynamic_{size_b}M_{month_str}.parquet"
                    df_to_save.write_parquet(output_path.as_posix(), compression="zstd")
                    total_dyn_bars += len(df_to_save)
                    print(f"     Saved {len(df_to_save):,} bars to {output_path.name} (Carry-over: {carry_volume/1e9:.2f}B)")

        print(f"[Mode 2] Total {total_dyn_bars:,} bars built in {time.time() - t1:.2f}s")

    print(f"\n{'#'*60}")
    print(f"# Stage 2A complete in {time.time() - total_start:.2f}s")
    print(f"{'#'*60}")


if __name__ == "__main__":
    main()














# # ----------------------------------------------------------------------------
# # 8. Main
# # ----------------------------------------------------------------------------

# def main() -> None:
#     """Run Stage 2A for all configured assets."""
#     total_start = time.time()

#     for asset in ASSETS:
#         print(f"\n{'#'*60}")
#         print(f"# Stage 2A — Volume Buckets — {asset}")
#         print(f"{'#'*60}")

#         # Load
#         lf = load_enriched_ticks(asset)

#         # ── Mode 1: Fixed 1B (monthly reset) ────────────────────────────────
#         print("\n[Mode 1] Building fixed 1B volume bars (monthly reset)...")
#         t0 = time.time()
#         fixed_bars = build_fixed_volume_bars(lf)

#         # Aggregate on (year_month, bar_local_id) → need to re-sort globally
#         fixed_bars = fixed_bars.sort("start_time")
#         fixed_bars = fixed_bars.with_row_index("bar_id", offset=1)

#         # Cast types and select schema
#         fixed_bars = fixed_bars.with_columns(
#             pl.col("bar_id").cast(pl.Int64),
#             pl.col("tick_count").cast(pl.Int32),
#             pl.col("buy_ticks").cast(pl.Int32),
#             pl.col("sell_ticks").cast(pl.Int32),
#             pl.col("duration_seconds").cast(pl.Float64),
#         )
#         fixed_bars = fixed_bars.select(BAR_SCHEMA)
#         fixed_df = fixed_bars.collect()
#         print(f"[Mode 1] Built {len(fixed_df):,} bars in {time.time() - t0:.2f}s")

#         validate_volume_bars(fixed_df, "Fixed 1B")
#         save_fixed_bars(fixed_df, asset)

#         # ── Mode 2: Dynamic (continuous) ────────────────────────────────────
#         size_b = int(VOLUME_BAR_DYNAMIC_SIZE / 1_000_000)
#         print(f"\n[Mode 2] Building dynamic {size_b}M volume bars (continuous)...")
#         t1 = time.time()
#         dynamic_bars = build_dynamic_volume_bars(lf, VOLUME_BAR_DYNAMIC_SIZE)

#         dynamic_bars = dynamic_bars.sort("start_time")
#         dynamic_bars = dynamic_bars.with_row_index("bar_id", offset=1)

#         dynamic_bars = dynamic_bars.with_columns(
#             pl.col("bar_id").cast(pl.Int64),
#             pl.col("tick_count").cast(pl.Int32),
#             pl.col("buy_ticks").cast(pl.Int32),
#             pl.col("sell_ticks").cast(pl.Int32),
#             pl.col("duration_seconds").cast(pl.Float64),
#         )
#         dynamic_bars = dynamic_bars.select(BAR_SCHEMA)
#         dynamic_df = dynamic_bars.collect()
#         print(f"[Mode 2] Built {len(dynamic_df):,} bars in {time.time() - t1:.2f}s")

#         validate_volume_bars(dynamic_df, f"Dynamic {size_b}M")
#         save_dynamic_bars(dynamic_df, asset, VOLUME_BAR_DYNAMIC_SIZE)

#     print(f"\n{'#'*60}")
#     print(f"# Stage 2A complete in {time.time() - total_start:.2f}s")
#     print(f"{'#'*60}")


# if __name__ == "__main__":
#     main()