





"""
Stage 2B — Time Bars (Dynamic Timeframe)

Loads enriched tick features from Stage 1, groups ticks into time bars
of the configured timeframe, aggregates the bar schema, validates,
and saves monthly Parquet files.

Supported timeframes:
    - Intraday (anchored to session open 17:00 ET): "15m", "30m", "1h", "4h"
    - Daily:  "1d"  (grouped by session_date)
    - Weekly: "1w"  (grouped by ISO week)

Input:  MICRO_TICKS_DIR / "{asset}_ticks_enriched" / "YYYY-MM.parquet"
Output: MATRICES_DIR / "time_bars_{timeframe}" / "{asset}_time_bars_{timeframe}_YYYY-MM.parquet"

All configuration is imported from config.py. No hardcoded paths.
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
    SESSION_TZINFO,
    time_bars_path,
)



# --------------------------------------------------------------------------------------------- 1. Constants & Schema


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
    "realized_volatility",
    "path_length",
]

# Shared aggregation rules (used by all timeframe variants)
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
    (pl.col("tick_return") ** 2).sum().alias("_rv_sq_sum"),
    pl.col("tick_return").abs().sum().alias("path_length"),
]




# --------------------------------------------------------------------------------------------- 2. Timeframe Helpers



def _parse_timeframe_to_minutes(timeframe: str) -> int:
    """
    Convert an intraday timeframe string to minutes.

    Examples:
        "15m" -> 15
        "30m" -> 30
        "1h"  -> 60
        "4h"  -> 240

    Args:
        timeframe: Timeframe string.

    Returns:
        Number of minutes.

    Raises:
        ValueError: If the timeframe is not supported.
    """
    if timeframe.endswith("m"):
        return int(timeframe[:-1])
    if timeframe.endswith("h"):
        return int(timeframe[:-1]) * 60
    raise ValueError(f"Unsupported intraday timeframe: {timeframe}")




# --------------------------------------------------------------------------------------------- 3. Data Loading




def load_enriched_ticks(asset: str) -> pl.LazyFrame:
    """
    Load all monthly enriched tick files for the given asset as a single LazyFrame.

    Files are located at:
        MICRO_TICKS_DIR / "{asset}_ticks_enriched" / "YYYY-MM.parquet"

    Args:
        asset: Asset symbol (e.g., "EURUSD").

    Returns:
        LazyFrame sorted by timestamp.

    Raises:
        FileNotFoundError: If no enriched tick files are found.
    """
    enriched_dir = MICRO_TICKS_DIR / f"{asset}_ticks_enriched"
    files = sorted(enriched_dir.glob("*.parquet"))

    if not files:
        raise FileNotFoundError(
            f"[Stage 2B] No enriched tick files found at {enriched_dir}. "
            f"Run 01_tick_features.py first."
        )

    print(f"[Stage 2B] Loading {len(files)} monthly tick files for {asset}...")

    file_list = [f.as_posix() for f in files]
    lf = pl.scan_parquet(file_list)
    lf = lf.sort("timestamp")

    return lf




# --------------------------------------------------------------------------------------------- 4. Time Bar Construction (Dispatch by Timeframe)



def _build_intraday_bars(lf: pl.LazyFrame, timeframe: str) -> pl.LazyFrame:
    """
    Build intraday bars anchored to the session open (17:00 ET).
    """
    minutes = _parse_timeframe_to_minutes(timeframe)

    # timestamp (no tz) -> UTC -> ET -> local (no tz)
    lf = lf.with_columns(
        pl.col("timestamp")
        .dt.replace_time_zone("UTC")
        .dt.convert_time_zone(SESSION_TZ)
        .dt.replace_time_zone(None)
        .alias("_ts_local")
    )

    # Minutes since midnight (ET) - cast to Int32 to avoid i8 overflow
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

    return bars



def _build_daily_bars(lf: pl.LazyFrame) -> pl.LazyFrame:
    """Build daily bars grouped by session_date."""
    return lf.group_by("session_date").agg(_BAR_AGGREGATIONS)




def _build_weekly_bars(lf: pl.LazyFrame) -> pl.LazyFrame:
    """
    Build weekly bars grouped by the FX trading week.

    The FX trading week runs from Sunday 17:00 ET (market open)
    to Friday 17:00 ET (market close). Since session_date is already
    anchored to 17:00 ET (built in Stage 1), we derive the week
    directly from session_date instead of the ISO calendar.

    Week label convention: the week is identified by its Sunday date.
    """
    # Polars weekday(): Monday=1, ..., Sunday=7
    # Map to offset from the most recent Sunday:
    #   Sunday    -> 0
    #   Monday    -> 1
    #   ...
    #   Saturday  -> 6
    lf = lf.with_columns(
        (pl.col("session_date").dt.weekday() % 7).alias("_days_since_sunday")
    )

    # week_start = session_date - days_since_sunday  →  always a Sunday
    lf = lf.with_columns(
        (pl.col("session_date") - pl.duration(days=pl.col("_days_since_sunday")))
        .alias("_week_start")
    )

    # Aggregate by week_start
    bars = lf.group_by("_week_start").agg(_BAR_AGGREGATIONS)

    # Cleanup
    bars = bars.drop("_week_start")

    return bars


def build_time_bars(lf: pl.LazyFrame, timeframe: str) -> pl.LazyFrame:
    """
    Group enriched ticks into time bars of the given timeframe.

    Args:
        lf: LazyFrame with enriched tick features.
        timeframe: One of "15m", "30m", "1h", "4h", "1d", "1w".

    Returns:
        LazyFrame with the bar schema (before derived columns).
    """
    if timeframe in ("15m", "30m", "1h", "4h"):
        bars = _build_intraday_bars(lf, timeframe)
    elif timeframe == "1d":
        bars = _build_daily_bars(lf)
    elif timeframe == "1w":
        bars = _build_weekly_bars(lf)
    else:
        raise ValueError(f"Unsupported timeframe: {timeframe}")

    # Derived columns (common to all timeframes)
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

    # Drop intermediate columns
    bars = bars.drop(["_vwap_num", "_rv_sq_sum"])

    return bars




# --------------------------------------------------------------------------------------------- 5. Validation


def validate_time_bars(df: pl.DataFrame, timeframe: str) -> None:
    """
    Validate the constructed time bars.

    Checks:
        1. No nulls in any schema column.
        2. buy_ticks + sell_ticks == tick_count.
        3. tick_count >= 1.
        4. bar_id strictly increasing.
        5. start_time <= end_time.
        6. session_date matches ET session of end_time (only for intraday & daily).
        7. session_date is not null.

    Args:
        df: Bar DataFrame.
        timeframe: The timeframe string (for info only).

    Raises:
        AssertionError: If any check fails.
    """
    print(f"\n{'='*60}")
    print(f"STAGE 2B — TIME BAR VALIDATION ({timeframe})")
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
        raise AssertionError(f"Stage 2B: {total_nulls:,} nulls in bar schema")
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

    # 6. session_date matches ET session of end_time (skip for weekly)
    if timeframe != "1w":
        df_check = df.with_columns(
            pl.col("end_time").dt.convert_time_zone(SESSION_TZ).dt.date().alias("_end_date"),
            pl.col("end_time").dt.convert_time_zone(SESSION_TZ).dt.hour().alias("_end_hour"),
        )
        df_check = df_check.with_columns(
            pl.when(pl.col("_end_hour") >= SESSION_CUTOFF_HOUR)
            .then(pl.col("_end_date") + pl.duration(days=1))
            .otherwise(pl.col("_end_date"))
            .alias("_expected_session")
        )
        bad = df_check.filter(pl.col("session_date") != pl.col("_expected_session"))
        assert bad.height == 0, (
            f"{bad.height} bars have incorrect session_date"
        )
        print("  session_date matches ET session of end_time: PASS")

    # 7. session_date not null (skip for weekly)
    if timeframe != "1w":
        null_sd = df.select(pl.col("session_date").is_null().sum()).item()
        assert null_sd == 0, f"session_date has {null_sd:,} nulls"
        print("  session_date not null: PASS")

    # Info (not a check)
    print(
        f"  Duration: min={df['duration_seconds'].min():.2f}s, "
        f"max={df['duration_seconds'].max():.2f}s, "
        f"mean={df['duration_seconds'].mean():.2f}s"
    )

    print(f"{'='*60}\n")


# --------------------------------------------------------------------------------------------- 6. Save Checkpoint


def save_monthly_bars(
    df: pl.DataFrame, asset: str, timeframe: str
) -> None:
    """
    Save time bars as monthly Parquet files.

    Output:
        MATRICES_DIR / "time_bars_{timeframe}" / "{asset}_time_bars_{timeframe}_YYYY-MM.parquet"

    Args:
        df: Bar DataFrame.
        asset: Asset symbol.
        timeframe: Timeframe string.
    """
    # For weekly bars, session_date may be missing or from start_time.
    # Use start_time's year-month for partitioning.
    if timeframe == "1w":
        df = df.with_columns(
            pl.col("start_time").dt.strftime("%Y-%m").alias("_year_month")
        )
    else:
        df = df.with_columns(
            pl.col("session_date").dt.strftime("%Y-%m").alias("_year_month")
        )

    total_written = 0
    for (month_str,), group in sorted(
        df.group_by(["_year_month"], maintain_order=True),
        key=lambda x: x[0][0],
    ):
        output_path = time_bars_path(asset, month_str, timeframe)
        group.drop("_year_month").write_parquet(
            output_path.as_posix(), compression="zstd"
        )
        total_written += len(group)
        print(
            f"  [Time Bars {timeframe}] {month_str}: "
            f"{len(group):,} bars -> {output_path.name}"
        )

    print(f"[Stage 2B] Saved {total_written:,} bars for {asset}")




# --------------------------------------------------------------------------------------------- 7. Main



def main() -> None:
    """Run Stage 2B for all configured assets."""
    total_start = time.time()

    for asset in ASSETS:
        print(f"\n{'#'*60}")
        print(f"# Stage 2B — Time Bars ({TIME_BAR_TIMEFRAME}) — {asset}")
        print(f"{'#'*60}")

        # Load
        t0 = time.time()
        lf = load_enriched_ticks(asset)
        print(f"[Stage 2B] Loaded enriched ticks in {time.time() - t0:.2f}s")

        # Build
        t1 = time.time()
        bars = build_time_bars(lf, TIME_BAR_TIMEFRAME)

        # Sort + assign bar_id
        if TIME_BAR_TIMEFRAME == "1w":
            bars = bars.sort("start_time")
        else:
            bars = bars.sort(["session_date", "start_time"])
        bars = bars.with_row_index("bar_id", offset=1)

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
        print(f"[Stage 2B] Built {len(df):,} bars in {time.time() - t1:.2f}s")

        # Validate
        t2 = time.time()
        validate_time_bars(df, TIME_BAR_TIMEFRAME)
        print(f"[Stage 2B] Validation completed in {time.time() - t2:.2f}s")

        # Save
        t3 = time.time()
        save_monthly_bars(df, asset, TIME_BAR_TIMEFRAME)
        print(f"[Stage 2B] Saved in {time.time() - t3:.2f}s")

    print(f"\n{'#'*60}")
    print(f"# Stage 2B complete in {time.time() - total_start:.2f}s")
    print(f"{'#'*60}")


if __name__ == "__main__":
    main()