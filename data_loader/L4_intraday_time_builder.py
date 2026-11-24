


"""
Stage 2B - Intraday Time Bars

Groups enriched tick data into fixed intraday time bars (e.g., 5m, 1h),
aggregates microstructure features, and saves the results as monthly Parquet files.

Bars are anchored to the FX session open (17:00 ET) and grouped by `session_date`
and a time slot. The `session_date` label (computed in Stage 1) is preserved
as it is the only correct key for downstream daily aggregation.

Changes vs. the previous version:
  [FIX 1] Slot index is computed with integer microseconds (no float minutes, and no
          dependence on dt.second()/dt.microsecond() semantics).
  [ADD 2] `slot`: the bar's slot index within the session (0..287 for 5m). Needed for
          time-of-day activity profiles and for detecting missing bars.
  [ADD 3] `mid_open/high/low/close`: OHLC of the mid price (the micro-price OHLC is kept).
  [ADD 4] `gross_ofi` = sum(|raw_ofi|) over the bar's ticks. NOTE: `abs_ofi` is |sum(raw_ofi)|
          (absolute NET flow of the bar), not gross flow.
  [FIX 5] Validation: exact classification identity, OHLC consistency, slot range and
          uniqueness, spread/OBI/OFI inequalities.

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

BAR_SCHEMA: list[str] = [
    "bar_id",
    "start_time",
    "end_time",
    "session_date",
    "slot",                      # NEW
    "duration_seconds",
    "tick_count",
    "buy_ticks",
    "sell_ticks",
    "open",
    "high",
    "low",
    "close",
    "mid_open",                  # NEW
    "mid_high",                  # NEW
    "mid_low",                   # NEW
    "mid_close",                 # NEW
    "avg_spread",
    "min_spread",
    "max_spread",
    "std_spread",
    "avg_micro_price",
    "sum_raw_ofi",
    "abs_ofi",
    "gross_ofi",                 # NEW
    "avg_obi",
    "buy_volume",
    "sell_volume",
    "volume_delta",
    "total_notional_volume",
    "vwap",
    "intra_bar_var",
    "path_length",
    "px_change_count",
    "bid_px_change_count",
    "ask_px_change_count",
    "size_only_count",
    "dup_count",
    "depth_notional_mean",
    "bid_size_mean",
    "ask_size_mean",
    "abs_obi_mean",
    "max_gap_s",
]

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
    pl.col("mid_price").first().alias("mid_open"),
    pl.col("mid_price").max().alias("mid_high"),
    pl.col("mid_price").min().alias("mid_low"),
    pl.col("mid_price").last().alias("mid_close"),
    pl.col("spread").mean().alias("avg_spread"),
    pl.col("spread").min().alias("min_spread"),
    pl.col("spread").max().alias("max_spread"),
    pl.col("spread").std(ddof=0).alias("std_spread"),
    pl.col("micro_price").mean().alias("avg_micro_price"),
    pl.col("raw_ofi").sum().alias("sum_raw_ofi"),
    pl.col("raw_ofi").abs().sum().alias("gross_ofi"),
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
    pl.col("px_chg").sum().alias("px_change_count"),
    pl.col("bid_px_chg").sum().alias("bid_px_change_count"),
    pl.col("ask_px_chg").sum().alias("ask_px_change_count"),
    pl.col("size_only").sum().alias("size_only_count"),
    pl.col("dup_quote").sum().alias("dup_count"),
    pl.col("notional_volume").mean().alias("depth_notional_mean"),
    pl.col("bid_size").mean().alias("bid_size_mean"),
    pl.col("ask_size").mean().alias("ask_size_mean"),
    pl.col("abs_obi").mean().alias("abs_obi_mean"),
    pl.col("time_delta").max().alias("max_gap_s"),
]


def _timeframe_minutes(timeframe: str) -> int:
    if timeframe.endswith("m"):
        return int(timeframe[:-1])
    if timeframe.endswith("h"):
        return int(timeframe[:-1]) * 60
    raise ValueError(f"Unsupported intraday timeframe: {timeframe}")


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
            f"Run Stage 1 first."
        )
    return files


# =============================================================================
# 3. Time Bar Construction (Intraday only)
# =============================================================================

def _build_intraday_bars(lf: pl.LazyFrame, timeframe: str) -> pl.LazyFrame:
    """Build intraday bars anchored to the session open (SESSION_CUTOFF_HOUR ET)."""
    minutes = _timeframe_minutes(timeframe)
    bar_us = minutes * 60_000_000
    day_us = 24 * 3_600_000_000
    open_us = SESSION_CUTOFF_HOUR * 3_600_000_000

    # timestamp (no tz) -> UTC -> ET -> local (no tz)
    lf = lf.with_columns(
        pl.col("timestamp")
        .dt.replace_time_zone("UTC")
        .dt.convert_time_zone(SESSION_TZ)
        .dt.replace_time_zone(None)
        .alias("_ts_local")
    )

    # Integer microseconds since local midnight, then since the session open (mod 24h)
    lf = lf.with_columns(
        (pl.col("_ts_local") - pl.col("_ts_local").dt.truncate("1d"))
        .dt.total_microseconds()
        .alias("_us_of_day")
    )
    lf = lf.with_columns(
        (((pl.col("_us_of_day") - open_us + day_us) % day_us) // bar_us)
        .cast(pl.Int64)
        .alias("_slot_index")
    )

    bars = lf.group_by(["session_date", "_slot_index"]).agg(_BAR_AGGREGATIONS)
    bars = bars.rename({"_slot_index": "slot"})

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

    return bars.drop(["_vwap_num", "_rv_sq_sum"])


# =============================================================================
# 4. Validation
# =============================================================================

def validate_time_bars(df: pl.DataFrame, timeframe: str = TIME_BAR_TIMEFRAME) -> None:
    """Validate the constructed intraday time bars."""
    print(f"\n{'='*60}")
    print("STAGE 2B - TIME BAR VALIDATION (Intraday)")
    print(f"{'='*60}")
    print(f"  Total bars: {len(df):,}")
    eps = 1e-12

    # 1. No nulls
    null_counts = df.select([pl.col(c).is_null().sum().alias(c) for c in BAR_SCHEMA]).row(0, named=True)
    if sum(null_counts.values()) > 0:
        bad_cols = {k: v for k, v in null_counts.items() if v}
        raise AssertionError(f"Stage 2B: nulls in bar schema: {bad_cols}")
    print("  No nulls in bar schema: PASS")

    # 2. buy_ticks + sell_ticks == tick_count
    assert df.filter(pl.col("buy_ticks") + pl.col("sell_ticks") != pl.col("tick_count")).height == 0, \
        "buy_ticks + sell_ticks != tick_count"
    print("  buy_ticks + sell_ticks == tick_count: PASS")

    # 3. start_time <= end_time
    assert df.filter(pl.col("start_time") > pl.col("end_time")).height == 0, "start_time > end_time"
    print("  start_time <= end_time: PASS")

    # 4. intra_bar_var >= 0
    assert df.filter(pl.col("intra_bar_var") < 0).height == 0, "negative intra_bar_var"
    print("  intra_bar_var >= 0: PASS")

    # 5. tick_count >= 1
    assert df.filter(pl.col("tick_count") < 1).height == 0, "bars with tick_count < 1"
    print("  tick_count >= 1: PASS")

    # 6. bar_id strictly increasing
    bar_ids = df["bar_id"]
    assert bar_ids.is_sorted() and bar_ids.n_unique() == len(bar_ids), "bar_id not strictly increasing"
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

    # 8. observed span (first->last tick) is shorter than the bar length
    bar_seconds = _timeframe_minutes(timeframe) * 60
    assert df.filter(pl.col("duration_seconds") >= bar_seconds).height == 0, "duration_seconds >= bar length"
    print(f"  duration_seconds < {bar_seconds}: PASS")

    # 9. slot in range and unique within a session
    n_slots = 24 * 60 // _timeframe_minutes(timeframe)
    assert df.select(pl.col("slot").is_between(0, n_slots - 1).all()).item(), "slot out of range"
    assert df.select(pl.struct(["session_date", "slot"]).n_unique()).item() == len(df), \
        "duplicate (session_date, slot)"
    print(f"  slot in [0, {n_slots - 1}] and unique per session: PASS")

    # 10. exact update-classification identity (first tick of a session is unclassified)
    chk = df.with_columns(
        (pl.col("start_time") == pl.col("start_time").min().over("session_date"))
        .cast(pl.Int32).alias("_first_bar"),
        (pl.col("px_change_count") + pl.col("size_only_count") + pl.col("dup_count")).alias("_classified"),
    )
    bad = chk.filter((pl.col("tick_count") - pl.col("_classified")) != pl.col("_first_bar"))
    assert bad.height == 0, f"{bad.height} bars violate px_change + size_only + dup = tick_count"
    print("  count decomposition (exact): PASS")

    # 11. OHLC consistency (micro and mid)
    for o, h, l, c in (("open", "high", "low", "close"), ("mid_open", "mid_high", "mid_low", "mid_close")):
        bad = df.filter(
            (pl.col(h) < pl.max_horizontal(pl.col(o), pl.col(c)))
            | (pl.col(l) > pl.min_horizontal(pl.col(o), pl.col(c)))
        )
        assert bad.height == 0, f"{bad.height} bars with inconsistent {o}/{h}/{l}/{c}"
    print("  OHLC consistency (micro and mid): PASS")

    # 12. inequalities
    assert df.filter(
        (pl.col("min_spread") > pl.col("avg_spread") + eps) | (pl.col("avg_spread") > pl.col("max_spread") + eps)
    ).height == 0, "spread min/avg/max inconsistent"
    assert df.filter(pl.col("abs_obi_mean") + eps < pl.col("avg_obi").abs()).height == 0, "abs_obi_mean < |avg_obi|"
    assert df.filter(pl.col("gross_ofi") + 1e-6 < pl.col("abs_ofi")).height == 0, "gross_ofi < |net ofi|"
    assert df.filter(pl.col("bid_px_change_count") > pl.col("px_change_count")).height == 0, "bid changes > px changes"
    assert df.filter(pl.col("ask_px_change_count") > pl.col("px_change_count")).height == 0, "ask changes > px changes"
    print("  spread / OBI / OFI / flag inequalities: PASS")

    print(f"{'='*60}\n")


# =============================================================================
# 5. Save Checkpoint
# =============================================================================

def save_monthly_bars(df: pl.DataFrame, asset: str, timeframe: str, month_str: str) -> None:
    output_path = time_bars_path(asset, month_str, timeframe)
    df.write_parquet(output_path.as_posix(), compression="zstd")
    print(f"  [Time Bars {timeframe}] {month_str}: {len(df):,} bars -> {output_path.name}")


# =============================================================================
# 6. Main
# =============================================================================

def main() -> None:
    total_start = time.time()

    for asset in ASSETS:
        print(f"\n{'#'*60}")
        print(f"# Stage 2B - Time Bars ({TIME_BAR_TIMEFRAME}) - {asset}")
        print(f"{'#'*60}")

        files = list_enriched_files(asset)
        print(f"[Stage 2B] {len(files)} monthly tick files for {asset}")

        bar_id_offset = 0
        for f in files:
            month_str = f.stem

            t1 = time.time()
            lf = pl.scan_parquet(f.as_posix()).sort("timestamp", maintain_order=True)

            bars = _build_intraday_bars(lf, TIME_BAR_TIMEFRAME)
            bars = bars.sort(["session_date", "start_time"])
            bars = bars.with_row_index("bar_id", offset=bar_id_offset + 1)

            bars = bars.with_columns(
                pl.col("bar_id").cast(pl.Int64),
                pl.col("slot").cast(pl.Int16),
                pl.col("tick_count").cast(pl.Int32),
                pl.col("buy_ticks").cast(pl.Int32),
                pl.col("sell_ticks").cast(pl.Int32),
                pl.col("duration_seconds").cast(pl.Float64),
                pl.col("px_change_count").cast(pl.Int32),
                pl.col("bid_px_change_count").cast(pl.Int32),
                pl.col("ask_px_change_count").cast(pl.Int32),
                pl.col("size_only_count").cast(pl.Int32),
                pl.col("dup_count").cast(pl.Int32),
            )

            bars = bars.select(BAR_SCHEMA)

            df = bars.collect()
            print(f"[Stage 2B] {month_str}: built {len(df):,} bars in {time.time() - t1:.2f}s")
            if df.height == 0:
                continue

            bar_id_offset += df.height

            validate_time_bars(df)
            save_monthly_bars(df, asset, TIME_BAR_TIMEFRAME, month_str)
            del df, bars, lf

        print(f"[Stage 2B] {asset}: {bar_id_offset:,} bars total")

    print(f"\n{'#'*60}")
    print(f"# Stage 2B complete in {time.time() - total_start:.2f}s")
    print(f"{'#'*60}")


if __name__ == "__main__":
    main()