


"""
Build Daily Bars from 5m Bars

Loads all 5m monthly files, computes session-aware 5m log-returns, aggregates to one row
per `session_date`, validates, and saves the result partitioned by month.

What this script produces (the "ingredient" daily table):
    1. OHLC, tick-weighted spread / depth / OBI means, pooled spread std, VWAP.
    2. Realized-variance family from 5m returns: rv_5m, rv_pos_5m, rv_neg_5m, bpv_5m,
       path_length_5m   (price = micro-price close; the original definition)
       and the same family on the MID price (mid_*), so the target price series can be
       chosen with data.
    3. Tick-level noise ingredients: rv_tick, path_tick (sums of the tick-level squared /
       absolute micro-price returns) -> rv_tick_ratio = rv_tick / rv_5m.
    4. Update decomposition: counts and shares (price change / size only / duplicate).
    5. Order-flow magnitude: gross_ofi, ofi_one_sidedness (|net| / gross), abs_ofi (sum of
       bar-level |net|) and ofi_bar_consistency.
    6. Activity ingredients that the feature builder needs from the 5m grid:
       ticks and RV by session (Asia / London / NY), ticks in the last 1h / 3h / 6h,
       top-3 tick share, tick entropy, RV concentration, number of quote-drought bars.
    7. Session coverage / data-quality flags: first_slot, last_slot, missing_slots,
       is_partial.

Changes vs. the previous version:
    [FIX 1] The first bar of a session now carries its in-session move, log(close/open),
            instead of 0. Overnight / weekend gaps are still excluded. Consequence:
            sum(ret_5m) == log(day close / day open) exactly (this is validated), and BPV
            no longer loses the first pair of each session.
    [FIX 2] ofi_one_sidedness uses GROSS tick-level OFI (Stage 2B `gross_ofi`).
    [FIX 3] `duration_seconds` is the session span (end - start), not a sum of per-bar spans.
    [FIX 4] Update shares divide by (tick_count - 1): the first tick of a session cannot be
            classified, so the three shares now sum to exactly 1.
    [FIX 5] Bars are sorted by (session_date, slot) and uniqueness is checked.
    [ADD]   Mid-price RV family, noise ingredients, activity ingredients, coverage flags,
            and a full validation block.
"""

from __future__ import annotations

import math
import time

import polars as pl

from config import RESAMPLED_DIR


# =============================================================================
# Constants (5-minute bars anchored at 17:00 ET -> 288 slots per session)
# =============================================================================

SLOTS_PER_DAY = 288
ASIA = (0, 119)        # 17:00 - 03:00 ET
LONDON = (120, 179)    # 03:00 - 08:00 ET
NY = (180, 287)        # 08:00 - 17:00 ET
LAST_1H, LAST_3H, LAST_6H = 276, 252, 216   # first slot of the last 1h / 3h / 6h

GAP_SECONDS = 60                 # a bar with an internal quote gap above this is a "drought" bar
PARTIAL_START_TOL = 3            # session counts as partial if first quote is later than slot 3
PARTIAL_END_TOL = 3              # ... or the last quote is earlier than slot 287 - 3

# price families: (prefix, open column, close column)
FAMILIES = [("", "open", "close"), ("mid_", "mid_open", "mid_close")]

_SUM_COLS = [
    "tick_count", "buy_ticks", "sell_ticks",
    "buy_volume", "sell_volume", "volume_delta", "total_notional_volume",
    "sum_raw_ofi", "abs_ofi", "gross_ofi",
    "px_change_count", "bid_px_change_count", "ask_px_change_count",
    "size_only_count", "dup_count",
]
_INT_SUM_COLS = {
    "tick_count", "buy_ticks", "sell_ticks",
    "px_change_count", "bid_px_change_count", "ask_px_change_count",
    "size_only_count", "dup_count",
}


# =============================================================================
# Realized-variance family
# =============================================================================

def _add_rv_family(df: pl.DataFrame, prefix: str, open_col: str, close_col: str) -> pl.DataFrame:
    """
    Per-bar 5m return contributions for one price series.

    ret = log(close / previous close) inside a session;
    ret = log(close / open)           for the first bar of a session (overnight gap excluded).
    """
    ret_name = f"_{prefix}ret"
    df = df.with_columns(
        pl.when(pl.col("_is_new_session"))
        .then((pl.col(close_col) / pl.col(open_col)).log())
        .otherwise((pl.col(close_col) / pl.col(close_col).shift(1)).log())
        .alias(ret_name)
    )
    r = pl.col(ret_name)
    return df.with_columns(
        r.pow(2).alias(f"{prefix}rv_5m"),
        r.abs().alias(f"{prefix}path_length_5m"),
        pl.when(r > 0).then(r.pow(2)).otherwise(0.0).alias(f"{prefix}rv_pos_5m"),
        pl.when(r < 0).then(r.pow(2)).otherwise(0.0).alias(f"{prefix}rv_neg_5m"),
        pl.when(pl.col("_is_new_session"))
        .then(0.0)
        .otherwise(r.abs() * r.abs().shift(1))
        .alias(f"_{prefix}bpv_term"),
    )


# =============================================================================
# Validation
# =============================================================================

def validate_daily(d: pl.DataFrame) -> None:
    print(f"\n{'='*60}\nDAILY BAR VALIDATION\n{'='*60}")
    print(f"  Sessions: {len(d):,}")

    assert d["session_date"].is_sorted() and d["session_date"].is_unique().all(), "session_date not unique/sorted"
    print("  session_date unique and sorted: PASS")

    assert d.filter((pl.col("n_bars_5m") < 1) | (pl.col("n_bars_5m") > SLOTS_PER_DAY)).height == 0, "n_bars_5m out of range"
    print("  n_bars_5m in [1, 288]: PASS")

    # telescoping identity: sum of 5m returns == log(close/open), per price family
    for prefix, o, c in FAMILIES:
        if f"{prefix}rv_5m" not in d.columns:
            continue
        err = d.select((pl.col(f"_{prefix}ret_sum") - (pl.col(c) / pl.col(o)).log()).abs().max()).item()
        assert err < 1e-9, f"sum of {prefix}5m returns != log(close/open), max err {err}"
        pos_neg = d.select((pl.col(f"{prefix}rv_pos_5m") + pl.col(f"{prefix}rv_neg_5m") - pl.col(f"{prefix}rv_5m")).abs().max()).item()
        assert pos_neg < 1e-12, f"{prefix}rv_pos + rv_neg != rv ({pos_neg})"
        assert d.filter(pl.col(f"{prefix}bpv_5m") < 0).height == 0, f"negative {prefix}bpv_5m"
        share = d.select((pl.col(f"{prefix}bpv_5m") > pl.col(f"{prefix}rv_5m")).mean()).item()
        print(f"  [{prefix or 'micro_'}] return identity and RV = RS+ + RS-: PASS | share of days BPV > RV: {share:.1%}")

    # update classification: exactly one unclassified tick per session
    cls = d.select((pl.col("tick_count") - pl.col("px_change_count") - pl.col("size_only_count") - pl.col("dup_count")).alias("u"))
    assert cls["u"].unique().to_list() == [1], f"classification identity violated: {cls['u'].unique().to_list()}"
    print("  px_change + size_only + dup == tick_count - 1: PASS")

    sh = d.select((pl.col("px_change_share") + pl.col("size_only_share") + pl.col("dup_share") - 1).abs().max()).item()
    assert sh < 1e-9, "update shares do not sum to 1"
    print("  update shares sum to 1: PASS")

    assert d.filter(
        (pl.col("high") < pl.max_horizontal("open", "close")) | (pl.col("low") > pl.min_horizontal("open", "close"))
    ).height == 0, "OHLC inconsistent"
    assert d.filter((pl.col("min_spread") > pl.col("avg_spread") + 1e-12) | (pl.col("avg_spread") > pl.col("max_spread") + 1e-12)).height == 0, \
        "spread min/avg/max inconsistent"
    assert d.select(pl.col("ofi_one_sidedness").is_between(0, 1 + 1e-9).all()).item(), "ofi_one_sidedness out of [0,1]"
    assert d.filter(pl.col("gross_ofi") + 1e-6 < pl.col("sum_raw_ofi").abs()).height == 0, "gross_ofi < |net ofi|"
    assert d.select(pl.col("ticks_asia") + pl.col("ticks_london") + pl.col("ticks_ny")).to_series().equals(d["tick_count"]), \
        "session tick sums != tick_count"
    print("  OHLC / spread / OFI / session-sum consistency: PASS")

    n_part = d.filter(pl.col("is_partial")).height
    n_gap = d.filter(pl.col("missing_slots") > 0).height
    print(f"  partial sessions: {n_part} | sessions with missing slots inside the span: {n_gap}")
    print(f"  n_bars_5m quantiles: {d['n_bars_5m'].quantile(0.01)}, {d['n_bars_5m'].median()}, {d['n_bars_5m'].max()}")
    print(f"  days with rv_5m == 0: {d.filter(pl.col('rv_5m') == 0).height}")
    print(f"{'='*60}\n")


# =============================================================================
# Build
# =============================================================================

def build_daily_bars():
    bars_dir = RESAMPLED_DIR / "time_bars_5m"
    out_dir = RESAMPLED_DIR / "time_bars_1d"
    out_dir.mkdir(parents=True, exist_ok=True)

    files = sorted(bars_dir.glob("EURUSD_*.parquet"))
    if not files:
        raise FileNotFoundError(f"No 5m files found in {bars_dir}")

    print(f"Found {len(files)} monthly 5m files. Loading all into memory...")
    t0 = time.time()

    # 1. Load all 5m bars, sort by (session_date, slot)
    df5 = pl.read_parquet([f.as_posix() for f in files]).sort(["session_date", "slot"], maintain_order=True)

    assert df5.select(pl.struct(["session_date", "slot"]).is_unique().all()).item(), "duplicate (session_date, slot)!"
    assert df5["start_time"].is_sorted(), "start_time not increasing when sorted by (session_date, slot)"
    print(f"Loaded {len(df5):,} 5m bars in {time.time() - t0:.2f}s. Computing returns...")

    # 2. Session-aware returns for each price family
    df5 = df5.with_columns(
        (pl.col("session_date") != pl.col("session_date").shift(1)).fill_null(True).alias("_is_new_session")
    )
    families = [f for f in FAMILIES if f[2] in df5.columns]
    if len(families) < len(FAMILIES):
        print("  NOTE: mid_* columns not found in 5m bars -> mid-price RV family skipped (re-run Stage 2B).")
    for prefix, o, c in families:
        df5 = _add_rv_family(df5, prefix, o, c)

    # 3. Aggregation expressions
    n = pl.col("tick_count").cast(pl.Float64)
    nsum = n.sum()
    notional = pl.col("total_notional_volume")
    m = pl.col("avg_spread")
    s = pl.col("std_spread")
    slot = pl.col("slot")
    tc = pl.col("tick_count").cast(pl.Int64)
    pooled_var = (n * (s ** 2 + m ** 2)).sum() / nsum - ((n * m).sum() / nsum) ** 2
    p = n / nsum

    def ticks_where(cond: pl.Expr) -> pl.Expr:
        return pl.when(cond).then(tc).otherwise(0).sum()

    aggs = [
        pl.col("start_time").min().alias("start_time"),
        pl.col("end_time").max().alias("end_time"),
        pl.len().cast(pl.Int32).alias("n_bars_5m"),
        slot.min().cast(pl.Int32).alias("first_slot"),
        slot.max().cast(pl.Int32).alias("last_slot"),

        # OHLC (micro price) and mid OHLC
        pl.col("open").first().alias("open"),
        pl.col("high").max().alias("high"),
        pl.col("low").min().alias("low"),
        pl.col("close").last().alias("close"),
        *([
            pl.col("mid_open").first().alias("mid_open"),
            pl.col("mid_high").max().alias("mid_high"),
            pl.col("mid_low").min().alias("mid_low"),
            pl.col("mid_close").last().alias("mid_close"),
        ] if "mid_close" in df5.columns else []),

        # Additive columns
        *[
            pl.col(c).cast(pl.Int64).sum().alias(c) if c in _INT_SUM_COLS else pl.col(c).sum().alias(c)
            for c in _SUM_COLS
        ],

        # Tick-level noise ingredients (Stage 2B: intra_bar_var, path_length)
        pl.col("intra_bar_var").sum().alias("rv_tick"),
        pl.col("path_length").sum().alias("path_tick"),

        # RV families
        *[
            pl.col(f"{pf}{name}").sum().alias(f"{pf}{name}")
            for pf, _, _ in families
            for name in ("rv_5m", "path_length_5m", "rv_pos_5m", "rv_neg_5m")
        ],
        *[(pl.col(f"_{pf}bpv_term").sum() * (math.pi / 2)).alias(f"{pf}bpv_5m") for pf, _, _ in families],
        *[pl.col(f"_{pf}ret").sum().alias(f"_{pf}ret_sum") for pf, _, _ in families],   # internal, for validation

        # Spread extremes and gaps
        pl.col("min_spread").min().alias("min_spread"),
        pl.col("max_spread").max().alias("max_spread"),
        pl.col("max_gap_s").max().alias("max_gap_s"),
        (pl.col("max_gap_s") > GAP_SECONDS).sum().cast(pl.Int32).alias("n_gap_bars"),

        # Tick-weighted means
        ((pl.col("avg_spread") * n).sum() / nsum).alias("avg_spread"),
        ((pl.col("avg_micro_price") * n).sum() / nsum).alias("avg_micro_price"),
        ((pl.col("avg_obi") * n).sum() / nsum).alias("avg_obi"),
        ((pl.col("depth_notional_mean") * n).sum() / nsum).alias("depth_w"),
        ((pl.col("bid_size_mean") * n).sum() / nsum).alias("bid_size_w"),
        ((pl.col("ask_size_mean") * n).sum() / nsum).alias("ask_size_w"),
        ((pl.col("abs_obi_mean") * n).sum() / nsum).alias("abs_obi_w"),
        pooled_var.clip(lower_bound=0.0).sqrt().alias("std_spread"),

        pl.when(notional.sum() > 0)
        .then((pl.col("vwap") * notional).sum() / notional.sum())
        .otherwise(pl.col("close").last())
        .alias("vwap"),

        # Activity ingredients
        ticks_where(slot.is_between(*ASIA)).alias("ticks_asia"),
        ticks_where(slot.is_between(*LONDON)).alias("ticks_london"),
        ticks_where(slot.is_between(*NY)).alias("ticks_ny"),
        ticks_where(slot >= LAST_1H).alias("ticks_last1h"),
        ticks_where(slot >= LAST_3H).alias("ticks_last3h"),
        ticks_where(slot >= LAST_6H).alias("ticks_last6h"),
        tc.sort(descending=True).head(3).sum().alias("top3_ticks"),
        (-(p * p.log()).sum()).alias("_tick_entropy"),
        pl.col("rv_5m").sort(descending=True).head(3).sum().alias("rv_top3"),
        pl.col("rv_5m").max().alias("rv_max_bar"),
        *[
            pl.when(slot.is_between(*rng)).then(pl.col("rv_5m")).otherwise(0.0).sum().alias(name)
            for name, rng in (("rv_asia", ASIA), ("rv_london", LONDON), ("rv_ny", NY))
        ],
    ]

    # 4. Aggregate globally by session_date
    print("Aggregating to daily bars...")
    daily = df5.group_by("session_date", maintain_order=True).agg(aggs).sort("session_date")

    # 5. Derived daily features
    print("Computing derived daily features...")
    classified = (pl.col("tick_count") - 1).cast(pl.Float64)
    daily = daily.with_columns(
        (pl.col("end_time") - pl.col("start_time")).dt.total_seconds().cast(pl.Float64).alias("duration_seconds"),
        (pl.col("px_change_count") / classified).alias("px_change_share"),
        (pl.col("size_only_count") / classified).alias("size_only_share"),
        (pl.col("dup_count") / classified).alias("dup_share"),
        pl.when(pl.col("gross_ofi") > 0).then(pl.col("sum_raw_ofi").abs() / pl.col("gross_ofi")).otherwise(0.0).alias("ofi_one_sidedness"),
        pl.when(pl.col("abs_ofi") > 0).then(pl.col("sum_raw_ofi").abs() / pl.col("abs_ofi")).otherwise(0.0).alias("ofi_bar_consistency"),
        pl.when(pl.col("rv_5m") > 0).then(pl.col("rv_tick") / pl.col("rv_5m")).otherwise(None).alias("rv_tick_ratio"),
        (pl.col("top3_ticks") / pl.col("tick_count")).alias("top3_tick_share"),
        pl.when(pl.col("n_bars_5m") > 1).then(pl.col("_tick_entropy") / pl.col("n_bars_5m").cast(pl.Float64).log()).otherwise(0.0).alias("tick_entropy_norm"),
        pl.when(pl.col("rv_5m") > 0).then(pl.col("rv_top3") / pl.col("rv_5m")).otherwise(0.0).alias("rv_top3_share"),
        pl.when(pl.col("rv_5m") > 0).then(pl.col("rv_max_bar") / pl.col("rv_5m")).otherwise(0.0).alias("rv_max_share"),
        ((pl.col("last_slot") - pl.col("first_slot") + 1) - pl.col("n_bars_5m")).cast(pl.Int32).alias("missing_slots"),
    ).with_columns(
        ((pl.col("first_slot") > PARTIAL_START_TOL) | (pl.col("last_slot") < SLOTS_PER_DAY - 1 - PARTIAL_END_TOL)).alias("is_partial"),
    )

    validate_daily(daily)

    # 6. Final column order
    out_cols = [
        "session_date", "start_time", "end_time", "n_bars_5m", "duration_seconds",
        "first_slot", "last_slot", "missing_slots", "is_partial",
        "tick_count", "buy_ticks", "sell_ticks",
        "open", "high", "low", "close",
        *(["mid_open", "mid_high", "mid_low", "mid_close"] if "mid_close" in df5.columns else []),
        "avg_spread", "min_spread", "max_spread", "std_spread", "avg_micro_price",
        "sum_raw_ofi", "abs_ofi", "gross_ofi", "avg_obi",
        "buy_volume", "sell_volume", "volume_delta", "total_notional_volume", "vwap",
        "rv_5m", "path_length_5m", "rv_pos_5m", "rv_neg_5m", "bpv_5m",
        *(["mid_rv_5m", "mid_path_length_5m", "mid_rv_pos_5m", "mid_rv_neg_5m", "mid_bpv_5m"] if "mid_close" in df5.columns else []),
        "rv_tick", "path_tick", "rv_tick_ratio",
        "px_change_count", "bid_px_change_count", "ask_px_change_count", "size_only_count", "dup_count",
        "px_change_share", "size_only_share", "dup_share",
        "depth_w", "bid_size_w", "ask_size_w", "abs_obi_w",
        "ofi_one_sidedness", "ofi_bar_consistency",
        "max_gap_s", "n_gap_bars",
        "ticks_asia", "ticks_london", "ticks_ny", "ticks_last1h", "ticks_last3h", "ticks_last6h",
        "top3_ticks", "top3_tick_share", "tick_entropy_norm",
        "rv_asia", "rv_london", "rv_ny", "rv_top3_share", "rv_max_share",
    ]
    daily = daily.select(out_cols)

    # 7. Partition and save by month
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



