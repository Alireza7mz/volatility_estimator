

from __future__ import annotations

import polars as pl





SLOTS_PER_DAY = 288
EPS = 1e-12
BASE_WINDOW = 100          # sessions in the slow baseline
BASE_MIN = 100             # minimum sessions before the baseline exists (warm-up)
MAX_SPAN_5 = 12            # max calendar span of 5 consecutive sessions (else window spans a data gap)



# ---- which model gets what ------------------------------------------------------------------

LIQ_LINEAR_COLS = ["liq_spread_rel_1d", "liq_depth_rel_1d"]
LIQ_LINEAR_OPTIONAL = ["liq_spread_rel_5d", "liq_depth_rel_5d"]     # test one at a time in the ablation


LIQ_TREE_COLS = [
    "liq_spread_rel_1d", "liq_spread_rel_5d", "liq_depth_rel_1d", "liq_depth_rel_5d",   # level anchors
    "liq_spread_acc_1d_5d",          # spread widening vs the last week
    "liq_spread_cv_1d",              # within-day spread instability (std / mean)
    "liq_spread_peak_1d",            # log(max spread / mean spread): spread blow-outs
    "liq_abs_obi_1d", "liq_abs_obi_5d",   # magnitude of book imbalance
    "liq_spread_per_act_rel_1d",     # wide spread despite activity -> thin quoting
    "liq_act_per_depth_rel_1d",      # activity per unit of depth -> pressure on the book
    "liq_spread_per_vol_rel_1d",     # spread relative to realized volatility
    "liq_quote_churn_rel_1d",        # share of updates that move price vs its norm
    "liq_max_gap_log_1d", "liq_gap_bars_1d",   # quote droughts
]




_REQUIRED = ["session_date", "first_slot", "last_slot", "tick_count", "avg_spread", "max_spread", "std_spread",
             "depth_w", "abs_obi_w", "px_change_share", "max_gap_s", "n_gap_bars"]



def _base(col: str) -> pl.Expr:
    
    """Slow baseline: median of the previous BASE_WINDOW sessions (strictly before the current one)."""
    return pl.col(col).shift(1).rolling_median(window_size=BASE_WINDOW, min_samples=BASE_MIN)







def build_liquidity_features(df: pl.DataFrame, rv_prefix: str = "mid_") -> pl.DataFrame:


    rv = f"{rv_prefix}rv_5m"
    missing = [c for c in _REQUIRED + [rv] if c not in df.columns]
    if missing:
        raise ValueError(f"build_liquidity_features: missing daily columns {missing}")

    d = pl.col("session_date")
    ok5 = (d - d.shift(4)).dt.total_days() <= MAX_SPAN_5
    covered = (pl.col("last_slot") - pl.col("first_slot") + 1).cast(pl.Float64).clip(lower_bound=1.0)

    def mean5(c: str) -> pl.Expr:
        return pl.when(ok5).then(pl.col(c).rolling_mean(window_size=5, min_samples=5))

    out = (
        df.sort("session_date")
        # 1) logs of the base quantities + features that need no baseline
        .with_columns(
            pl.col("avg_spread").log().alias("_ls"),
            pl.col("depth_w").log().alias("_ld"),
            (pl.col("tick_count").cast(pl.Float64) / covered).log().alias("_lt"),              # log tick rate per slot
            (0.5 * (pl.col(rv) * (SLOTS_PER_DAY / covered) + EPS).log()).alias("_lv"),         # log volatility (partial-safe)
            mean5("avg_spread").log().alias("_ls5"),
            mean5("depth_w").log().alias("_ld5"),
            (pl.col("std_spread") / pl.col("avg_spread")).alias("liq_spread_cv_1d"),
            (pl.col("max_spread") / pl.col("avg_spread")).log().alias("liq_spread_peak_1d"),
            pl.col("abs_obi_w").alias("liq_abs_obi_1d"),
            mean5("abs_obi_w").alias("liq_abs_obi_5d"),
            (pl.col("max_gap_s") + 1.0).log().alias("liq_max_gap_log_1d"),
            pl.col("n_gap_bars").cast(pl.Float64).alias("liq_gap_bars_1d"),
        )
        # 2) cross-quantities (log differences) that get their own baseline
        .with_columns(
            (pl.col("_ls") - pl.col("_lt")).alias("_x_spread_act"),
            (pl.col("_lt") - pl.col("_ld")).alias("_x_act_depth"),
            (pl.col("_ls") - pl.col("_lv")).alias("_x_spread_vol"),
        )
        # 3) relative-to-slow-baseline features
        .with_columns(
            (pl.col("_ls") - _base("_ls")).alias("liq_spread_rel_1d"),
            (pl.col("_ld") - _base("_ld")).alias("liq_depth_rel_1d"),
            (pl.col("_ls5") - _base("_ls")).alias("liq_spread_rel_5d"),
            (pl.col("_ld5") - _base("_ld")).alias("liq_depth_rel_5d"),
            (pl.col("_x_spread_act") - _base("_x_spread_act")).alias("liq_spread_per_act_rel_1d"),
            (pl.col("_x_act_depth") - _base("_x_act_depth")).alias("liq_act_per_depth_rel_1d"),
            (pl.col("_x_spread_vol") - _base("_x_spread_vol")).alias("liq_spread_per_vol_rel_1d"),
            (pl.col("px_change_share") - _base("px_change_share")).alias("liq_quote_churn_rel_1d"),
        )
        .with_columns(
            (pl.col("liq_spread_rel_1d") - pl.col("liq_spread_rel_5d")).alias("liq_spread_acc_1d_5d"),
        )
    )
    return out.drop([c for c in out.columns if c.startswith("_")])








"""

Slow baselines use only sessions BEFORE d (shift(1)), so a feature never uses its own day in its baseline.

Why baselines: quoted spread and quoted depth drift structurally over 14 years (feed, market structure).
A level feature would let the model learn the era instead of the state, so spread / depth are measured
relative to a slow trailing median (log difference). This is NOT a fast rolling z-score: the level of the
current regime is kept, only multi-year drift is removed.

Depth is QUOTED notional (bid/ask size x micro price), not traded volume.

Required daily columns: session_date, first_slot, last_slot, tick_count, avg_spread, max_spread, std_spread,
depth_w, abs_obi_w, px_change_share, max_gap_s, n_gap_bars, and f"{rv_prefix}rv_5m".
""" 