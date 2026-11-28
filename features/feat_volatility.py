

from __future__ import annotations


import numpy as np
import math
from collections import Counter
import polars as pl




# ======================================================================================= log(Range)



MAX_SPAN_DAYS_5 = 12
EPS = 1e-12


def add_range_features(
    df: pl.DataFrame,
    high_col: str = "mid_high",
    low_col: str = "mid_low",
    rv_col: str = "mid_rv_5m",
    date_col: str = "session_date",
    max_span_5: int = MAX_SPAN_DAYS_5,
    eps: float = EPS,
) -> pl.DataFrame:
    """
    Build daily price-range features from mid OHLC columns (pure df -> df transform).

    Features created (all log-relative and price-scale invariant):
    - range_log_1d: log(log(mid_high / mid_low)) at lag-1
    - range_log_5d: log of 5-session mean of log(mid_high / mid_low) with gap guard
    - range_to_sqrt_rv_1d: range_log_1d - 0.5 * log(rv), scale-free
    - range_rel_5d: range_log_1d - range_log_5d (regime expansion ratio, tree only)
    """

    required = [date_col, high_col, low_col, rv_col]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"add_range_features: missing required columns {missing}")

    d = pl.col(date_col)
    ok5 = (d - d.shift(4)).dt.total_days() <= max_span_5

    out = (
        df.sort(date_col)
        .with_columns(
            # log(high / low) — price-scale invariant
            (
                pl.col(high_col).cast(pl.Float64)
                / pl.col(low_col).cast(pl.Float64)
            )
            .clip(lower_bound=1.0 + eps)
            .log()
            .alias("_log_hl"),
            pl.col(rv_col)
            .cast(pl.Float64)
            .clip(lower_bound=eps)
            .alias("_rv"),
        )
        .with_columns(
            pl.when(ok5)
            .then(
                pl.col("_log_hl")
                .rolling_mean(window_size=5, min_samples=5)
            )
            .alias("_log_hl_mean5"),
        )
        .with_columns(
            pl.col("_log_hl").alias("range_log_1d"),
            pl.col("_log_hl_mean5")
            .clip(lower_bound=eps)
            .alias("range_log_5d"),
            (
                pl.col("_log_hl")
                - 0.5 * pl.col("_rv").log()
            ).alias("range_to_sqrt_rv_1d"),
        )
        .with_columns(
            (
                pl.col("range_log_1d") - pl.col("range_log_5d")
            ).alias("range_rel_5d"),
        )
    )

    return out.drop([c for c in out.columns if c.startswith("_")])



# ======================================================================================= RV   (Realized Varianc


PREFIX = "mid_"
SLOTS_PER_DAY = 288
EPS = 1e-12
EWMA_HALF_LIFE = 10                                # sessions
MAX_SPAN_DAYS = {5: 12, 22: 45, 66: 110}           # max calendar span of w consecutive sessions
MAX_LABEL_GAP_DAYS = 7                             # next row further away than this -> no label



# ---- which model gets what -------------------------------------------------------------



HAR_LINEAR_COLS = [
    # HAR core
    "har_d",
    "har_w",
    "har_m",
    "har_q",
    # Semivariance & BPV
    "har_neg_d",
    "har_c_d",
]

# Test one at a time in the ablation
HAR_LINEAR_OPTIONAL = [
    "har_ewma",
    "jshare_d",
]


# Tree model also gets the linear prediction as base / input
HAR_TREE_COLS = [
    # Level anchors
    "har_d", "har_w", "har_m", "har_q",

    # Term-structure ratios (log differences)
    "har_ts_dw", "har_ts_wm", "har_ts_mq",

    # Weekly / monthly continuous (BPV) components
    "har_c_w","har_c_m",

    # Downside share of variance
    "neg_share_d","neg_share_w",

    # Jump share of variance
    "jshare_d","jshare_w","jshare_m",

    # Smooth variant
    "har_ewma",
    # Volatility of volatility
    "vol_of_vol_22d",
]






def _lv(x: pl.Expr) -> pl.Expr:
    """log of volatility from a variance: log sqrt(x)."""
    return 0.5 * (x + EPS).log()



def _scale() -> pl.Expr:
    covered = (pl.col("last_slot") - pl.col("first_slot") + 1).cast(pl.Float64).clip(lower_bound=1.0)
    return SLOTS_PER_DAY / covered







def build_har_features(df: pl.DataFrame, prefix: str = PREFIX) -> pl.DataFrame:


    rv, neg, bpv = f"{prefix}rv_5m", f"{prefix}rv_neg_5m", f"{prefix}bpv_5m"
    d = pl.col("session_date")

    def contiguous(w: int) -> pl.Expr:
        return (d - d.shift(w - 1)).dt.total_days() <= MAX_SPAN_DAYS[w]

    def roll(col: str, w: int, how: str) -> pl.Expr:
        c = pl.col(col)
        r = (
            c.rolling_mean(window_size=w, min_samples=w)
            if how == "mean"
            else c.rolling_sum(window_size=w, min_samples=w)
        )
        # null when the window spans a gap
        return pl.when(contiguous(w)).then(r)

    def share(num: str, den: str, w: int) -> pl.Expr:
        return (
            pl.when(roll(den, w, "sum") > 0)
            .then(roll(num, w, "sum") / roll(den, w, "sum"))
        )

    k = _scale()

    # ---- Base scaled components ----
    out = (
        df.sort("session_date")
        .with_columns(
            (pl.col(rv) * k).alias("_rv"),
            (pl.col(neg) * k).alias("_neg"),
            (pl.col(bpv) * k).alias("_bpv"),
        )
        .with_columns(
            pl.max_horizontal(pl.col("_rv") - pl.col("_bpv"), pl.lit(0.0)).alias("_jmp")
        )
    )

    # ---- HAR core, semivariance, BPV, EWMA, shares ----
    out = out.with_columns(
        # HAR core
        _lv(pl.col("_rv")).alias("har_d"),
        _lv(roll("_rv", 5, "mean")).alias("har_w"),
        _lv(roll("_rv", 22, "mean")).alias("har_m"),
        _lv(roll("_rv", 66, "mean")).alias("har_q"),
        
        # Downside semivariance and continuous (BPV) components
        _lv(pl.col("_neg")).alias("har_neg_d"),
        _lv(pl.col("_bpv")).alias("har_c_d"),
        _lv(roll("_bpv", 5, "mean")).alias("har_c_w"),
        _lv(roll("_bpv", 22, "mean")).alias("har_c_m"),
        
        # Smooth EWMA variant (replaces weekly / monthly, do not add on top of both)
        _lv(
            pl.when(contiguous(22)).then(
                pl.col("_rv").ewm_mean(
                    half_life=EWMA_HALF_LIFE, adjust=False, min_samples=22
                )
            )
        ).alias("har_ewma"),
        
        # Shares (bounded, scale-free)
        pl.when(pl.col("_rv") > 0).then(pl.col("_neg") / pl.col("_rv")).alias("neg_share_d"),
        share("_neg", "_rv", 5).alias("neg_share_w"),
        pl.when(pl.col("_rv") > 0).then(pl.col("_jmp") / pl.col("_rv")).alias("jshare_d"),
        share("_jmp", "_rv", 5).alias("jshare_w"),
        share("_jmp", "_rv", 22).alias("jshare_m"),
    )

    # ---- Term structure ratios ----
    out = out.with_columns(
        (pl.col("har_d") - pl.col("har_w")).alias("har_ts_dw"),
        (pl.col("har_w") - pl.col("har_m")).alias("har_ts_wm"),
        (pl.col("har_m") - pl.col("har_q")).alias("har_ts_mq"),
    )

    # ---- Vol of vol (22d) ----
    out = out.with_columns(
        pl.when((d - d.shift(21)).dt.total_days() <= MAX_SPAN_DAYS[22])
        .then(pl.col("har_d").rolling_std(window_size=22, min_samples=22))
        .alias("vol_of_vol_22d")
    )

    return out.drop([c for c in out.columns if c.startswith("_")])










def add_har_target(df: pl.DataFrame, prefix: str = PREFIX, name: str = "target_log_vol_next") -> pl.DataFrame:

    """
    Label for row d = log sqrt(RV of session d+1)  (same price series as the features).
    Null when: there is no next row, the next row is more than MAX_LABEL_GAP_DAYS away (data gap),
    or the next session is partial. `valid_row` also excludes rows whose own session is partial.
    """
    d = pl.col("session_date")
    nxt_rv = (pl.col(f"{prefix}rv_5m") * _scale()).shift(-1)
    ok = ((d.shift(-1) - d).dt.total_days() <= MAX_LABEL_GAP_DAYS) & (~pl.col("is_partial").shift(-1).fill_null(True))
    return (
        df.sort("session_date")
        .with_columns(pl.when(ok).then(_lv(nxt_rv)).alias(name))
        .with_columns((pl.col(name).is_not_null() & ~pl.col("is_partial")).alias("valid_row"))
    )


