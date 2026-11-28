


from __future__ import annotations


# Data processing and numerical computations
import numpy as np
import pandas as pd
import math
from collections import Counter
import polars as pl
from pathlib import Path






# ======================================================================================= Tick Activity



MAX_SPAN_DAYS = {5: 12, 22: 45}   # calendar days a window of w consecutive sessions may span



def build_activity_log_features(
    df: pl.DataFrame,
    tick_col: str = "tick_count",
    first_slot_col: str = "first_slot",
    last_slot_col: str = "last_slot",
    eps: float = 1e-9,
) -> pl.DataFrame:


    """
    Slot-normalized log tick-activity features over 1, 5 and 22 sessions.

    Row d uses sessions <= d (to predict session d+1). Rolling windows are set to null when
    they span a data gap (e.g. the missing month), so they never mix non-adjacent days.
    Standardization happens per refit inside the model loop, not here.
    """

    d = pl.col("session_date")
    covered_slots = (pl.col(last_slot_col) - pl.col(first_slot_col) + 1).cast(pl.Float64)
    slot_tick_rate = pl.col(tick_col).cast(pl.Float64) / covered_slots.clip(lower_bound=1.0)

    def contiguous(w: int) -> pl.Expr:
        return (d - d.shift(w - 1)).dt.total_days() <= MAX_SPAN_DAYS[w]

    return (
        df.sort("session_date")
        .with_columns(covered_slots.alias("covered_slots"), slot_tick_rate.alias("slot_tick_rate"))
        .with_columns(
            (pl.col("slot_tick_rate") + eps).log().alias("act_log_1d"),
            pl.when(contiguous(5))
            .then((pl.col("slot_tick_rate").rolling_mean(window_size=5, min_samples=5) + eps).log())
            .alias("act_log_5d"),
            pl.when(contiguous(22))
            .then((pl.col("slot_tick_rate").rolling_mean(window_size=22, min_samples=22) + eps).log())
            .alias("act_log_22d"),
        )
    )





def add_activity_dispersion_features(df: pl.DataFrame, eps: float = 1e-6) -> pl.DataFrame:


    """
    Optional linear candidate: log of the std of act_log_1d over the last 22 sessions
    (null when the window spans a data gap). Requires act_log_1d from build_activity_log_features.
    The 5-session std is not offered: 5 observations give a very noisy std.
    """

    d = pl.col("session_date")
    ok22 = (d - d.shift(21)).dt.total_days() <= MAX_SPAN_DAYS[22]
    return df.sort("session_date").with_columns(
        pl.when(ok22)
        .then((pl.col("act_log_1d").rolling_std(window_size=22, min_samples=22, ddof=1) + eps).log())
        .alias("act_std_22d_log")
    )





def add_tick_per_vol_features(df: pl.DataFrame) -> pl.DataFrame:


    """
    TREE ONLY. Ticks relative to realized volatility (log difference). Needs act_log_1d / act_log_5d
    from build_activity_log_features and har_d / har_w from har_features.build_har_features.
    In a linear model this is an exact combination of two features it already has.
    """
    
    return df.with_columns(
        (pl.col("act_log_1d") - pl.col("har_d")).alias("tick_per_vol_1d"),
        (pl.col("act_log_5d") - pl.col("har_w")).alias("tick_per_vol_5d"),
    )




# ======================================================================================= 



