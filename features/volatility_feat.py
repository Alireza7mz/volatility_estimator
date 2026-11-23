
from __future__ import annotations


# Data processing and numerical computations
import numpy as np
import pandas as pd
import math
from collections import Counter
import polars as pl
from pathlib import Path


from config import RESAMPLED_DIR




# ======================================================================================= data loader



# 1. Define the path to the daily Parquet files
daily_dir = RESAMPLED_DIR / "time_bars_1d"
files = sorted(daily_dir.glob("EURUSD_*.parquet"))

if not files:
    raise FileNotFoundError(f"No daily files found in {daily_dir}")



# 2. Load all daily files and sort by session_date
df_daily = (
    pl.scan_parquet([f.as_posix() for f in files])
    .sort("session_date")
    .collect()
)


# 3. Take an independent copy to ensure the loaded data remains unmodified
df_daily = df_daily.clone()





# ======================================================================================= log(Range)


# ── Feature 1: Log Range ──────────────────────────────
# Natural log of the high/low ratio. Scale-invariant, measures intrabar
# volatility range independent of absolute price level.


df_daily = df_daily.with_columns(
    (pl.col("high") / pl.col("low")).log().alias("log_range")
)





# ======================================================================================= Body log return


# Body log return
df_daily = df_daily.with_columns(
    (pl.col("close") / pl.col("open")).log().alias("body_log_ret")
)



# Print a sample of the new features
print("\n=== Sample of New Features ===")
print(
    df_daily.select(
        "session_date", 
        "open", 
        "high", 
        "low", 
        "close", 
        "log_range", 
        "body_log_ret",
        'rv_5m'
    ).head(15)
)



# ======================================================================================= Realized Variance 









# ======================================================================================= Intraday Downside , Upside Semivariance









# =================================================================================================== Bipower Variation (BPV)










# ============================================================================================= Realized Skewness , Realized Kurtosis 













# ============================================================================================= Save and Checkpoint 





