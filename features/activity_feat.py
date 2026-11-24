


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


# ======================================================================================= tick feat


