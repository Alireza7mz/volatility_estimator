


# Data processing and numerical computations
import numpy as np
import pandas as pd
import math
from collections import Counter



from data_loader import get_cleaned_data    #######   change this to the path of the data_loader.py file
daily_df = get_cleaned_data(timeframe="1D")

hourly_df = get_cleaned_data(timeframe="1h")









# ============================================ CALENDAR & SEASONALITY FEATURES ==================================================



# 1. Day of Week (0 = Monday, 6 = Sunday)
daily_df['day_of_week'] = daily_df.index.dayofweek

# Cyclical Encoding for Day of Week (Preserves continuous cycle between Sun & Mon)
daily_df['sin_day_of_week'] = np.sin(2 * np.pi * daily_df['day_of_week'] / 7.0)
daily_df['cos_day_of_week'] = np.cos(2 * np.pi * daily_df['day_of_week'] / 7.0)

# 2. Day of Month (1 to 31) & Cyclical Encoding
daily_df['day_of_month'] = daily_df.index.day
daily_df['sin_day_of_month'] = np.sin(2 * np.pi * daily_df['day_of_month'] / 31.0)
daily_df['cos_day_of_month'] = np.cos(2 * np.pi * daily_df['day_of_month'] / 31.0)

# 3. Month of Year (1 to 12) & Cyclical Encoding
daily_df['month'] = daily_df.index.month
daily_df['sin_month'] = np.sin(2 * np.pi * daily_df['month'] / 12.0)
daily_df['cos_month'] = np.cos(2 * np.pi * daily_df['month'] / 12.0)

# 4. Financial Calendar Rebalancing / Expiration Flags (0 or 1)
daily_df['is_month_end'] = daily_df.index.is_month_end.astype(int)
daily_df['is_quarter_end'] = daily_df.index.is_quarter_end.astype(int)





# 1. Continuous Month Progress (0.0 to 1.0)
daily_df["f_month_progress"] = daily_df.index.day / daily_df.index.days_in_month

# 2. Continuous Quarter Progress (0.0 to 1.0) - Tz-Safe
idx_naive = (
    daily_df.index.tz_localize(None)
    if daily_df.index.tz is not None
    else daily_df.index
)

q_start = idx_naive.to_period("Q").start_time
q_end = idx_naive.to_period("Q").end_time

daily_df["f_quarter_progress"] = (idx_naive - q_start) / (q_end - q_start)

