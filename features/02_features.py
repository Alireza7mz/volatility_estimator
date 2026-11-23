


# Data processing and numerical computations
import numpy as np
import pandas as pd
import math
from collections import Counter



from data_loader import get_cleaned_data    #######   change this to the path of the data_loader.py file
daily_df = get_cleaned_data(timeframe="1D")

hourly_df = get_cleaned_data(timeframe="1h")




# Feature List

# 01-CALENDAR & SEASONALITY FEATURES
# 02-INTRADAY DYNAMICS - CLOSE LOCATION VALUE (CLV) 
# 03-Realized_Skew_ZScore , Realized_Kurt_ZScore
# 04-ROLLING DETRENDED FLUCTUATION ANALYSIS (DFA) SCALING EXPONENT
# 05-Range_CV_22D








# =================================================================================================== Range_CV_22D


window_cv = 22      # Monthly window for volatility instability
window_z_cv = 120      # Rolling Z-Score standardization window

# 1. VOL-OF-VOL / RANGE CV CALCULATION

# 1.1. Rolling 22-day standard deviation of daily volatility
std_vol_22d = daily_df["RS_Vol_1D"].rolling(window=window_cv).std()

# 1.2. Rolling 22-day mean of daily volatility
mean_vol_22d = daily_df["RS_Vol_1D"].rolling(window=window_cv).mean()

# 1.3. CV ratio = std / mean (scale-free)
daily_df["Range_CV_22D"] = std_vol_22d / (mean_vol_22d + 1e-8)



# 2. STANDARDIZATION FOR REGRESSION INPUT


# 2.1. Log transform to correct right-skewness
daily_df["Log_Range_CV"] = np.log(daily_df["Range_CV_22D"] + 1e-8)


# 2.2. Rolling 90-day Z-Score
mean_log_cv = daily_df["Log_Range_CV"].rolling(window=window_z_cv).mean()
std_log_cv = daily_df["Log_Range_CV"].rolling(window=window_z_cv).std()


daily_df["Vol_of_Vol_ZScore"] = (
    (daily_df["Log_Range_CV"] - mean_log_cv) / (std_log_cv + 1e-8)
).clip(-3.5, 3.5)


# =================================================================================================== ROLLING DETRENDED FLUCTUATION ANALYSIS (DFA) SCALING EXPONENT


def compute_dfa_metrics(series, scales=(4, 8, 12, 16, 24, 32)):
    """
    Computes DFA scaling exponent (alpha) and Goodness of Fit (R^2)
    Safe against missing scales and prevents division by zero.
    """
    series = np.asarray(series, dtype=float)
    if np.isnan(series).any() or len(series) < max(scales):
        return np.nan, np.nan

    # Remove mean and integrate
    y = np.cumsum(series - np.mean(series))
    
    valid_scales = []
    fluctuations = []

    for s in scales:
        n_segments = len(y) // s
        if n_segments < 1:
            continue

        segments = y[:n_segments * s].reshape(n_segments, s)
        x = np.arange(s)

        # DFA-1 Detrending
        poly = np.polyfit(x, segments.T, deg=1)
        trend = np.polyval(poly, x[:, None]).T

        rms = np.sqrt(np.mean((segments - trend) ** 2))

        if np.isfinite(rms) and rms > 0:
            valid_scales.append(s)
            fluctuations.append(rms)

    # Require at least 3 valid scales for robust linear fit
    if len(fluctuations) < 3:
        return np.nan, np.nan

    log_scales = np.log(valid_scales)
    log_fluct = np.log(fluctuations)

    # Linear Regression log(F(s)) ~ log(s)
    poly = np.polyfit(log_scales, log_fluct, deg=1)
    alpha = poly[0]

    # Calculate R-squared (Goodness of Fit)
    y_pred = poly[0] * log_scales + poly[1]
    ss_res = np.sum((log_fluct - y_pred) ** 2)
    ss_tot = np.sum((log_fluct - np.mean(log_fluct)) ** 2)
    r2 = 1.0 - (ss_res / ss_tot) if ss_tot > 0 else 0.0

    return alpha, r2



# APPLYING TO DAILY VOLATILITY (e.g., 90-day window)
# =====================================================

# Example application on Log_RS_Vol_1D:
dfa_results = daily_df["Log_RS_Vol_1D"].rolling(window=90).apply(
    lambda w: compute_dfa_metrics(w)[0], raw=True
)
dfa_r2_results = daily_df["Log_RS_Vol_1D"].rolling(window=90).apply(
    lambda w: compute_dfa_metrics(w)[1], raw=True
)

daily_df["f_dfa_alpha_90d"] = dfa_results
daily_df["f_dfa_r2_90d"] = dfa_r2_results



# =================================================================================================== Permutation Entropy


def compute_permutation_entropy(series, m=3, delay=1):


    """Computes Normalized Permutation Entropy (PE) over a 1D window.

    PE = 1.0 -> Complete Chaos / Noise (Chop) PE < 0.6 -> Deterministic Order
    (Trend / Compression)
    """
    
    series = np.asarray(series, dtype=float)
    n = len(series)

    # Required minimum points for dimension m
    if n < (m - 1) * delay + 1 or np.isnan(series).any():
        return np.nan

    # 1. Extract ordinal pattern vectors
    patterns = []
    for i in range(n - (m - 1) * delay):
        # Extract sub-window
        window = series[i : i + m * delay : delay]
        # Get ordinal ranks (permutation pattern)
        pattern = tuple(np.argsort(window))
        patterns.append(pattern)

    if not patterns:
        return np.nan

    # 2. Compute probabilities of each pattern
    counts = Counter(patterns)
    total_patterns = len(patterns)

    # 3. Shannon Entropy
    pe = 0.0
    for count in counts.values():
        p = count / total_patterns
        pe -= p * math.log2(p)

    # 4. Normalize by max entropy log2(m!) so range is bounded [0, 1]
    max_entropy = math.log2(math.factorial(m))
    return pe / max_entropy



# APPLYING TO DAILY CLOSE / RETURNS (30-day rolling window)
# ======================================

# Applied to daily Close price to capture price pattern complexity
daily_df["f_pe_m3_w30"] = (
    daily_df["Close"]
    .rolling(window=30)
    .apply(lambda w: compute_permutation_entropy(w, m=3, delay=1), raw=True)
)



# ========================================== Fractional Differencing =========================================================


def get_ffd_weights(d: float, thres: float = 1e-4) -> np.ndarray:
    """Calculates memory weights for Fractional Differencing (FFD)."""
    w = [1.0]
    k = 1
    while True:
        w_k = -w[-1] / k * (d - k + 1)
        if abs(w_k) < thres:
            break
        w.append(w_k)
        k += 1
    return np.array(w[::-1])  # Reverse weights for dot product


def frac_diff_ffd(
    series: pd.Series, d: float, thres: float = 1e-4
) -> pd.Series:
    """Applies Fixed-Width Window Fractional Differencing to a Series.

    Parameters:
    - series: Raw price series (e.g. daily_df['Close'])
    - d: Fractional degree (typically between 0.2 and 0.6 for financial data)
    - thres: Weight loss threshold to fix window width
    """
    weights = get_ffd_weights(d, thres)
    width = len(weights)

    # Compute dot product over rolling windows
    res = {}
    for i in range(width - 1, len(series)):
        window = series.iloc[i - width + 1 : i + 1]
        if window.isnull().any():
            continue
        res[series.index[i]] = np.dot(weights, window)

    return pd.Series(res, name=f"f_fracdiff_d{d:.2f}")


# APPLYING TO DAILY CLOSE PRICE
# ============================================

# Usually d=0.35 to 0.45 works best for Forex pairs (e.g., EUR/USD)
# It retains trend/support/resistance memory while passing ADF stationarity test
daily_df["f_close_fracdiff_d40"] = frac_diff_ffd(
    daily_df["Close"], d=0.40, thres=1e-4
)


# =============================================== CUSUM (Cumulative Sum) ====================================================


def compute_cusum_features(
    daily_df: pd.DataFrame,
    hourly_df: pd.DataFrame,
    threshold_std_mult: float = 1.5,
) -> pd.DataFrame:
    """Computes CUSUM structural break metrics for daily and intraday levels."""
    # 1. Daily Level CUSUM Drift
    daily_ret = np.log(daily_df["Close"] / daily_df["Close"].shift(1)).fillna(0)
    vol_target = daily_ret.rolling(30).std().bfill()

    s_pos, s_neg = 0.0, 0.0
    drift_series = []

    for r, v in zip(daily_ret, vol_target):
        h = threshold_std_mult * v if v > 0 else 1e-4
        s_pos = max(0.0, s_pos + r)
        s_neg = min(0.0, s_neg + r)

        max_drift = max(s_pos, abs(s_neg)) / h
        drift_series.append(max_drift)

        if s_pos >= h:
            s_pos = 0.0
        if abs(s_neg) >= h:
            s_neg = 0.0

    daily_df["f_cusum_drift_daily"] = drift_series

    # 2. Intraday Event Counter from Hourly Data
    hourly_ret = np.log(
        hourly_df["Close"] / hourly_df["Close"].shift(1)
    ).fillna(0)
    hourly_vol = hourly_ret.rolling(24).std().bfill()

    h_events = []
    s_p, s_n = 0.0, 0.0

    for r, v in zip(hourly_ret, hourly_vol):
        h = threshold_std_mult * v if v > 0 else 1e-4
        s_p = max(0.0, s_p + r)
        s_n = min(0.0, s_n + r)

        event = 0
        if s_p >= h:
            event = 1
            s_p = 0.0
        elif abs(s_n) >= h:
            event = 1
            s_n = 0.0

        h_events.append(event)

    hourly_df["cusum_event"] = h_events

    daily_events = hourly_df.groupby(hourly_df.index.date)["cusum_event"].sum()
    daily_events.index = pd.to_datetime(daily_events.index)

    daily_df["f_cusum_events_24h"] = daily_df.index.map(daily_events).fillna(0)

    return daily_df

# ====================================================================================================================