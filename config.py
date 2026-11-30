

# config.py
"""
Configuration for the EURUSD tick-data preprocessing pipeline.

Contains paths, operational parameters, and helper functions for
loading raw data and saving processed outputs.

All paths are relative to DATA_DIR to keep the project portable.
"""

from pathlib import Path
from zoneinfo import ZoneInfo


# ------------------------------------------------------------------------ 1. Path Management

# Project root
BASE_DIR = Path(__file__).resolve().parent

# Base data directory
DATA_DIR = Path("/Users/alireza/Documents/data")

# Input and output directories
RAW_DATA_DIR         = DATA_DIR / "eur" / "raw"
PROCESSED_DATA_DIR   = DATA_DIR / "eur" / "processed"
MODEL_DATA_DIR       = DATA_DIR / "eur" / "model"


# Refined data layers
MICRO_TICKS_DIR  = PROCESSED_DATA_DIR / "01_micro_ticks"
RESAMPLED_DIR    = PROCESSED_DATA_DIR / "02_resampled_bars"
FEATURE_DIR      = PROCESSED_DATA_DIR / "03_features"

LINEAR_DIR       = MODEL_DATA_DIR 



# ------------------------------------------------------------------------ 2. Operational Parameters

ASSETS = ["EURUSD"]

# Volume bar size (in USD)
VOLUME_BAR_SIZE = 1_000_000_000  # 1 billion USD (fixed mode)
VOLUME_BAR_DYNAMIC_SIZE = 150_000_000_000     # (dynamic mode)

# Time bar timeframe
# Supported: "15m", "30m", "1h", "4h", "1d", "1w"
TIME_BAR_TIMEFRAME = "5m"

# Session timezone and cutoff hour
SESSION_TZ = "America/New_York"
SESSION_CUTOFF_HOUR = 17
SESSION_TZINFO = ZoneInfo(SESSION_TZ)


# Storage timezone
TIMEZONE = "UTC"





# ------------------------------------------------------------------------ 3. Directory Helpers (Dynamic)

def get_volume_buckets_dir() -> Path:
    """
    Return the output directory for volume buckets.
    Created automatically if it does not exist.
    """
    path = RESAMPLED_DIR / "volume_buckets"
    path.mkdir(parents=True, exist_ok=True)
    return path


def get_time_bars_dir(timeframe: str = None) -> Path:
    """
    Return the output directory for time bars of the given timeframe.
    Created automatically if it does not exist.

    Example:
        RESAMPLED_DIR / "time_bars_15m"
    """
    if timeframe is None:
        timeframe = TIME_BAR_TIMEFRAME
    path = RESAMPLED_DIR / f"time_bars_{timeframe}"
    path.mkdir(parents=True, exist_ok=True)
    return path


# ------------------------------------------------------------------------ 4. File Naming Helpers

def get_raw_csv_files() -> list[Path]:
    """Read all CSV and Parquet files in the raw folder (sorted alphabetically)."""
    # Supports both old (.csv) and new (.parquet) raw datasets
    files = list(RAW_DATA_DIR.glob("*.csv")) + list(RAW_DATA_DIR.glob("*.parquet"))
    return sorted(files)


def enriched_ticks_pattern(asset: str) -> str:
    """
    Return the glob pattern for enriched tick files for a given asset.

    Example:
        MICRO_TICKS_DIR / "EURUSD_ticks_enriched" / "*.parquet"
    """
    return str(MICRO_TICKS_DIR / f"{asset}_ticks_enriched" / "*.parquet")


def volume_buckets_path(asset: str, year_month: str) -> Path:
    """
    Return the output path for a monthly volume-bucket file.

    Example:
        RESAMPLED_DIR / "volume_buckets" / "EURUSD_volume_buckets_2025-01.parquet"
    """
    return get_volume_buckets_dir() / f"{asset}_volume_buckets_{year_month}.parquet"


def time_bars_path(asset: str, year_month: str, timeframe: str = None) -> Path:
    """
    Return the output path for a monthly time-bar file.

    Example:
        RESAMPLED_DIR / "time_bars_15m" / "EURUSD_time_bars_15m_2025-01.parquet"
    """
    if timeframe is None:
        timeframe = TIME_BAR_TIMEFRAME
    return get_time_bars_dir(timeframe) / f"{asset}_time_bars_{timeframe}_{year_month}.parquet"


# ------------------------------------------------------------------------ 5. Automatic Folder Creation

for folder in [MICRO_TICKS_DIR, RESAMPLED_DIR]:
    folder.mkdir(parents=True, exist_ok=True)