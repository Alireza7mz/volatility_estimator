




from pathlib import Path
import polars as pl

from config import RESAMPLED_DIR , RAW_FILES


def load_daily_bars(
    bar_type: str = "time_bars_1d",
    pattern: str = RAW_FILES,
    base_dir: Path | None = None,
) -> pl.DataFrame:
    """
    Load daily resampled Parquet files, sort by session_date,
    and return an independent copy.
    """
    root_dir = base_dir if base_dir is not None else RESAMPLED_DIR
    daily_dir = root_dir / bar_type
    files = sorted(daily_dir.glob(pattern))

    if not files:
        raise FileNotFoundError(f"No daily files found in {daily_dir}")

    df = (
        pl.scan_parquet([f.as_posix() for f in files])
        .sort("session_date")
        .collect()
    )

    return df.clone()

