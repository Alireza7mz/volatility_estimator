


import json
import time
from collections.abc import Callable
from pathlib import Path

import polars as pl

from config import FEATURE_DIR , ASSETS



# ---- adjust these imports to your real module names (function names are the real ones) ----

from .data_loader import load_daily_bars

from .feat_volatility import add_range_features, build_har_features, add_har_target
from .feat_activity import (
    build_activity_log_features,
    add_activity_dispersion_features,
    add_tick_per_vol_features,
)
from .feat_liquidity import build_liquidity_features
from .feat_calender import add_weekday_dummies, add_session_shares




# ======================================================================================= CONFIG ====




SYMBOL     = "GBPUSD"
KEY_COLUMN = "session_date"          # unique, ascending, the only time key


# --- input (passed to load_daily_bars) ---
BAR_TYPE      = "time_bars_1d"
INPUT_PATTERN = f"{SYMBOL}_*.parquet"


# --- output: RESAMPLED_DIR / FEATURES_SUBDIR / EURUSD_features_1d_2021-03.parquet ---

FEATURES_SUBDIR = "features_1d"      # separate from the input folder, so the loader never picks these up
OUTPUT_PREFIX   = f"{SYMBOL}_features_1d"
COMPRESSION     = "zstd"




# --- optional column selection: None = keep every column (recommended) ---

# KEY_COLUMN is always kept. If you restrict INPUT_COLUMNS, make sure every feature step still finds its inputs.

INPUT_COLUMNS: list[str] | None = None
# INPUT_COLUMNS = ["session_date", "open", "high", "low", "close", "tick_count", "rv_5m", "avg_spread"]


OUTPUT_COLUMNS: list[str] | None = None
# OUTPUT_COLUMNS = ["session_date", "rv_5m", "log_rs_1d", "log_rs_5d", "log_rs_22d"]



# --- look-ahead test (recomputes the pipeline a few times on truncated history; fast on daily data) ---
RUN_LOOKAHEAD_CHECK     = False
LOOKAHEAD_CUT_FRACTIONS = (0.6, 0.8, 0.95)



# --- feature steps: (name, function, extra kwargs). ORDER MATTERS: a step can use columns made by earlier steps ---
FeatureStep = tuple[str, Callable[..., pl.DataFrame | pl.LazyFrame], dict]


FEATURE_STEPS: list[FeatureStep] = [
    ("range",               add_range_features,               {}),
    ("har",                 build_har_features,               {}),
    ("activity_log",        build_activity_log_features,      {}),
    ("activity_dispersion", add_activity_dispersion_features, {}),
    ("tick_per_vol",        add_tick_per_vol_features,        {}),
    ("liquidity",           build_liquidity_features,         {}),
    ("calender_weekly",     add_weekday_dummies,              {}),
    ("calender_session",    add_session_shares,               {}),
    ("target",              add_har_target,                   {}),
]





# ======================================================================================= LOAD AND VALIDATE ====



def with_key_column(columns: list[str]) -> list[str]:
    """Make sure the key column is part of a column selection."""
    return columns if KEY_COLUMN in columns else [KEY_COLUMN] + columns


def validate_daily_frame(df: pl.DataFrame) -> None:
    assert KEY_COLUMN in df.columns, f"Missing key column {KEY_COLUMN}"
    assert df.height > 0, "Empty input"
    assert df[KEY_COLUMN].null_count() == 0, f"Nulls in {KEY_COLUMN}"
    assert df[KEY_COLUMN].is_sorted(), f"{KEY_COLUMN} must be ascending"
    assert df[KEY_COLUMN].n_unique() == df.height, f"Duplicate {KEY_COLUMN} values"


def load_input() -> pl.DataFrame:
    raw_df = load_daily_bars(bar_type=BAR_TYPE, pattern=INPUT_PATTERN)
    if INPUT_COLUMNS is not None:
        raw_df = raw_df.select(with_key_column(INPUT_COLUMNS))
    validate_daily_frame(raw_df)
    return raw_df





# ======================================================================================= FEATURE STEPS ====



def apply_feature_steps(
    raw_df: pl.DataFrame,
    steps: list[FeatureStep] = FEATURE_STEPS,
    verbose: bool = False,
) -> tuple[pl.DataFrame, dict[str, list[str]]]:
    """
    Run every step in order on the accumulated frame.
    Returns (frame with raw + all feature columns, {step name: columns that step added}).

    A step may return the full frame or only its new columns (with or without the key column);
    both conventions are accepted. Anything that would silently corrupt the frame is rejected.
    """
    df = raw_df
    columns_by_step: dict[str, list[str]] = {}

    for step_name, step_function, step_kwargs in steps:
        started_at = time.perf_counter()
        result = step_function(df, **step_kwargs)
        if isinstance(result, pl.LazyFrame):
            result = result.collect()

        assert isinstance(result, pl.DataFrame), f"[{step_name}] must return a polars DataFrame"
        assert result.height == df.height, f"[{step_name}] changed the row count ({df.height} -> {result.height})"
        if KEY_COLUMN in result.columns:
            assert result[KEY_COLUMN].equals(df[KEY_COLUMN]), f"[{step_name}] reordered or altered {KEY_COLUMN}"

        # A step must not rewrite columns that already exist (NaN-safe comparison).
        modified = [c for c in result.columns if c in df.columns and not result[c].equals(df[c])]
        assert not modified, f"[{step_name}] modified existing columns: {modified}"

        new_columns = [c for c in result.columns if c not in df.columns]
        if not new_columns:
            print(f"[Features] WARNING: step '{step_name}' added no new columns")
        df = df.hstack(result.select(new_columns))
        columns_by_step[step_name] = new_columns

        if verbose:
            print(f"[Features] {step_name:<22} +{len(new_columns):>3} columns  ({time.perf_counter() - started_at:.2f}s)")

    return df, columns_by_step






# ======================================================================================= LOOK-AHEAD CHECK ====



def series_match(left: pl.Series, right: pl.Series) -> bool:
    """Equality that is robust for floats: nulls/NaNs must sit in the same places, values agree to ~1e-9."""
    if left.dtype not in (pl.Float32, pl.Float64):
        return left.equals(right)
    if not left.is_null().equals(right.is_null()):
        return False
    if not left.is_nan().fill_null(False).equals(right.is_nan().fill_null(False)):
        return False
    valid = ~(left.is_null() | left.is_nan())
    left_valid, right_valid = left.filter(valid), right.filter(valid)
    return bool(((left_valid - right_valid).abs() <= 1e-12 + 1e-9 * right_valid.abs()).all())

def check_no_lookahead(
    raw_df: pl.DataFrame,
    full_df: pl.DataFrame,
    steps: list[FeatureStep] = FEATURE_STEPS,
    cut_fractions: tuple[float, ...] = LOOKAHEAD_CUT_FRACTIONS,
) -> None:
    """
    As-of consistency test. For several cut points T: recompute all features using only rows <= T and
    require the result to equal the full-history result on those rows. A feature that uses future
    data (centered window, shift(-k), full-sample normalisation, ...) changes when the future is
    removed, and is reported by name.
    """
    for fraction in cut_fractions:
        cut_idx = int(raw_df.height * fraction)
        truncated_df, _ = apply_feature_steps(raw_df.head(cut_idx), steps)

        suspect_columns = [
            column for column in full_df.columns
            if not series_match(full_df[column].head(cut_idx), truncated_df[column])
        ]

        if suspect_columns:
            cut_date = raw_df[KEY_COLUMN][cut_idx - 1]
            raise AssertionError(
                f"Look-ahead suspected: values on or before {cut_date} change when later rows are removed. "
                f"Columns: {suspect_columns}"
            )





# ======================================================================================= REPORT ====



def report_quality(df: pl.DataFrame, columns_by_step: dict[str, list[str]]) -> None:
    feature_columns = [c for columns in columns_by_step.values() for c in columns if c in df.columns]
    if not feature_columns:
        return

    null_counts = df.select(feature_columns).null_count().row(0)
    print(f"[Features] {len(feature_columns)} feature columns | most nulls in one feature "
          f"(rolling warm-up): {max(null_counts)} rows")

    float_columns = [c for c in feature_columns if df.schema[c] in (pl.Float32, pl.Float64)]
    if float_columns:
        infinite_counts = df.select([pl.col(c).is_infinite().sum().alias(c) for c in float_columns]).row(0, named=True)
        columns_with_inf = {c: n for c, n in infinite_counts.items() if n}
        if columns_with_inf:
            print(f"[Features] WARNING infinite values (check divisions by zero): {columns_with_inf}")





# ======================================================================================= SAVE RESULTS ====




def save_monthly(df: pl.DataFrame, output_dir: Path) -> list[Path]:
    """
    Write one Parquet file per calendar month of KEY_COLUMN, all columns together:
        <output_dir>/<OUTPUT_PREFIX>_YYYY-MM.parquet
    Warm-up rows (null features) are kept; dropping them is the model script's job.
    """
    output_dir.mkdir(parents=True, exist_ok=True)

    months = df.with_columns(
        pl.col(KEY_COLUMN).dt.year().alias("_year"),
        pl.col(KEY_COLUMN).dt.month().alias("_month"),
    ).partition_by(["_year", "_month"], as_dict=True, maintain_order=True)

    written_paths: list[Path] = []
    for (year, month), month_df in months.items():
        final_path = output_dir / f"{OUTPUT_PREFIX}_{year}-{month:02d}.parquet"
        tmp_path = final_path.with_suffix(".parquet.tmp")        # written first, renamed when complete
        month_df.drop("_year", "_month").write_parquet(tmp_path, compression=COMPRESSION)
        tmp_path.replace(final_path)
        written_paths.append(final_path)

    # Idempotent rebuild: remove monthly files of this pipeline that this run did not produce.
    for old_path in output_dir.glob(f"{OUTPUT_PREFIX}_*.parquet"):
        if old_path not in written_paths:
            old_path.unlink()
            print(f"[Features] Removed stale file {old_path.name}")

    return written_paths


def save_feature_groups(columns_by_step: dict[str, list[str]], output_dir: Path) -> Path:
    """Which step produced which column. Handy for grouping features by family in importance analysis."""
    groups_path = output_dir / f"{OUTPUT_PREFIX}_feature_groups.json"
    groups_path.write_text(json.dumps(columns_by_step, indent=2))
    return groups_path





# ======================================================================================= MAIN ====




def main() -> None:
    raw_df = load_input()
    print(f"[Features] Loaded {raw_df.height:,} daily bars x {raw_df.width} columns "
          f"({raw_df[KEY_COLUMN][0]} -> {raw_df[KEY_COLUMN][-1]})")

    full_df, columns_by_step = apply_feature_steps(raw_df, FEATURE_STEPS, verbose=True)

    if RUN_LOOKAHEAD_CHECK:
        check_no_lookahead(raw_df, full_df)
        print("[Features] Look-ahead check passed")

    if OUTPUT_COLUMNS is not None:
        full_df = full_df.select(with_key_column(OUTPUT_COLUMNS))

    report_quality(full_df, columns_by_step)

    output_dir = FEATURE_DIR / FEATURES_SUBDIR
    written_paths = save_monthly(full_df, output_dir)
    save_feature_groups(columns_by_step, output_dir)
    print(f"[Features] Saved {full_df.height:,} rows x {full_df.width} columns "
          f"in {len(written_paths)} monthly files -> {output_dir.as_posix()}")


if __name__ == "__main__":
    main()





# build_daily_features.py
"""
Daily feature assembly. This file is only the pipeline glue; no feature maths lives here.

    load_daily_bars  ->  feature steps (in order)  ->  one Parquet file per month

Design notes
- Features are computed on the FULL continuous history and only the SAVE is split by month.
  Rolling windows (HAR 22d, dispersion, ...) must see the previous month's rows; computing month by
  month would cut every window off at the start of each month. Daily data is tiny, so there is no
  memory reason to chunk the computation.
- A feature step may only ADD columns: row count, row order and existing columns must stay untouched.
- Optional look-ahead test: recompute the features on truncated history and require identical values
  on the overlap. A feature that peeks into the future fails it.
"""


