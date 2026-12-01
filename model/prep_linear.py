


from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import numpy as np
import polars as pl

from config import FEATURE_DIR





"""
Ridge preprocessing: load final daily features -> whitelist -> rolling walk-forward folds,
standardized INSIDE each training window.

Everything stays in RAM: the model file imports this module, iterates over the folds, fits Ridge on
(X_train, y_train), predicts X_test, and saves only the predictions.

Per fold:
    1. take the training rows (rolling window of TRAIN_WINDOW rows, or expanding if TRAIN_WINDOW is None)
    2. mean / std from the TRAINING rows only (ddof=0, like sklearn's StandardScaler)
    3. z-score the training rows AND the test rows with those same constants
    4. the target is never standardized

Rows with nulls (the warm-up of the rolling features, rows next to data gaps, partial sessions,
the unlabeled last session) are dropped ONCE, before the folds are cut, so every window is made of
complete rows and the fold sizes are exact.

Label horizon is one session (features at row d, label = session d+1), so PURGE = 0 is correct.
For a label that spans h sessions set PURGE = h - 1.

Usage in the model file:
    from ridge_preprocessing import load_ridge_dataset, iter_ridge_folds
    data, features = load_ridge_dataset()
    for fold in iter_ridge_folds(data, features):
        model.fit(fold.X_train, fold.y_train)
        pred = model.predict(fold.X_test)
"""





# ============================================================================= Settings

FEATURES_DIR = FEATURE_DIR / "features_1d"

DATE_COL     = "session_date"
TARGET_COL   = "target_log_vol_next"
VALID_COL    = "valid_row"


# ---- whitelist -------------------------------------------------------------------------------


RIDGE_CORE = [
    # volatility (HAR + continuous/jump structure)
    "har_d",
    "har_w",
    "har_m",
    "har_q",
    "har_neg_d",
    "har_c_d",
    # optional 5d liquidity & 22d activity dispersion
    "act_std_22d_log",
    "liq_spread_rel_5d",
    "liq_depth_rel_5d",
    # weekly calendar effects
    "dow_mon",
    "dow_tue",
    "dow_wed",
    "dow_thu",
]




RIDGE_OPTIONAL = [          # reference list: copy names into EXTRA_FEATURES to switch them on
    "jshare_d",
    "har_ewma",             # replaces har_w and har_m: add it and put those two in DROP_FEATURES
    "act_std_22d_log",
    "liq_spread_rel_5d", "liq_depth_rel_5d",
    "range_log_5d",         # only after the log-relative range fix
    "dow_mon", "dow_tue", "dow_wed", "dow_thu",
]


EXTRA_FEATURES: list[str] = []     # features added on top of RIDGE_CORE
DROP_FEATURES:  list[str] = []     # features removed from RIDGE_CORE / EXTRA_FEATURES


# ---- walk-forward -----------------------------------------------------------------------------

TRAIN_WINDOW: int | None = 500     # rows in the rolling training window; None = expanding window
MIN_TRAIN     = 500                # first training size when TRAIN_WINDOW is None
TEST_WINDOW   = 1                  # rows predicted per fold
STEP          = 1                  # rows the window moves between folds (must be >= TEST_WINDOW)
PURGE         = 0                  # rows skipped between train end and test start


# ---- standardization --------------------------------------------------------------------------

Z_CLIP:        float | None = None # e.g. 5.0 clips z-scores to [-5, 5]; None = no clipping
NO_SCALE_COLS: list[str]    = []   # columns left unscaled (mean 0, std 1), e.g. dummies if you prefer


# ============================================================================= Data classes

@dataclass
class RidgeFold:
    fold_id:       int
    features:      list[str]
    X_train:       np.ndarray      # standardized with train mean/std
    y_train:       np.ndarray      # raw target
    X_test:        np.ndarray      # standardized with the SAME train mean/std
    y_test:        np.ndarray      # raw target
    y_last_known:  np.ndarray      # target of the row just before each test row
    mean:          np.ndarray      # train mean per feature
    std:           np.ndarray      # train std per feature (zero std replaced by 1)
    train_idx:     np.ndarray      # row positions in the prepared dataset
    test_idx:      np.ndarray
    train_dates:   np.ndarray      # session_date of each training row
    test_dates:    np.ndarray      # session_date of each test row



# ============================================================================= Loading and preparation


def get_ridge_features(extra: list[str] | None = None, drop: list[str] | None = None) -> list[str]:
    """RIDGE_CORE + extra - drop, order preserved, no duplicates."""
    extra = EXTRA_FEATURES if extra is None else extra
    drop  = set(DROP_FEATURES if drop is None else drop)
    out: list[str] = []
    for c in [*RIDGE_CORE, *extra]:
        if c not in drop and c not in out:
            out.append(c)
    return out


def load_features(features_dir: Path = FEATURES_DIR) -> pl.DataFrame:
    """Read all monthly feature files, sort by session_date."""
    files = sorted(Path(features_dir).glob("*.parquet"))
    if not files:
        raise FileNotFoundError(f"No parquet files in {features_dir}")
    df = pl.read_parquet([f.as_posix() for f in files]).sort(DATE_COL)
    if not df[DATE_COL].is_unique().all():
        raise ValueError("duplicate session_date in the feature files")
    return df



def prepare_dataset(df: pl.DataFrame, features: list[str], target: str = TARGET_COL) -> pl.DataFrame:
    """
    Keep valid rows, cast to Float64, drop every row with a null / NaN / inf in features or target.
    This is the 'drop the warm-up first' step: done once, before any window is cut.
    """
    missing = [c for c in [DATE_COL, VALID_COL, target, *features] if c not in df.columns]
    if missing:
        raise ValueError(f"missing columns in the feature table: {missing}")

    cols           = [*features, target]
    n_rows_before  = len(df)
    d              = df.filter(pl.col(VALID_COL))
    n_rows_after_valid = len(d)
    d              = d.select(DATE_COL, *[pl.col(c).cast(pl.Float64) for c in cols])
    d              = d.drop_nulls(cols).filter(pl.all_horizontal(pl.col(cols).is_finite())).sort(DATE_COL)
    
    print(f"[ridge_prep] rows: {n_rows_before:,} -> valid_row {n_rows_after_valid:,} -> complete rows {len(d):,} "
          f"| {len(features)} features | {d[DATE_COL].min()} -> {d[DATE_COL].max()}")
    return d



def load_ridge_dataset(
    features_dir: Path = FEATURES_DIR,
    extra: list[str] | None = None,
    drop: list[str] | None = None,
) -> tuple[pl.DataFrame, list[str]]:
    """Load + whitelist + drop incomplete rows. extra / drop override EXTRA_FEATURES / DROP_FEATURES."""
    features = get_ridge_features(extra, drop)
    return prepare_dataset(load_features(features_dir), features), features


# ============================================================================= Standardization (fit on train only, apply to train and test)


def fit_scaler(X_train: np.ndarray, no_scale_idx: list[int] | None = None) -> tuple[np.ndarray, np.ndarray]:
    mean = X_train.mean(axis=0)
    std  = X_train.std(axis=0, ddof=0)
    std  = np.where(std < 1e-12, 1.0, std)               # constant column in this window: avoid divide by zero
    if no_scale_idx:
        mean[no_scale_idx], std[no_scale_idx] = 0.0, 1.0
    return mean, std



def apply_scaler(X: np.ndarray, mean: np.ndarray, std: np.ndarray, z_clip: float | None = Z_CLIP) -> np.ndarray:
    Z = (X - mean) / std
    return np.clip(Z, -z_clip, z_clip) if z_clip is not None else Z



# ============================================================================= Walk-forward folds



def iter_ridge_folds(
    data: pl.DataFrame,
    features: list[str],
    train_window: int | None = TRAIN_WINDOW,
    test_window: int = TEST_WINDOW,
    step: int = STEP,
    purge: int = PURGE,
    min_train: int = MIN_TRAIN,
    z_clip: float | None = Z_CLIP,
    no_scale_cols: list[str] | None = None,
    target: str = TARGET_COL,
) -> Iterator[RidgeFold]:

    """Yield standardized rolling (or expanding) walk-forward folds from the prepared dataset."""
    if step < test_window:
        raise ValueError("step must be >= test_window, otherwise test rows would be predicted twice")
    window_size = train_window if train_window is not None else min_train
    if len(data) < window_size + purge + 1:
        raise ValueError(f"only {len(data)} usable rows, need at least {window_size + purge + 1}")

    X        = data.select(features).to_numpy().astype(np.float64)
    y        = data[target].to_numpy().astype(np.float64)
    dates    = data[DATE_COL].to_numpy()
    y_prev   = np.concatenate([[np.nan], y[:-1]])         # target of the previous row
    no_scale = [features.index(c) for c in (NO_SCALE_COLS if no_scale_cols is None else no_scale_cols)]
    n_rows   = len(data)

    fold_idx = 0

    while True:
        train_start_idx = 0 if train_window is None else fold_idx * step
        train_end_idx   = (min_train + fold_idx * step) if train_window is None else train_start_idx + train_window
        test_start_idx  = train_end_idx + purge
        test_end_idx    = min(test_start_idx + test_window, n_rows)
        
        if test_start_idx >= n_rows:
            break

        mean, std = fit_scaler(X[train_start_idx:train_end_idx], no_scale)
        
        yield RidgeFold(
            fold_id       = fold_idx,
            features      = features,
            X_train       = apply_scaler(X[train_start_idx:train_end_idx], mean, std, z_clip),
            y_train       = y[train_start_idx:train_end_idx],
            X_test        = apply_scaler(X[test_start_idx:test_end_idx], mean, std, z_clip),
            y_test        = y[test_start_idx:test_end_idx],
            y_last_known  = y_prev[test_start_idx:test_end_idx],
            mean          = mean,
            std           = std,
            train_idx     = np.arange(train_start_idx, train_end_idx),
            test_idx      = np.arange(test_start_idx, test_end_idx),
            train_dates   = dates[train_start_idx:train_end_idx],
            test_dates    = dates[test_start_idx:test_end_idx],
        )
        fold_idx += 1



# ============================================================================= Smoke run:  python -m ridge_preprocessing



if __name__ == "__main__":
    data, feats  = load_ridge_dataset()
    folds        = list(iter_ridge_folds(data, feats))
    first, last  = folds[0], folds[-1]
    
    print(f"[ridge_prep] {len(folds):,} folds | train {first.train_dates[0]} -> {first.train_dates[-1]} "
          f"| first test {first.test_dates[0]} | last test {last.test_dates[-1]}")
    print(f"[ridge_prep] fold 0 train z-score mean max |.|: {np.abs(first.X_train.mean(axis=0)).max():.2e} "
          f"| std range: {first.X_train.std(axis=0).min():.3f} - {first.X_train.std(axis=0).max():.3f}")




