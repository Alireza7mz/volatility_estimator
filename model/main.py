
from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
import polars as pl

from config import FEATURE_DIR
from model_ridge import (
    COEFFICIENTS_PATH,
    PREDICTIONS_PATH,
    run_ridge_walk_forward,
    save_results,
)


from prep_linear import (
    DATE_COL,
    DROP_FEATURES,
    EXTRA_FEATURES,
    RIDGE_CORE,
    TARGET_COL,
    VALID_COL,
    apply_scaler,
    fit_scaler,
    get_ridge_features,
    load_features,
)


FEATURES_DIR = FEATURE_DIR / "features_1d"
TRAIN_WINDOW = 252
STEP_SIZE = 1
PURGE_GAP = 1
TARGET_HORIZON = 1
RIDGE_ALPHA = 10.0
Z_CLIP: float | None = None


def prepare_clean_ridge_frame(
    features_dir: Path = FEATURES_DIR,
    extra_features: list[str] | None = None,
    drop_features: list[str] | None = None,
) -> tuple[pd.DataFrame, list[str]]:
    """Load monthly parquet features, filter valid rows, drop warm-up nulls, return pandas DF."""
    feature_cols = get_ridge_features(
        extra=extra_features if extra_features is not None else EXTRA_FEATURES,
        drop=drop_features if drop_features is not None else DROP_FEATURES,
    )
    df_pl = load_features(features_dir)

    required_cols = [DATE_COL, VALID_COL, TARGET_COL, *feature_cols]
    missing = [col for col in required_cols if col not in df_pl.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    numeric_cols = [*feature_cols, TARGET_COL]
    clean_pl = (
        df_pl.filter(pl.col(VALID_COL))
        .select(
            DATE_COL,
            *[pl.col(col).cast(pl.Float64) for col in numeric_cols],
        )
        .drop_nulls(numeric_cols)
        .filter(pl.all_horizontal(pl.col(numeric_cols).is_finite()))
        .sort(DATE_COL)
    )

    clean_pd = clean_pl.to_pandas()
    clean_pd[DATE_COL] = pd.to_datetime(clean_pd[DATE_COL])
    return clean_pd, feature_cols


def build_causally_scaled_frame(
    clean_df: pd.DataFrame,
    feature_cols: list[str],
    train_window: int = TRAIN_WINDOW,
    step_size: int = STEP_SIZE,
    purge_gap: int = PURGE_GAP,
    z_clip: float | None = Z_CLIP,
) -> pd.DataFrame:
    """
    Create a DataFrame where each test slice's features are z-scored using ONLY
    the preceding rolling train window's mean/std (no future leakage, target untouched).
    """
    n_rows = len(clean_df)
    first_test_idx = train_window + purge_gap
    if n_rows <= first_test_idx:
        raise ValueError("Not enough rows for rolling window + purge gap + test row.")

    raw_features = clean_df[feature_cols].to_numpy(dtype=np.float64)
    scaled_features = np.full_like(raw_features, np.nan, dtype=np.float64)

    for test_idx in range(first_test_idx, n_rows, step_size):
        test_end_idx = min(test_idx + step_size, n_rows)
        train_end_idx = test_idx - purge_gap
        train_start_idx = train_end_idx - train_window

        mean, std = fit_scaler(raw_features[train_start_idx:train_end_idx])
        scaled_features[test_idx:test_end_idx] = apply_scaler(
            raw_features[test_idx:test_end_idx],
            mean=mean,
            std=std,
            z_clip=z_clip,
        )

    valid_mask = np.isfinite(scaled_features).all(axis=1)
    out_df = clean_df.loc[valid_mask, [DATE_COL, TARGET_COL]].copy().reset_index(drop=True)
    scaled_df = pd.DataFrame(scaled_features[valid_mask], columns=feature_cols)
    return pd.concat([out_df, scaled_df], axis=1)


def main() -> None:
    clean_df, feature_cols = prepare_clean_ridge_frame(
        features_dir=FEATURES_DIR,
        extra_features=EXTRA_FEATURES,
        drop_features=DROP_FEATURES,
    )
    model_input_df = build_causally_scaled_frame(
        clean_df=clean_df,
        feature_cols=feature_cols,
        train_window=TRAIN_WINDOW,
        step_size=STEP_SIZE,
        purge_gap=PURGE_GAP,
        z_clip=Z_CLIP,
    )

    predictions_df, coefficients_df = run_ridge_walk_forward(
        data=model_input_df,
        feature_columns=feature_cols,
        target_column=TARGET_COL,
        date_column=DATE_COL,
        train_window=TRAIN_WINDOW,
        step_size=STEP_SIZE,
        purge_gap=PURGE_GAP,
        target_horizon=TARGET_HORIZON,
        alpha=RIDGE_ALPHA,
        fit_intercept=True,
    )

    save_results(
        predictions_df=predictions_df,
        coefficients_df=coefficients_df,
        predictions_path=PREDICTIONS_PATH,
        coefficients_path=COEFFICIENTS_PATH,
    )
    print(predictions_df.tail())


if __name__ == "__main__":
    main()


