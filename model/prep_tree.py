




"""
Tree preprocessing (stage 2 of the hybrid model).

What this file does
-------------------
1. Loads the SAME final feature table the linear model used (ridge_preprocessing.load_features).
2. Loads the saved out-of-sample ridge predictions (CSV).
3. Aligns the two on session_date (inner join, so the tree and the linear model are compared on exactly
   the same sessions), builds the tree label

        residual_target = true_target - ridge_prediction

   where true_target comes from the FEATURE TABLE, and checks it against the y_true stored in the ridge CSV.
4. Applies the tree feature whitelist.
5. Returns everything in RAM as a TreeDataset. There is NO standardization (trees do not need it) and NO fold
   cutting here: the rolling window lives in model_tree.py.

Why there is no leakage (purge = 0, one-session-ahead label)
-------------------------------------------------------------
Row d holds features known at the end of session d, the ridge forecast made for the session after d
(computed only from rows before d, so it is genuinely out of sample), and the label
residual_target(d) = realised vol of session d+1 minus that forecast. When the tree predicts row i, it trains on
rows < i. The label of row i-1 is the volatility of session i, which is already realised at the end of session i,
the moment row i's forecast is made. Training the tree on the ridge's OUT-OF-SAMPLE residuals (never in-sample
ones) keeps the second stage honest.

Run standalone:  python tree_preprocessing.py
"""


from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

import numpy as np
import pandas as pd
import polars as pl

import prep_linear as ridge_preprocessing_module   # same loader and same folder as the linear model

from config import MODEL_DATA_DIR


# ============================================================================= SETTINGS (edit paths here)


RIDGE_PREDICTIONS_PATH = Path( MODEL_DATA_DIR / "ridge/ridge_predictions.csv")
FEATURES_DIRECTORY = ridge_preprocessing_module.FEATURES_DIR          # the folder the linear model loads from


DATE_COLUMN = "session_date"
TRUE_TARGET_COLUMN_IN_FEATURE_TABLE = "target_log_vol_next"
VALID_ROW_COLUMN = "valid_row"


INCLUDE_RIDGE_PREDICTION_AS_FEATURE = True   # lets the tree correct forecast-level-dependent errors (calibration)
INCLUDE_RANGE_FEATURES = False               # keep False until the range columns are rebuilt as log-relative
ALLOW_NULL_FEATURES = True                   # LightGBM / XGBoost handle NaN natively; False drops rows with any NaN
ABSOLUTE_TOLERANCE_FOR_ALIGNMENT_CHECKS = 1e-9




# ============================================================================= FEATURE WHITELIST


TREE_FEATURES_WITHOUT_RANGE = [
    # volatility: HAR levels and structure
    "har_d", "har_w", "har_m", "har_q", "har_ewma",
    "har_ts_dw", "har_ts_wm", "har_ts_mq",
    "har_c_w", "har_c_m",
    "neg_share_d", "neg_share_w",
    "jshare_d", "jshare_w", "jshare_m",
    "vol_of_vol_22d",
    # activity
    "act_log_1d", "act_log_5d", "act_log_22d", "act_std_22d_log",
    "tick_per_vol_1d", "tick_per_vol_5d",
    "rv_share_asia", "rv_share_london", "rv_share_ny",
    "rv_top3_share", "rv_max_share", "rv_tick_ratio",
    # liquidity
    "liq_spread_rel_1d", "liq_spread_rel_5d", "liq_depth_rel_1d", "liq_depth_rel_5d",
    "liq_spread_acc_1d_5d",
    "liq_spread_per_act_rel_1d", "liq_act_per_depth_rel_1d", "liq_spread_per_vol_rel_1d",
    "liq_quote_churn_rel_1d",
    "liq_max_gap_log_1d", "liq_gap_bars_1d",
    # calendar of the TARGET session (known in advance)
    "target_dow",
]




# These four were built from price-unit ranges (not log-relative), so the price level leaks into them
# (EURUSD moved from 1.33 to 1.12). Off by default; switch on after the rebuild.
RANGE_FEATURES = ["range_log_1d", "range_log_5d", "range_to_sqrt_rv_1d", "range_rel_5d"]


RIDGE_PREDICTION_FEATURE_NAME = "ridge_prediction"


# Columns that must never be a feature (they contain, or are derived from, the label).
FORBIDDEN_FEATURE_NAMES = {
    TRUE_TARGET_COLUMN_IN_FEATURE_TABLE, VALID_ROW_COLUMN, "true_target", "y_true", "residual", "residual_target",
    "y_pred_ridge", "y_last_known",
}


def get_tree_feature_names(
    extra_feature_names: Optional[List[str]] = None,
    dropped_feature_names: Optional[List[str]] = None,
    include_range_features: Optional[bool] = None,
    include_ridge_prediction: Optional[bool] = None,
) -> List[str]:
    """Whitelist + extras - dropped (order preserved, no duplicates). ridge_prediction is appended last if enabled."""
    include_range = INCLUDE_RANGE_FEATURES if include_range_features is None else include_range_features
    include_ridge = INCLUDE_RIDGE_PREDICTION_AS_FEATURE if include_ridge_prediction is None else include_ridge_prediction
    dropped = set(dropped_feature_names or [])
    candidates = [*TREE_FEATURES_WITHOUT_RANGE, *(RANGE_FEATURES if include_range else []), *(extra_feature_names or [])]
    feature_names: List[str] = []
    for name in candidates:
        if name not in dropped and name not in feature_names:
            feature_names.append(name)
    if include_ridge and RIDGE_PREDICTION_FEATURE_NAME not in dropped:
        feature_names.append(RIDGE_PREDICTION_FEATURE_NAME)
    return feature_names





# ============================================================================= OUTPUT CONTAINER (kept in RAM and handed to model_tree.py)

@dataclass
class TreeDataset:
    aligned_table: pd.DataFrame       # one row per session; columns listed below, sorted by session_date
    feature_names: List[str]          # columns of aligned_table the tree may use (in this order)
    metadata: dict                    # row counts, date range, paths, settings (saved into the run config later)

    # aligned_table columns:
    #   session_date          forecast origin (features known at the end of this session)
    #   true_target           realised log vol of the NEXT session (from the feature table)
    #   ridge_prediction      out-of-sample ridge forecast of true_target (from the ridge CSV)
    #   residual_target       true_target - ridge_prediction   <- the tree label
    #   last_known_target     most recent realised target at forecast time (persistence benchmark, never a feature)
    #   <feature columns>





# ============================================================================= Loading and validation


def load_ridge_predictions(ridge_predictions_path: Path) -> pd.DataFrame:
    """Read the saved linear-model predictions and run the usual structural checks."""
    required_columns = [DATE_COLUMN, "y_true", "y_pred_ridge", "residual", "y_last_known"]
    ridge_predictions = pd.read_csv(Path(ridge_predictions_path), parse_dates=[DATE_COLUMN])

    missing_columns = [column for column in required_columns if column not in ridge_predictions.columns]
    assert not missing_columns, f"ridge predictions file is missing columns: {missing_columns}"

    ridge_predictions = ridge_predictions.sort_values(DATE_COLUMN).reset_index(drop=True)
    assert ridge_predictions[DATE_COLUMN].is_unique, "duplicate session_date in the ridge predictions"
    values = ridge_predictions[["y_true", "y_pred_ridge", "residual"]].to_numpy(dtype="float64")
    assert np.isfinite(values).all(), "NaN/inf in the ridge predictions"

    stored_minus_recomputed = (ridge_predictions["residual"] - (ridge_predictions["y_true"] - ridge_predictions["y_pred_ridge"])).abs().max()
    assert stored_minus_recomputed < ABSOLUTE_TOLERANCE_FOR_ALIGNMENT_CHECKS, (
        f"residual column in the ridge CSV is not y_true - y_pred_ridge (max diff {stored_minus_recomputed:.2e})"
    )
    return ridge_predictions




def load_feature_table(features_directory: Path) -> pl.DataFrame:
    """Same loader (and same folder) as the linear model."""
    return ridge_preprocessing_module.load_features(Path(features_directory))



def build_tree_dataset(
    ridge_predictions_path: Path = RIDGE_PREDICTIONS_PATH,
    features_directory: Path = FEATURES_DIRECTORY,
    feature_names: Optional[List[str]] = None,
    allow_null_features: bool = ALLOW_NULL_FEATURES,
    verbose: bool = True,
) -> TreeDataset:
    feature_names = list(feature_names) if feature_names is not None else get_tree_feature_names()
    assert len(set(feature_names)) == len(feature_names), "duplicate feature names"
    forbidden_used = FORBIDDEN_FEATURE_NAMES & set(feature_names)
    assert not forbidden_used, f"label-derived columns listed as features (direct leakage): {sorted(forbidden_used)}"

    ridge_predictions = load_ridge_predictions(ridge_predictions_path)
    feature_table = load_feature_table(features_directory)

    # ---- columns needed from the feature table (ridge_prediction is created here, not loaded) -------------------
    feature_names_from_table = [name for name in feature_names if name != RIDGE_PREDICTION_FEATURE_NAME]
    needed_columns = [DATE_COLUMN, VALID_ROW_COLUMN, TRUE_TARGET_COLUMN_IN_FEATURE_TABLE, *feature_names_from_table]
    missing_columns = [column for column in needed_columns if column not in feature_table.columns]
    assert not missing_columns, f"feature table is missing columns: {missing_columns}"

    feature_rows = (
        feature_table.filter(pl.col(VALID_ROW_COLUMN))
        .select(DATE_COLUMN, pl.col(TRUE_TARGET_COLUMN_IN_FEATURE_TABLE).alias("true_target"),
                *[pl.col(name).cast(pl.Float64) for name in feature_names_from_table])
        .to_pandas()
    )
    feature_rows[DATE_COLUMN] = pd.to_datetime(feature_rows[DATE_COLUMN])
    assert feature_rows[DATE_COLUMN].is_unique, "duplicate session_date in the feature table"

    # ---- align on session_date: inner join keeps only sessions that have a ridge forecast -------------------------
    ridge_dates_missing_from_features = set(ridge_predictions[DATE_COLUMN]) - set(feature_rows[DATE_COLUMN])
    assert not ridge_dates_missing_from_features, (
        f"{len(ridge_dates_missing_from_features)} ridge prediction dates are not in the feature table "
        f"(wrong CSV or wrong features folder?). First: {sorted(ridge_dates_missing_from_features)[:3]}"
    )
    aligned_table = ridge_predictions[[DATE_COLUMN, "y_true", "y_pred_ridge", "y_last_known"]].merge(
        feature_rows, on=DATE_COLUMN, how="inner", validate="one_to_one",
    )

    # ---- the label must be the same realised volatility in both sources --------------------------------------------
    target_difference = (aligned_table["true_target"] - aligned_table["y_true"]).abs().max()
    assert target_difference < ABSOLUTE_TOLERANCE_FOR_ALIGNMENT_CHECKS, (
        f"true target in the feature table differs from y_true in the ridge CSV (max diff {target_difference:.2e}): "
        f"the two files are misaligned or come from different runs"
    )

    aligned_table = aligned_table.rename(columns={"y_pred_ridge": "ridge_prediction", "y_last_known": "last_known_target"})
    aligned_table["residual_target"] = aligned_table["true_target"] - aligned_table["ridge_prediction"]
    aligned_table = aligned_table.drop(columns=["y_true"])

    # ---- null handling ----------------------------------------------------------------------------------------------
    null_counts = aligned_table[feature_names_from_table].isna().sum()
    rows_before_null_drop = len(aligned_table)
    if not allow_null_features:
        aligned_table = aligned_table.dropna(subset=feature_names_from_table)

    aligned_table = aligned_table.sort_values(DATE_COLUMN).reset_index(drop=True)
    label_and_base_values = aligned_table[["true_target", "ridge_prediction", "residual_target"]].to_numpy(dtype="float64")
    assert np.isfinite(label_and_base_values).all(), "NaN/inf in the label or in the ridge prediction"
    assert aligned_table[DATE_COLUMN].is_monotonic_increasing and aligned_table[DATE_COLUMN].is_unique
    assert len(aligned_table) > 0, "no rows left after alignment"

    ordered_columns = [DATE_COLUMN, "true_target", "ridge_prediction", "residual_target", "last_known_target", *feature_names_from_table]
    aligned_table = aligned_table[ordered_columns]
    # ridge_prediction is already a column; if it is also a feature it stays in the table under the same name.

    metadata = {
        "ridge_predictions_path": str(ridge_predictions_path),
        "features_directory": str(features_directory),
        "rows_in_ridge_predictions": int(len(ridge_predictions)),
        "rows_in_feature_table_valid": int(len(feature_rows)),
        "rows_after_alignment": int(rows_before_null_drop),
        "rows_after_null_handling": int(len(aligned_table)),
        "first_session": str(aligned_table[DATE_COLUMN].iloc[0].date()),
        "last_session": str(aligned_table[DATE_COLUMN].iloc[-1].date()),
        "number_of_features": len(feature_names),
        "allow_null_features": allow_null_features,
        "include_ridge_prediction_as_feature": RIDGE_PREDICTION_FEATURE_NAME in feature_names,
        "null_cells_per_feature": {name: int(count) for name, count in null_counts[null_counts > 0].items()},
    }

    if verbose:
        print(f"[tree_prep] ridge rows {metadata['rows_in_ridge_predictions']:,} | feature rows (valid) {metadata['rows_in_feature_table_valid']:,} "
              f"| aligned rows {metadata['rows_after_alignment']:,} | after null handling {metadata['rows_after_null_handling']:,}")
        print(f"[tree_prep] sessions {metadata['first_session']} -> {metadata['last_session']} | {len(feature_names)} features "
              f"(ridge_prediction as feature: {metadata['include_ridge_prediction_as_feature']})")
        if metadata["null_cells_per_feature"]:
            print(f"[tree_prep] features with NaN (kept, the trees handle them): {metadata['null_cells_per_feature']}")
    return TreeDataset(aligned_table=aligned_table, feature_names=feature_names, metadata=metadata)





def build_tree_input(
    ridge_predictions_path: Optional[str] = None,
    out_dir: Optional[str] = None,
    feature_names: Optional[List[str]] = None,
    features_directory: Optional[Path] = None,
) -> TreeDataset:
    """Entry point with the signature the orchestrator (main_pipeline.py) expects. out_dir is unused here."""
    return build_tree_dataset(
        ridge_predictions_path=Path(ridge_predictions_path) if ridge_predictions_path else RIDGE_PREDICTIONS_PATH,
        features_directory=features_directory or FEATURES_DIRECTORY,
        feature_names=feature_names,
    )




# ============================================================================= Standalone run: build the dataset and print a short health summary (nothing is saved)

def main() -> None:
    dataset = build_tree_dataset()
    table = dataset.aligned_table
    residual_target = table["residual_target"]
    print("\nLabel (ridge residual) summary:")
    print(f"  mean {residual_target.mean():+.4f} | std {residual_target.std():.4f} | skew {residual_target.skew():+.3f} | "
          f"excess kurtosis {residual_target.kurt():+.3f}")
    print(f"  correlation(residual, ridge_prediction) = {residual_target.corr(table['ridge_prediction']):+.3f} "
          f"(a negative value means the ridge over-reacts and the tree can recalibrate it)")
    feature_columns_in_table = [name for name in dataset.feature_names if name in table.columns]
    share_of_rows_with_nan = table[feature_columns_in_table].isna().any(axis=1).mean()
    print(f"  share of rows with at least one NaN feature: {share_of_rows_with_nan:.1%}")
    print("\nFirst rows:")
    print(table.head(3).iloc[:, :8].to_string(index=False))


if __name__ == "__main__":
    main()