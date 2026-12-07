

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

import prep_tree
from prep_tree import TreeDataset

from config import MODEL_DATA_DIR



"""
Tree model (stage 2 of the hybrid model): rolling walk-forward on the ridge residual.

Input   TreeDataset from tree_preprocessing.py (already in RAM, aligned, no leakage, no scaling).
Output  CSV tables with everything needed for the specialised evaluation:
            tree_predictions.csv          one row per predicted session (ridge, tree, hybrid, errors, benchmarks)
            tree_feature_importance.csv   total gain per feature for every fold
            tree_fold_diagnostics.csv     per fold: train size, in-sample fit of the tree, timing, features used
            tree_importance_summary.csv   mean gain share, share of folds using each feature
            tree_run_config.json          backend, hyper-parameters, window geometry, features, dataset metadata

Hybrid forecast = ridge_prediction + predicted_residual   (the ridge forecast is already out of sample).

Geometry (same meaning as in the linear model): rolling window of TRAIN_WINDOW_ROWS rows, refit every STEP_ROWS
rows, predict TEST_WINDOW_ROWS rows per fit, PURGE_ROWS = 0 (the label is the next session, which is realised at
the moment the forecast is made).

Run standalone:  python model_tree.py
"""


# ============================================================================= CONFIG: backend and window geometry



MODEL_BACKEND = "lightgbm"            # "lightgbm" or "xgboost"
OUTPUT_DIRECTORY = Path( MODEL_DATA_DIR / "tree" )

TRAIN_WINDOW_ROWS = 750               # rolling window (rows = sessions); None = expanding from MIN_TRAIN_ROWS
MIN_TRAIN_ROWS = 500                  # first training size when TRAIN_WINDOW_ROWS is None
TEST_WINDOW_ROWS = 1                  # rows predicted by each fit
STEP_ROWS = 1                         # rows the window moves between refits (must be >= TEST_WINDOW_ROWS)
PURGE_ROWS = 0                        # rows skipped between the end of the train window and the test rows
TARGET_HORIZON_ROWS = 1               # label of row r is the volatility of session r + 1 (guard below uses it)

RANDOM_SEED = 42
PROGRESS_PRINT_EVERY_FOLDS = 250



# ============================================================================= CONFIG: hyper-parameters (fixed; same complexity budget for both libraries)



# The residual signal is weak, so everything is conservative: shallow trees, small steps, large leaves, strong L2,
# column / row subsampling. Total movement = learning_rate x number_of_trees; tune number_of_trees on the early period.
LIGHTGBM_HYPERPARAMETERS = {
    "objective": "regression",         # alternative for heavy right-tail residuals: "huber" with "alpha": 0.5
    "n_estimators": 150,
    "learning_rate": 0.03,
    "max_depth": 3,
    "num_leaves": 7,                   # <= 2 ** max_depth - 1
    "min_child_samples": 30,           # = min_data_in_leaf (about 6% of a 500-row window)
    "colsample_bytree": 0.5,           # = feature_fraction
    "subsample": 0.7,                  # = bagging_fraction
    "subsample_freq": 1,
    "reg_alpha": 0.1,
    "reg_lambda": 20.0,
    "min_split_gain": 0.0,
    "max_bin": 32,
    "extra_trees": True,               # random split thresholds: strong regulariser on small noisy data
    "random_state": RANDOM_SEED,
    "n_jobs": 1,
    "deterministic": True,
    "force_row_wise": True,
    "verbosity": -1,
}


XGBOOST_HYPERPARAMETERS = {
    "objective": "reg:squarederror",   # alternative: "reg:pseudohubererror" with "huber_slope": 0.5
    "n_estimators": 150,
    "learning_rate": 0.03,
    "max_depth": 3,
    "min_child_weight": 30,            # for squared error the hessian is 1 per row, so about the minimum rows per leaf
    "colsample_bytree": 0.5,
    "subsample": 0.7,
    "reg_alpha": 0.1,
    "reg_lambda": 20.0,
    "gamma": 0.0,
    "max_bin": 32,
    "tree_method": "hist",
    "random_state": RANDOM_SEED,
    "n_jobs": 1,
    "verbosity": 0,
}




# ============================================================================= Model construction and one fit


def build_regressor(backend: str, hyperparameters: Dict):
    if backend == "lightgbm":
        import lightgbm
        return lightgbm.LGBMRegressor(**hyperparameters)
    if backend == "xgboost":
        import xgboost
        return xgboost.XGBRegressor(**hyperparameters)
    raise ValueError(f"unknown backend '{backend}' (use 'lightgbm' or 'xgboost')")



def get_total_gain_per_feature(fitted_model, backend: str, number_of_features: int) -> np.ndarray:
    """Total split gain per feature (zeros for features that were never used). Same definition for both libraries."""
    if backend == "lightgbm":
        return np.asarray(fitted_model.booster_.feature_importance(importance_type="gain"), dtype="float64")
    gain_by_name = fitted_model.get_booster().get_score(importance_type="total_gain")    # keys 'f0', 'f1', ...
    total_gain = np.zeros(number_of_features)
    for name, value in gain_by_name.items():
        total_gain[int(name[1:])] = value
    return total_gain



def count_fitted_trees(fitted_model, backend: str) -> int:
    if backend == "lightgbm":
        return int(fitted_model.booster_.current_iteration())
    return int(fitted_model.get_booster().num_boosted_rounds())




# ============================================================================= Walk-forward


def run_tree_walk_forward(
    tree_input: TreeDataset,
    out_dir: Optional[str] = None,
    backend: str = MODEL_BACKEND,
    hyperparameters: Optional[Dict] = None,
    train_window_rows: Optional[int] = TRAIN_WINDOW_ROWS,
    min_train_rows: int = MIN_TRAIN_ROWS,
    test_window_rows: int = TEST_WINDOW_ROWS,
    step_rows: int = STEP_ROWS,
    purge_rows: int = PURGE_ROWS,
    target_horizon_rows: int = TARGET_HORIZON_ROWS,
    save_outputs: bool = True,
) -> pd.DataFrame:
    """
    Rolling walk-forward of a tree on the ridge residual. Returns the predictions table and (optionally) writes
    all CSV tables to out_dir. Timeline for one fit (positions in the aligned table):

        train_start_row ......... train_end_row - 1 | train_end_row .. test_start_row - 1 | test_start_row ...
        |<------ train_window_rows ---------------->|<----- purge_rows -------------------->|<-- predicted -->
    """
    assert backend in ("lightgbm", "xgboost"), "backend must be 'lightgbm' or 'xgboost'"
    assert step_rows >= test_window_rows >= 1, "step_rows must be >= test_window_rows (no session predicted twice)"
    assert purge_rows >= target_horizon_rows - 1, "label overlap: purge_rows must be >= target_horizon_rows - 1"
    if hyperparameters is None:
        hyperparameters = dict(LIGHTGBM_HYPERPARAMETERS if backend == "lightgbm" else XGBOOST_HYPERPARAMETERS)



    aligned_table = tree_input.aligned_table
    feature_names = tree_input.feature_names
    number_of_features = len(feature_names)
    feature_table = aligned_table[feature_names]
    residual_target_series = aligned_table["residual_target"]
    session_date_series = aligned_table["session_date"]
    number_of_rows = len(aligned_table)


    window_rows = train_window_rows if train_window_rows is not None else min_train_rows
    assert number_of_rows > window_rows + purge_rows, "not enough aligned rows for one training window plus a test row"



    prediction_records: List[Dict] = []
    importance_records: List[Dict] = []
    diagnostic_records: List[Dict] = []


    fold_id = 0
    test_start_row = window_rows + purge_rows
    walk_forward_started_at = time.time()
    expected_number_of_folds = int(np.ceil((number_of_rows - test_start_row) / step_rows))




    while test_start_row < number_of_rows:
        test_end_row = min(test_start_row + test_window_rows, number_of_rows)
        train_end_row = test_start_row - purge_rows
        train_start_row = train_end_row - train_window_rows if train_window_rows is not None else 0



        # ---- positional leakage guards -------------------------------------------------------------------------
        assert train_start_row >= 0
        assert train_end_row + purge_rows == test_start_row, "purge gap not honoured"
        assert train_end_row - 1 + target_horizon_rows <= test_start_row, "label of the last training row overlaps the test session"
        assert session_date_series.iloc[train_end_row - 1] < session_date_series.iloc[test_start_row], "training data postdates the test row"

        train_features = feature_table.iloc[train_start_row:train_end_row]
        train_residual_target = residual_target_series.iloc[train_start_row:train_end_row]
        test_features = feature_table.iloc[test_start_row:test_end_row]
        assert np.isfinite(train_residual_target.to_numpy()).all(), "NaN/inf in the training label"
        if train_window_rows is not None:
            assert len(train_features) == train_window_rows, "training window length drifted"



        # ---- fit (fresh model, no warm start, no early stopping) and predict --------------------------------------
        fit_started_at = time.time()
        tree_model = build_regressor(backend, hyperparameters)
        tree_model.fit(train_features.to_numpy(dtype="float64"), train_residual_target.to_numpy(dtype="float64"))
        predicted_residual_for_test_rows = tree_model.predict(test_features.to_numpy(dtype="float64"))
        predicted_residual_for_train_rows = tree_model.predict(train_features.to_numpy(dtype="float64"))
        fit_seconds = time.time() - fit_started_at

        total_gain_per_feature = get_total_gain_per_feature(tree_model, backend, number_of_features)
        train_rmse_if_predicting_zero = float(np.sqrt(np.mean(train_residual_target.to_numpy() ** 2)))
        train_rmse_after_tree = float(np.sqrt(np.mean((train_residual_target.to_numpy() - predicted_residual_for_train_rows) ** 2)))



        # ---- one record per predicted row --------------------------------------------------------------------------

        for batch_position, row_position in enumerate(range(test_start_row, test_end_row)):
            true_target = float(aligned_table["true_target"].iloc[row_position])
            ridge_prediction = float(aligned_table["ridge_prediction"].iloc[row_position])
            predicted_residual = float(predicted_residual_for_test_rows[batch_position])
            hybrid_prediction = ridge_prediction + predicted_residual
            prediction_records.append({
                "session_date": session_date_series.iloc[row_position],
                "fold_id": fold_id,
                "true_target": true_target,
                "ridge_prediction": ridge_prediction,
                "predicted_residual": predicted_residual,
                "hybrid_prediction": hybrid_prediction,
                "ridge_error": true_target - ridge_prediction,         # = the label the tree tried to predict
                "hybrid_error": true_target - hybrid_prediction,
                "last_known_target": float(aligned_table["last_known_target"].iloc[row_position]),
                "n_train_rows": len(train_features),
                "train_start_date": session_date_series.iloc[train_start_row],
                "train_end_date": session_date_series.iloc[train_end_row - 1],
            })


        importance_records.append({"session_date": session_date_series.iloc[test_start_row], "fold_id": fold_id,
                                   **dict(zip(feature_names, total_gain_per_feature.tolist()))})
        diagnostic_records.append({
            "session_date": session_date_series.iloc[test_start_row],
            "fold_id": fold_id,
            "n_train_rows": len(train_features),
            "train_start_date": session_date_series.iloc[train_start_row],
            "train_end_date": session_date_series.iloc[train_end_row - 1],
            "train_target_mean": float(train_residual_target.mean()),
            "train_rmse_predicting_zero": train_rmse_if_predicting_zero,
            "train_rmse_after_tree": train_rmse_after_tree,
            "train_in_sample_r2": 1.0 - (train_rmse_after_tree / train_rmse_if_predicting_zero) ** 2,
            "number_of_trees_fitted": count_fitted_trees(tree_model, backend),
            "number_of_features_used": int((total_gain_per_feature > 0).sum()),
            "predicted_residual_std_on_train": float(np.std(predicted_residual_for_train_rows)),
            "fit_seconds": fit_seconds,
        })


        if fold_id % PROGRESS_PRINT_EVERY_FOLDS == 0:
            elapsed = time.time() - walk_forward_started_at
            print(f"[tree] fold {fold_id + 1:>5,} / {expected_number_of_folds:,} | session {session_date_series.iloc[test_start_row]:%Y-%m-%d} "
                  f"| {elapsed:5.0f}s elapsed | last fit {fit_seconds * 1000:.0f} ms")

        fold_id += 1
        test_start_row += step_rows



    predictions_table = pd.DataFrame(prediction_records)
    importance_table = pd.DataFrame(importance_records)
    diagnostics_table = pd.DataFrame(diagnostic_records)


    assert len(predictions_table) > 0, "no predictions produced"
    assert predictions_table["hybrid_prediction"].notna().all(), "NaN predictions present"
    assert predictions_table["session_date"].is_unique, "a session was predicted more than once"


    if save_outputs:
        save_tree_outputs(predictions_table, importance_table, diagnostics_table, tree_input, backend, hyperparameters,
                          dict(train_window_rows=train_window_rows, min_train_rows=min_train_rows, test_window_rows=test_window_rows,
                               step_rows=step_rows, purge_rows=purge_rows, target_horizon_rows=target_horizon_rows),
                          Path(out_dir) if out_dir else OUTPUT_DIRECTORY)
    print_quick_summary(predictions_table, diagnostics_table)
    return predictions_table





# ============================================================================= Saving and summary



def build_importance_summary(importance_table: pd.DataFrame, feature_names: List[str]) -> pd.DataFrame:
    gains = importance_table[feature_names]
    gain_share_per_fold = gains.div(gains.sum(axis=1).replace(0, np.nan), axis=0)
    return pd.DataFrame({
        "mean_gain_share": gain_share_per_fold.mean(),
        "std_gain_share": gain_share_per_fold.std(),
        "share_of_folds_used": (gains > 0).mean(),
    }).sort_values("mean_gain_share", ascending=False)



def save_tree_outputs(predictions_table, importance_table, diagnostics_table, tree_input: TreeDataset, backend: str,
                      hyperparameters: Dict, geometry: Dict, output_directory: Path) -> None:
    output_directory.mkdir(parents=True, exist_ok=True)
    for file_name, table in (("tree_predictions.csv", predictions_table), ("tree_feature_importance.csv", importance_table),
                             ("tree_fold_diagnostics.csv", diagnostics_table)):
        table.to_csv(output_directory / file_name, index=False)
        print(f"Saved {len(table):,} rows -> {output_directory / file_name}")
    summary = build_importance_summary(importance_table, tree_input.feature_names)
    summary.to_csv(output_directory / "tree_importance_summary.csv")
    run_config = {"backend": backend, "hyperparameters": hyperparameters, "window_geometry": geometry,
                  "feature_names": tree_input.feature_names, "dataset_metadata": tree_input.metadata}
    (output_directory / "tree_run_config.json").write_text(json.dumps(run_config, indent=2, default=str))
    print(f"Saved importance summary and run config -> {output_directory}")



def print_quick_summary(predictions_table: pd.DataFrame, diagnostics_table: pd.DataFrame) -> None:
    """Short sanity summary. The full evaluation (tests, benchmarks, regimes) belongs to the evaluation files."""
    ridge_error = predictions_table["ridge_error"].to_numpy()
    hybrid_error = predictions_table["hybrid_error"].to_numpy()
    rmse_ridge, rmse_hybrid = np.sqrt(np.mean(ridge_error ** 2)), np.sqrt(np.mean(hybrid_error ** 2))
    qlike_ridge = np.mean(np.exp(2 * ridge_error) - 2 * ridge_error - 1)
    qlike_hybrid = np.mean(np.exp(2 * hybrid_error) - 2 * hybrid_error - 1)
    print(f"\n{len(predictions_table):,} out-of-sample sessions "
          f"({predictions_table['session_date'].min():%Y-%m-%d} -> {predictions_table['session_date'].max():%Y-%m-%d})")
    print(f"RMSE   ridge {rmse_ridge:.4f} | hybrid {rmse_hybrid:.4f} | change {100 * (rmse_hybrid / rmse_ridge - 1):+.2f}%")
    print(f"QLIKE  ridge {qlike_ridge:.4f} | hybrid {qlike_hybrid:.4f}")
    print(f"mean in-sample R2 of the tree on its training window: {diagnostics_table['train_in_sample_r2'].mean():.3f} "
          f"(large values with no out-of-sample gain = overfitting) | mean fit time {1000 * diagnostics_table['fit_seconds'].mean():.0f} ms")





# ============================================================================= Standalone run: preprocessing in RAM, then the walk-forward, then save


def main() -> None:
    tree_input = prep_tree.build_tree_dataset()
    run_tree_walk_forward(tree_input)


if __name__ == "__main__":
    main()






