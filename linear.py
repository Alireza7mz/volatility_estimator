



from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge


from config import RESAMPLED_DIR







# ======================================================================================== data loader ====



# 1. Define the path to the daily Parquet files
daily_dir = RESAMPLED_DIR / "time_bars_1d"
files = sorted(daily_dir.glob("EURUSD_*.parquet"))

if not files:
    raise FileNotFoundError(f"No daily files found in {daily_dir}")



# 2. Load all daily files and sort by session_date
df_daily = (
    pd.scan_parquet([f.as_posix() for f in files])
    .sort("session_date")
    .collect()
)


# 3. Take an independent copy to ensure the loaded data remains unmodified
df_daily = df_daily.clone()







# ======================================================================================== CONFIG ====




# --- Rolling-window geometry (units: rows; one row = one session) ---
TRAIN_WINDOW   = 252   # fixed-length rolling window; never expands
STEP_SIZE      = 1     # rows advanced per refit == rows predicted per fit (1 = refit every session)
PURGE_GAP      = 1     # rows skipped between the end of the train window and the test row
TARGET_HORIZON = 1     # target[t] = log(RV) of session t + TARGET_HORIZON (single-session target)

# --- Column names ---
# feature_columns has no default on purpose: the caller must state exactly which features the model sees.
TARGET_COLUMN = "target"
DATE_COLUMN   = "session_date"

# --- Ridge ---
# sklearn minimises ||y - Xw||^2 + alpha * ||w||^2 (the data term is a SUM, not a mean), so the
# effective shrinkage depends on BOTH the window length and the scale of the features. Because this
# file does not scale features, re-tune alpha whenever the upstream preprocessing or TRAIN_WINDOW changes.
RIDGE_ALPHA   = 1.0
FIT_INTERCEPT = True

# --- Outputs ---
PREDICTIONS_PATH  = "ridge_predictions.csv"
COEFFICIENTS_PATH = "ridge_coefficients.csv"




# ======================================================================================== INPUT VALIDATION ====



def validate_and_prepare_input(
    data: pd.DataFrame,
    feature_columns: List[str],
    target_column: str,
    date_column: str,
) -> pd.DataFrame:
    """Return a clean, positionally indexed copy of the input. Fails loudly on structural problems."""
    prepared_data = data.copy()

    # Accept the date either as a regular column or as a named index.
    if date_column not in prepared_data.columns and prepared_data.index.name == date_column:
        prepared_data = prepared_data.reset_index()

    required_columns = [date_column, target_column] + list(feature_columns)
    missing_columns = [column for column in required_columns if column not in prepared_data.columns]
    assert not missing_columns, f"Missing columns: {missing_columns}"

    assert len(feature_columns) > 0, "feature_columns is empty"
    assert len(set(feature_columns)) == len(feature_columns), "Duplicate feature names"
    assert target_column not in feature_columns, "Target listed among the features (direct leakage)"
    reserved_names = {date_column, "fold_id", "intercept"}
    assert not reserved_names & set(feature_columns), (
        f"Feature names collide with output columns: {reserved_names & set(feature_columns)}"
    )

    # Keep only what the model needs, so nothing else can leak into the fit by accident.
    prepared_data = prepared_data[required_columns].reset_index(drop=True)

    assert prepared_data[date_column].is_monotonic_increasing, "Sort by date upstream (ascending)"
    assert prepared_data[date_column].is_unique, "Duplicate session dates"
    model_values = prepared_data[[target_column] + list(feature_columns)].to_numpy(dtype="float64")
    assert np.isfinite(model_values).all(), "NaN/inf in features or target: drop or fix upstream"

    return prepared_data




# ======================================================================================== WALK-FORWARD LOOP ====



def run_ridge_walk_forward(
    data: pd.DataFrame,
    feature_columns: List[str],
    target_column: str = TARGET_COLUMN,
    date_column: str = DATE_COLUMN,
    train_window: int = TRAIN_WINDOW,
    step_size: int = STEP_SIZE,
    purge_gap: int = PURGE_GAP,
    target_horizon: int = TARGET_HORIZON,
    alpha: float = RIDGE_ALPHA,
    fit_intercept: bool = FIT_INTERCEPT,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Rolling walk-forward Ridge. Returns (predictions_df, coefficients_df), one row per predicted session.

    Timeline for the fit at test_idx (positions in the prepared frame):

        train_start_idx ........ train_end_idx - 1 | train_end_idx ... test_idx - 1 | test_idx ...
        |<------ train_window (fixed) ------------>|<------ purge_gap ------------->|<- predicted ->

    Train slice = [train_start_idx, train_end_idx) with train_end_idx = test_idx - purge_gap (exclusive).
    Both ends advance every step: strictly rolling, nothing accumulates.
    """
    assert train_window >= 1 and step_size >= 1 and purge_gap >= 0
    # Purge gap and label overlap: the label of training row r is the vol of session r + target_horizon.
    # We require the LAST training label to be realised strictly before the test session. With a
    # single-session target this is a conservative safeguard (purge_gap = 1); with overlapping
    # multi-session targets it is mandatory, which is why purge_gap must be >= target_horizon.
    assert purge_gap >= target_horizon, "purge_gap must be >= target_horizon to prevent label overlap"

    prepared_data = validate_and_prepare_input(data, feature_columns, target_column, date_column)
    feature_frame = prepared_data[list(feature_columns)]
    target_series = prepared_data[target_column]
    date_series   = prepared_data[date_column]

    n_rows         = len(prepared_data)
    first_test_idx = train_window + purge_gap          # first test row such that train_start_idx == 0
    assert n_rows > first_test_idx, "Not enough rows for one full window + purge gap + test row"

    prediction_rows: List[Dict] = []
    coefficient_rows: List[Dict] = []
    fold_id = 0

    for test_idx in range(first_test_idx, n_rows, step_size):

        test_end_idx    = min(test_idx + step_size, n_rows)    # exclusive end of the rows predicted by this fit
        train_end_idx   = test_idx - purge_gap                 # exclusive
        train_start_idx = train_end_idx - train_window

        # ---- positional leakage guards ----
        assert train_start_idx >= 0
        assert train_end_idx + purge_gap == test_idx, "Purge gap not honoured"
        last_train_label_session = (train_end_idx - 1) + target_horizon
        assert last_train_label_session < test_idx, f"Label overlap with test session at test_idx={test_idx}"

        # ---- slice with pandas: positional and half-open (never .loc) ----
        X_train = feature_frame.iloc[train_start_idx:train_end_idx]
        y_train = target_series.iloc[train_start_idx:train_end_idx]
        X_test  = feature_frame.iloc[test_idx:test_end_idx]

        assert len(X_train) == len(y_train) == train_window, "Window length drifted"
        assert date_series.iloc[train_end_idx - 1] < date_series.iloc[test_idx], "Training data postdates test row"

        # ---- fit a fresh Ridge on this window only (no warm start) and predict ----
        # Features are used exactly as supplied: any scaling was done upstream (and must be causal).
        ridge_model = Ridge(alpha=alpha, fit_intercept=fit_intercept)
        ridge_model.fit(X_train, y_train)
        y_pred_ridge_batch = ridge_model.predict(X_test)

        # Coefficients are in the units of the feature columns as supplied by the caller.
        fitted_intercept = float(ridge_model.intercept_)

        # ---- log one record per predicted session (exactly one when step_size = 1) ----
        for batch_offset, row_idx in enumerate(range(test_idx, test_end_idx)):
            y_true       = float(target_series.iloc[row_idx])
            y_pred_ridge = float(y_pred_ridge_batch[batch_offset])

            # Most recent label fully realised when the forecast for row_idx is made. Saved for
            # downstream evaluation (persistence benchmark, directional hit rate); never used in a fit.
            y_last_known = float(target_series.iloc[row_idx - target_horizon])

            prediction_rows.append({
                date_column:    date_series.iloc[row_idx],
                "y_true":       y_true,
                "y_pred_ridge": y_pred_ridge,
                "residual":     y_true - y_pred_ridge,
                "n_train_rows": len(X_train),
                "fold_id":      fold_id,
                "y_last_known": y_last_known,
            })

            coef_row: Dict = {date_column: date_series.iloc[row_idx], "fold_id": fold_id}
            coef_row.update(dict(zip(feature_columns, ridge_model.coef_.tolist())))
            coef_row["intercept"] = fitted_intercept
            coefficient_rows.append(coef_row)

        fold_id += 1

    predictions_df  = pd.DataFrame(prediction_rows)
    coefficients_df = pd.DataFrame(coefficient_rows)

    assert len(predictions_df) == n_rows - first_test_idx, "Missing out-of-sample rows"
    assert predictions_df["y_pred_ridge"].notna().all(), "NaN predictions present"

    return predictions_df, coefficients_df




# ======================================================================================== SAVE RESULTS ====



def save_results(
    predictions_df: pd.DataFrame,
    coefficients_df: pd.DataFrame,
    predictions_path: str = PREDICTIONS_PATH,
    coefficients_path: str = COEFFICIENTS_PATH,
) -> None:
    """Write both tables to CSV (parent folders are created if needed)."""
    for output_path, table in ((predictions_path, predictions_df), (coefficients_path, coefficients_df)):
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        table.to_csv(output_path, index=False)
        print(f"Saved {len(table):,} rows -> {output_path}")




# ======================================================================================== MAIN ====

def main() -> None:
    # ---- DUMMY INPUT: stands in for the caller's pre-assembled, already-preprocessed daily DataFrame ----
    # In production this frame comes from the upstream pipeline; `target` is already log(RV) of the
    # NEXT session and the features are already scaled causally, so nothing is shifted, engineered
    # or standardized in this file. (The dummy features below are simply ~N(0, 1).)
    random_generator = np.random.default_rng(seed=0)
    n_sessions = 700
    dummy_data = pd.DataFrame({
        "session_date": pd.bdate_range("2021-01-01", periods=n_sessions),
        "log_rs_1d":    random_generator.normal(size=n_sessions),
        "log_rs_5d":    random_generator.normal(size=n_sessions),
        "log_rs_22d":   random_generator.normal(size=n_sessions),
    })
    dummy_data["target"] = (
        0.5 * dummy_data["log_rs_1d"] + 0.3 * dummy_data["log_rs_22d"]
        + random_generator.normal(size=n_sessions)
    )

    feature_columns = ["log_rs_1d", "log_rs_5d", "log_rs_22d"]

    predictions_df, coefficients_df = run_ridge_walk_forward(
        dummy_data,
        feature_columns=feature_columns,
        train_window=252,
        step_size=1,
        purge_gap=1,
        alpha=10.0,
    )
    save_results(predictions_df, coefficients_df)
    print(predictions_df.tail())


if __name__ == "__main__":
    main()
