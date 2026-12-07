


from __future__ import annotations

from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

from config import MODEL_DATA_DIR
from .prep_linear import RidgeFold, iter_ridge_folds, load_ridge_dataset




"""
Ridge walk-forward model.

Consumes the standardized, in-RAM folds produced by ridge_preprocessing.iter_ridge_folds. The window
geometry (train window, test window, step, purge) and the standardization live ONLY in that file:
this file fits one Ridge per fold, predicts the fold's test rows, and saves the results.

    ridge_preprocessing.py  ->  Iterable[RidgeFold]  ->  run_ridge_walk_forward  ->  save_results
"""




# ======================================================================================== CONFIG ====


# sklearn minimises ||y - Xw||^2 + alpha * ||w||^2 (the data term is a SUM, not a mean), so the effective
# shrinkage depends on the training window length. Features arrive standardized per fold, so alpha is
# now comparable across features; re-tune it whenever TRAIN_WINDOW changes.


RIDGE_ALPHA   = 100
FIT_INTERCEPT = True

# target[t] = log(vol) of session t + TARGET_HORIZON. Used only by the label-overlap guard below.
TARGET_HORIZON = 1


DATE_COLUMN        = "session_date"

PREDICTIONS_PATH   = MODEL_DATA_DIR /"ridge_predictions.csv"
COEFFICIENTS_PATH  = MODEL_DATA_DIR /"ridge_coefficients.csv"



# ======================================================================================== FOLD GUARDS ====



def check_fold(fold: RidgeFold, reference_features: List[str], check_scaling: bool, scaling_tol: float = 1e-6) -> None:


    """Light but essential guards, run before every fit."""
    assert list(fold.features) == reference_features, "Feature list changed between folds"


    n_train, n_features = fold.X_train.shape
    assert n_features == len(fold.features) == fold.X_test.shape[1], "Feature dimension mismatch"
    assert len(fold.y_train) == n_train, "X_train / y_train length mismatch"
    assert len(fold.y_test) == len(fold.X_test) == len(fold.test_dates) > 0, "Empty or inconsistent test block"


    for name in ("X_train", "y_train", "X_test", "y_test"):
        assert np.isfinite(getattr(fold, name)).all(), f"NaN/inf in {name} (fold {fold.fold_id})"


    # Time order and purge.
    assert fold.train_dates[-1] < fold.test_dates[0], f"Training data postdates the test row (fold {fold.fold_id})"
    assert fold.train_idx[-1] < fold.test_idx[0], "Train and test rows overlap"
    purge_rows = int(fold.test_idx[0] - fold.train_idx[-1] - 1)
    # The label of training row r is realised at the end of session r + TARGET_HORIZON. The forecast for the test
    # row is made at the end of its own session, so r + horizon <= test row  <=>  purge >= horizon - 1.
    assert purge_rows >= TARGET_HORIZON - 1, "Label overlap: increase PURGE in ridge_preprocessing"


    # The standardization window must be this training window: z-scored training columns have mean 0.
    # Switch off if NO_SCALE_COLS or Z_CLIP are used in the preprocessing.
    if check_scaling:
        assert np.abs(fold.X_train.mean(axis=0)).max() < scaling_tol, (
            f"Training block is not standardized with its own window (fold {fold.fold_id})"
        )


# ======================================================================================== WALK-FORWARD ====




def run_ridge_walk_forward(
    folds: Iterable[RidgeFold],
    alpha: float = RIDGE_ALPHA,
    fit_intercept: bool = FIT_INTERCEPT,
    check_scaling: bool = True,
    date_column: str = DATE_COLUMN,
) -> Tuple[pd.DataFrame, pd.DataFrame]:

    """
    One fresh Ridge per fold (no warm start), fitted on fold.X_train / fold.y_train, predicting fold.X_test.
    Returns (predictions_df, coefficients_df), one row per predicted session.

    session_date is the date of the forecast origin (the row whose features were used); the target is the
    volatility of the session after it. Coefficients are per one standard deviation of the feature inside the
    fold's training window.
    """
    prediction_rows: List[Dict] = []
    coefficient_rows: List[Dict] = []
    reference_features: Optional[List[str]] = None
    n_folds = 0



    for fold in folds:

        if reference_features is None:
            reference_features = list(fold.features)
        check_fold(fold, reference_features, check_scaling)

        ridge_model = Ridge(alpha=alpha, fit_intercept=fit_intercept)
        ridge_model.fit(fold.X_train, fold.y_train)
        y_pred_batch = ridge_model.predict(fold.X_test)
        coefficients = dict(zip(fold.features, ridge_model.coef_.tolist()))
        intercept = float(ridge_model.intercept_)

        train_start, train_end = pd.Timestamp(fold.train_dates[0]), pd.Timestamp(fold.train_dates[-1])


        for j in range(len(fold.test_dates)):
            test_date = pd.Timestamp(fold.test_dates[j])
            y_true = float(fold.y_test[j])
            y_pred = float(y_pred_batch[j])


            prediction_rows.append({
                date_column:       test_date,
                "fold_id":         fold.fold_id,
                "y_true":          y_true,
                "y_pred_ridge":    y_pred,
                "residual":        y_true - y_pred,
                "n_train_rows":    len(fold.X_train),
                "y_last_known":    float(fold.y_last_known[j]),
                "train_start":     train_start,
                "train_end":       train_end,
            })


            coefficient_rows.append({date_column: test_date, "fold_id": fold.fold_id, **coefficients, "intercept": intercept})
        n_folds += 1

    assert n_folds > 0, "No folds received"
    predictions_df = pd.DataFrame(prediction_rows)
    coefficients_df = pd.DataFrame(coefficient_rows)

    assert predictions_df["y_pred_ridge"].notna().all(), "NaN predictions present"
    assert predictions_df[date_column].is_unique, "A session was predicted more than once"
    return predictions_df, coefficients_df




# ======================================================================================== REPORT / SAVE ====



def quick_summary(predictions_df: pd.DataFrame) -> None:

    """RMSE of the ridge forecast vs the persistence benchmark (last realised target)."""

    d             = predictions_df.dropna(subset=["y_last_known"])
    rmse_ridge    = float(np.sqrt(np.mean((d["y_true"] - d["y_pred_ridge"]) ** 2)))
    rmse_persist  = float(np.sqrt(np.mean((d["y_true"] - d["y_last_known"]) ** 2)))

    print(f"{len(predictions_df):,} out-of-sample sessions | RMSE ridge {rmse_ridge:.4f} | "
          f"RMSE persistence {rmse_persist:.4f} | bias {float(predictions_df['residual'].mean()):+.4f}")




def save_results(
    predictions_df     : pd.DataFrame,
    coefficients_df    : pd.DataFrame,
    predictions_path   : str = PREDICTIONS_PATH,
    coefficients_path  : str = COEFFICIENTS_PATH,
) -> None:
    """Write both tables to CSV (parent folders are created if needed). The only thing saved to disk."""

    for output_path, table in ((predictions_path, predictions_df), (coefficients_path, coefficients_df)):
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        table.to_csv(output_path, index=False)
        print(f"Saved {len(table):,} rows -> {output_path}")



# ======================================================================================== MAIN ====



def main() -> None:
    # Whitelist overrides are optional: load_ridge_dataset(extra=["jshare_d"], drop=["har_q"])
    data, features = load_ridge_dataset()

    # Window geometry and standardization come from ridge_preprocessing (TRAIN_WINDOW, TEST_WINDOW, STEP, PURGE, ...).
    folds = iter_ridge_folds(data, features)

    predictions_df, coefficients_df = run_ridge_walk_forward(folds)
    quick_summary(predictions_df)
    save_results(predictions_df, coefficients_df)


if __name__ == "__main__":
    main()


