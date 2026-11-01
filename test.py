




import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error
import json

from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from scipy.stats import pearsonr, spearmanr


import pandas as pd
import numpy as np
from config import MATRICES_DIR





# -----
X = 1
y = 2








# ------------ GPT -------------


# ============================================================================= 1. CONFIGURATION

# Strict rolling-window walk-forward validation.
TRAIN_WINDOW = 252
STEP_SIZE = 1
PURGE_GAP = 1


# Chronological validation split used exclusively to select boosting rounds.
VALIDATION_FRACTION = 0.20
MIN_VALIDATION_SIZE = 25


# LightGBM early-stopping configuration.
MAX_BOOST_ROUNDS = 1500
EARLY_STOPPING_ROUNDS = 50


# Reproducibility.
RANDOM_STATE = 42

# Assumption: X and y are already aligned, cleaned, and ordered chronologically.
# Target: log realized volatility.
# Feature engineering and target construction are intentionally omitted.




# ============================================================================= 2. LIGHTGBM PARAMETERS


LGBM_PARAMS = {
    "objective": "regression",
    "metric": "rmse",

    # Control tree complexity for noisy financial observations.
    "boosting_type": "gbdt",
    "max_depth": 3,
    "num_leaves": 7,
    "min_child_samples": 25,
    "min_child_weight": 1e-3,
    "min_split_gain": 0.01,

    # Conservative boosting and stochastic regularization.
    "learning_rate": 0.02,
    "subsample": 0.80,
    "subsample_freq": 1,
    "colsample_bytree": 0.80,
    "max_bin": 63,

    # L1/L2 regularization.
    "reg_alpha": 0.50,
    "reg_lambda": 5.00,

    # Deterministic CPU execution.
    "random_state": RANDOM_STATE,
    "random_state": RANDOM_STATE,
    "deterministic": True,
    "force_col_wise": True,
    "n_jobs": -1,
    "verbosity": -1,
}

# One estimator object is reused. Every fit starts a fresh Booster because
# init_model is never supplied; previous folds are not carried forward.
model = lgb.LGBMRegressor(
    **LGBM_PARAMS,
    n_estimators=MAX_BOOST_ROUNDS,
)



# ============================================================================= 3. INPUT NORMALIZATION AND VALIDATION



def to_pandas_frame(data) -> pd.DataFrame:
    """Normalize pandas, Polars, or array-like features to a pandas DataFrame."""
    if isinstance(data, pd.DataFrame):
        return data.copy()

    if hasattr(data, "to_pandas"):
        converted = data.to_pandas()
        if isinstance(converted, pd.Series):
            converted = converted.to_frame()
        if isinstance(converted, pd.DataFrame):
            return converted

    return pd.DataFrame(data)





def to_pandas_target(data, index: pd.Index) -> pd.Series:
    """Normalize a one-dimensional target while preserving available indices."""
    if isinstance(data, pd.Series):
        target = data.copy()
    elif isinstance(data, pd.DataFrame):
        if data.shape[1] != 1:
            raise ValueError("y must contain exactly one target column.")
        target = data.iloc[:, 0].copy()
    elif hasattr(data, "to_pandas"):
        converted = data.to_pandas()
        if isinstance(converted, pd.DataFrame):
            if converted.shape[1] != 1:
                raise ValueError("y must contain exactly one target column.")
            target = converted.iloc[:, 0].copy()
        else:
            target = pd.Series(np.asarray(converted).reshape(-1), index=index)
    else:
        target = pd.Series(np.asarray(data).reshape(-1), index=index)

    if len(target) != len(index):
        raise ValueError("X and y must contain the same number of observations.")

    return target





X_df = to_pandas_frame(X)
y_series = to_pandas_target(y, X_df.index)

if X_df.empty or X_df.shape[1] == 0:
    raise ValueError("X must contain at least one observation and one feature.")

if not X_df.index.equals(y_series.index):
    raise ValueError(
        "X and y indices must match exactly and in chronological order. "
        "Align them before running walk-forward validation."
    )

if X_df.columns.has_duplicates:
    raise ValueError("X contains duplicate feature column names.")



# Ensure feature names are compatible with LightGBM.
feature_names = X_df.columns.map(str)
if feature_names.has_duplicates:
    raise ValueError(
        "Feature names must remain unique after conversion to strings."
    )
X_df.columns = feature_names





# LightGBM can natively handle NaN feature values, but not positive/negative
# infinity. No imputation or other feature transformations are performed here.
try:
    X_values = X_df.to_numpy(dtype=np.float64, copy=True)
except (TypeError, ValueError) as exc:
    raise TypeError("X must contain numeric features only.") from exc

if np.isinf(X_values).any():
    raise ValueError("X contains infinite values; clean these before training.")

X_df = pd.DataFrame(
    X_values,
    index=X_df.index,
    columns=X_df.columns,
)

try:
    y_values = y_series.to_numpy(dtype=np.float64, copy=True)
except (TypeError, ValueError) as exc:
    raise TypeError("y must contain numeric target values.") from exc

if not np.isfinite(y_values).all():
    raise ValueError("y contains NaN or infinite values; clean the target first.")

y_series = pd.Series(y_values, index=X_df.index, name=y_series.name)

n_samples = len(X_df)



FIRST_TEST_IDX = TRAIN_WINDOW + PURGE_GAP

if n_samples <= FIRST_TEST_IDX:
    raise ValueError(
        f"Insufficient observations: at least {FIRST_TEST_IDX + 1} "
        f"are required for TRAIN_WINDOW={TRAIN_WINDOW} "
        f"and PURGE_GAP={PURGE_GAP}."
    )

# The validation tail is strictly chronological. One additional observation
# is excluded between the internal fitting sample and validation sample.
VALIDATION_SIZE = max(
    MIN_VALIDATION_SIZE,
    int(np.ceil(TRAIN_WINDOW * VALIDATION_FRACTION)),
)
VALIDATION_START = TRAIN_WINDOW - VALIDATION_SIZE
INNER_TRAIN_END = VALIDATION_START - PURGE_GAP

if INNER_TRAIN_END < max(100, 2 * LGBM_PARAMS["num_leaves"]):
    raise ValueError(
        "The internal training sample is too small for the configured "
        "window, validation fraction, and purge gap."
    )











# ============================================================================= 4. STRICT ROLLING WALK-FORWARD LOOP


oos_predictions = []
best_iterations = []
test_positions = []



for test_idx in range(FIRST_TEST_IDX, n_samples, STEP_SIZE,):


    # -------------------------------------------------------------------------
    # A. Outer rolling window.
    #
    # For test index t:
    #   Training rows: [t - PURGE_GAP - TRAIN_WINDOW, t - PURGE_GAP)
    #   Purged rows:   [t - PURGE_GAP, t)
    #   Test row:      t
    #
    # With PURGE_GAP=1, row t-1 is excluded from the outer training sample.
    # The training window always contains exactly TRAIN_WINDOW observations.
    # -------------------------------------------------------------------------



    train_start = test_idx - PURGE_GAP - TRAIN_WINDOW
    train_end = test_idx - PURGE_GAP

    X_train = X_df.iloc[train_start:train_end]
    y_train = y_series.iloc[train_start:train_end]

    X_test = X_df.iloc[[test_idx]]


    if len(X_train) != TRAIN_WINDOW:
        raise RuntimeError("Rolling training window has an unexpected length.")




    # -------------------------------------------------------------------------
    # B. Inner chronological split for early stopping.
    #
    # Early stopping must not evaluate on observations used to fit the
    # candidate model. A separate internal purge gap protects against
    # overlapping forward-looking labels.
    # -------------------------------------------------------------------------

    X_inner_train = X_train.iloc[:INNER_TRAIN_END]
    y_inner_train = y_train.iloc[:INNER_TRAIN_END]

    X_validation = X_train.iloc[VALIDATION_START:]
    y_validation = y_train.iloc[VALIDATION_START:]

    if len(X_validation) != VALIDATION_SIZE:
        raise RuntimeError("Internal validation window has an unexpected length.")

    # Reset the estimator's boosting-round limit for each fresh candidate fit.
    # Do not pass init_model: every rolling fold starts from scratch.
    model.set_params(n_estimators=MAX_BOOST_ROUNDS)

    model.fit(
        X_inner_train,
        y_inner_train,
        eval_set=[(X_validation, y_validation)],
        eval_metric="rmse",
        callbacks=[
            lgb.early_stopping(
                stopping_rounds=EARLY_STOPPING_ROUNDS,
                first_metric_only=True,
                verbose=False,
            ),
            lgb.log_evaluation(period=0),
        ],
    )

    selected_iteration = getattr(model, "best_iteration_", None)

    if selected_iteration is None or selected_iteration < 1:
        selected_iteration = MAX_BOOST_ROUNDS

    selected_iteration = int(
        np.clip(selected_iteration, 1, MAX_BOOST_ROUNDS)
    )




    # -------------------------------------------------------------------------
    # C. Refit using the complete outer rolling window.
    #
    # The internal validation sample selects only the number of boosting
    # rounds. All 252 outer training observations are then used for the final
    # model, with the selected number of rounds fixed in advance.
    # -------------------------------------------------------------------------

    model.set_params(n_estimators=selected_iteration)

    model.fit(
        X_train,
        y_train,
    )

    # Predict exactly one observation at the current test position.
    prediction = float(
        model.predict(
            X_test,
            num_iteration=selected_iteration,
            validate_features=True,
        )[0]
    )

    oos_predictions.append(prediction)
    best_iterations.append(selected_iteration)
    test_positions.append(test_idx)









# ============================================================================= 5. AGGREGATE OUT-OF-SAMPLE PREDICTIONS



test_positions_array = np.asarray(test_positions, dtype=np.int64)
predictions_array = np.asarray(oos_predictions, dtype=np.float64)
actuals_array = y_values[test_positions_array]

oos_predictions = pd.DataFrame(
    {
        "actual": actuals_array,
        "prediction": predictions_array,
        "best_iteration": np.asarray(best_iterations, dtype=np.int64),
    },
    index=X_df.index[test_positions_array],
)

oos_predictions.index.name = X_df.index.name

if oos_predictions.empty:
    raise RuntimeError("No out-of-sample predictions were generated.")

if not np.isfinite(oos_predictions[["actual", "prediction"]].to_numpy()).all():
    raise RuntimeError("Out-of-sample results contain non-finite values.")





# ============================= 6. EVALUATION METRICS


actual = oos_predictions["actual"].to_numpy(dtype=np.float64)
predicted = oos_predictions["prediction"].to_numpy(dtype=np.float64)

errors = predicted - actual




















































# ===================================== Deepseek ==============================================================================



"""
Walk-Forward Validation for LightGBM Volatility Prediction on Volume Buckets.
Strict rolling window (NOT expanding), with purge gap to prevent label leakage.
"""

import numpy as np
import pandas as pd
import lightgbm as lgb
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import mean_squared_error, mean_absolute_error
import warnings
warnings.filterwarnings("ignore")




# ============================================================================= # 1. PARAMETER BLOCK


PARAMS = {
    # --- Walk-forward structure ---
    "train_window": 252,   # rolling lookback of records (bars)
    "step_size":    1,     # predict 1 step ahead per iteration
    "purge_gap":    1,     # skip N samples between train end and test start
                           # (prevents overlap of forward-looking label windows)

    # --- LightGBM: tuned for noisy financial series (anti-overfit) ---
    "lgb": {
        "objective":        "regression",       # L2 on log-RV
        "metric":           "rmse",
        "boosting_type":    "gbdt",
        "learning_rate":    0.01,               # low LR + early stopping
        "num_leaves":       15,                 # keep shallow; complement max_depth
        "max_depth":        4,                  # shallow trees for low SNR data
        "min_data_in_leaf": 30,                 # heavy regularisation on leaves
        "min_gain_to_split": 0.0,
        "feature_fraction": 0.7,                # colsample_bytree
        "bagging_fraction": 0.7,                # subsample
        "bagging_freq":     1,
        "lambda_l1":        0.1,
        "lambda_l2":        1.0,
        "max_bin":          127,                # fewer bins = smoother splits
        "verbosity":        -1,
        "seed":             42,
        "deterministic":    True,
        "force_row_wise":   True,               # avoid threading non-determinism
    },
    # Early stopping: we hold out the last k *training* rows inside each
    # rolling window as an internal validation set. NOT from the future.
    "early_stopping_rounds": 30,
    "internal_val_frac":     0.15,              # fraction of train used for ES
    "num_boost_round":       2000,
}




# ============================================================================= 2. WALK-FORWARD ROLLING LOOP



def walk_forward_validate(
    X: pd.DataFrame,
    y: pd.Series,
    params: dict = PARAMS,
) -> pd.DataFrame:
    """
    Strict rolling-window walk-forward validation.

    Returns a DataFrame indexed by the *test* timestamps containing:
        y_true, y_pred, model (LightGBM Booster), n_train, best_iter.
    """
    assert len(X) == len(y), "X and y must be aligned in length."
    assert X.index.equals(y.index), "X and y must share the same index."

    tw      = params["train_window"]
    step    = params["step_size"]
    purge   = params["purge_gap"]
    es_r    = params["early_stopping_rounds"]
    val_fr  = params["internal_val_frac"]
    n_round = params["num_boost_round"]
    lgb_p   = params["lgb"]

    n = len(X)
    # First test index = train_window + purge (need full window + gap before predict)
    first_test = tw + purge
    if first_test >= n:
        raise ValueError(
            f"Not enough data: n={n}, need > train_window+purge={first_test}."
        )

    results = []
    feature_names = list(X.columns)

    # Materialise numpy views once; slicing is O(1) and avoids pandas overhead
    X_vals = X.values
    y_vals = y.values
    idx    = X.index

    for t in range(first_test, n, step):
        # ---- 1) Training slice: [t - purge - tw, t - purge) ----
        train_end   = t - purge                 # exclusive
        train_start = train_end - tw            # inclusive
        if train_start < 0:
            continue                            # shouldn't happen w/ first_test guard

        X_tr_full = X_vals[train_start:train_end]
        y_tr_full = y_vals[train_start:train_end]

        # ---- 2) Internal hold-out for early stopping (chronological split) ----
        n_val   = max(int(len(X_tr_full) * val_fr), 20)
        n_fit   = len(X_tr_full) - n_val
        X_fit, y_fit = X_tr_full[:n_fit], y_tr_full[:n_fit]
        X_val, y_val = X_tr_full[n_fit:], y_tr_full[n_fit:]

        dtrain = lgb.Dataset(X_fit, label=y_fit, feature_name=feature_names,
                             free_raw_data=True)
        dvalid = lgb.Dataset(X_val, label=y_val, reference=dtrain,
                             feature_name=feature_names, free_raw_data=True)

        # ---- 3) Fit with early stopping on internal (in-window) validation ----
        booster = lgb.train(
            lgb_p,
            dtrain,
            num_boost_round=n_round,
            valid_sets=[dvalid],
            valid_names=["internal_val"],
            callbacks=[
                lgb.early_stopping(es_r, verbose=False),
                lgb.log_evaluation(period=0),
            ],
        )

        # ---- 4) Predict the single next step: index t ----
        x_test = X_vals[t : t + step]           # shape (step, n_features)
        preds  = booster.predict(x_test, num_iteration=booster.best_iteration)

        # ---- 5) Store results ----
        for k in range(len(preds)):
            j = t + k
            if j >= n:
                break
            results.append({
                "timestamp": idx[j],
                "y_true":    float(y_vals[j]),
                "y_pred":    float(preds[k]),
                "n_train":   len(X_tr_full),
                "best_iter": int(booster.best_iteration),
            })

    return pd.DataFrame(results).set_index("timestamp")




# ============================================================================= # 3. EVALUATION METRICS



def evaluate_forecast(results: pd.DataFrame) -> dict:
    """Compute IC (Pearson & Spearman), RMSE, MAE, and directional hit rate."""
    y_true = results["y_true"].to_numpy()
    y_pred = results["y_pred"].to_numpy()

    # Guard: drop any NaNs (shouldn't exist, but be defensive in production)
    mask = np.isfinite(y_true) & np.isfinite(y_pred)
    y_true, y_pred = y_true[mask], y_pred[mask]

    ic_pearson  = pearsonr(y_true, y_pred)[0]
    ic_spearman = spearmanr(y_true, y_pred)[0]
    rmse        = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    mae         = float(mean_absolute_error(y_true, y_pred))

    # Directional accuracy on FIRST DIFFERENCES (forecast change vs. actual change)
    # This is the meaningful hit rate for a level forecast of log-RV.
    d_true = np.diff(y_true)
    d_pred = np.diff(y_pred)
    hit_rate = float(np.mean(np.sign(d_true) == np.sign(d_pred))) if len(d_true) else np.nan

    return {
        "n_observations": int(mask.sum()),
        "IC_Pearson":     float(ic_pearson),
        "IC_Spearman":    float(ic_spearman),
        "RMSE":           rmse,
        "MAE":            mae,
        "HitRate_diff":   hit_rate,
    }





# ============================================================================= # USAGE

if __name__ == "__main__":
    # X: pd.DataFrame of features indexed by time
    # y: pd.Series   of log realized volatility, same index
    # results = walk_forward_validate(X, y, PARAMS)
    # metrics = evaluate_forecast(results)
    # print(pd.Series(metrics))
    pass




# Key quant-level design notes baked into the code:

# Purge gap is applied before the test point (train ends at t - purge), 
# so any forward-looking label overlap in the last training sample cannot leak into the prediction at t.



# Internal early-stopping validation is carved chronologically from the tail of the training window — 
# never from the future — so early stopping does not contaminate the walk-forward test set.



# Rolling (not expanding) slice: train_end - train_start == train_window at every step.

# Efficiency: NumPy views (X.values, y.values) are sliced rather than going through pandas per-iteration; 
# the lightgbm.Dataset objects are rebuilt each step (required for correctness), but the model is not re-instantiated via a slow Python-level factory.



# Determinism: seed, deterministic=True, force_row_wise=True for reproducible production runs.

# Hit rate is computed on first differences — the correct notion of directional accuracy for a level forecast of log-RV; 
# a naive level-sign hit rate would be trivially inflated because log-RV is typically positive.






















# ---------------------------------------------------------------------------------- deepseek prelight demo -------------------





# ============================================================================= # 1. VALIDATION & CONVERSION


# --- تابع کمکی برای تبدیل ورودی‌های پانداس/پولارس به پانداس (برای چک کردن ایندکس) ---
def ensure_pandas(data, name="Data") -> pd.DataFrame:
    if isinstance(data, pd.DataFrame):
        return data.copy()
    if hasattr(data, "to_pandas"):
        return data.to_pandas().copy()
    # اگر از قبل Numpy است، به پانداس تبدیل می‌کنیم تا بتوانیم ایندکس را چک کنیم
    return pd.DataFrame(data)



# ۱. تبدیل به پانداس برای بررسی ساختار
X_df = ensure_pandas(X, "X")
y_df = ensure_pandas(y, "y")

if isinstance(y_df, pd.Series):
    y_df = y_df.to_frame()



# ۲. چک کردن خالی نبودن
if X_df.empty or y_df.empty:
    raise ValueError("X or y is empty. Check your data pipeline.")



# ۳. چک کردن تعداد ستون‌های تارگت
if y_df.shape[1] != 1:
    raise ValueError(f"y must contain exactly 1 column, got {y_df.shape[1]}.")



# ۴. حیاتی‌ترین چک: هم‌راستایی ایندکس‌ها (جلوگیری از نشت داده)
# اگر ایندکس‌ها یکی نباشند، مدل در حلقه‌ی Walk-Forward داده‌های اشتباهی را با هم مقایسه می‌کند.
if not X_df.index.equals(y_df.index):
    raise ValueError(
        "Index mismatch between X and y! "
        "Make sure features and target are aligned chronologically."
    )


# ۵. چک کردن نام ستون‌ها (تکراری نباشد)
if X_df.columns.has_duplicates:
    raise ValueError("X contains duplicate feature column names.")



# ============================================================================= # 2. CONVERSION TO NUMPY (The High-Speed Engine)


# تبدیل X به آرایه‌ی پیوسته‌ی Numpy با نوع float32 (بهینه برای LightGBM)
try:
    X_np = np.ascontiguousarray(X_df.to_numpy(dtype=np.float32, copy=True))
except (TypeError, ValueError) as exc:
    raise TypeError("X must contain numeric features only.") from exc

# بررسی اینفینیتی در فیچرها (LightGBM با inf مشکل دارد، اما با NaN مشکلی ندارد)
if np.isinf(X_np).any():
    raise ValueError("X contains infinite values. Clean them before training.")

# تبدیل y به آرایه‌ی Numpy با نوع float64 (برای دقت بالای تارگت)
try:
    # y_df.iloc[:, 0] ستون اول را انتخاب می‌کند (چون بالاتر مطمئن شدیم فقط یک ستون است)
    y_np = np.asarray(y_df.iloc[:, 0].to_numpy(dtype=np.float64, copy=True))
except (TypeError, ValueError) as exc:
    raise TypeError("y must contain numeric target values.") from exc

# بررسی NaN و Inf در تارگت (حیاتی! چون نوسان لگاریتمی هرگز نباید NaN باشد)
if not np.isfinite(y_np).all():
    raise ValueError("y contains NaN or infinite values. Clean the target first.")



# ============================================================================= # 3. PRE-FLIGHT CHECKS (تخصیص حافظه و محاسبات اولیه)

n_samples, n_features = X_np.shape
assert len(y_np) == n_samples, "X / y length mismatch"

FIRST_TEST_IDX = TRAIN_WINDOW + PURGE_GAP
if n_samples <= FIRST_TEST_IDX:
    raise ValueError(
        f"Insufficient data: at least {FIRST_TEST_IDX + 1} rows required for "
        f"TRAIN_WINDOW={TRAIN_WINDOW} and PURGE_GAP={PURGE_GAP}."
    )

# تخصیص حافظه‌ی از پیش (Pre-allocation) برای سرعت بیشتر
pred = np.full(n_samples, np.nan)
anchor = np.full(n_samples, np.nan)
best_iters = []

# نگه داشتن ایندکس اصلی برای ذخیره‌سازی در مرحله‌ی خروجی
time_index = X_df.index


