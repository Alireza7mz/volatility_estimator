



import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error
import json

from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from scipy.stats import pearsonr, spearmanr


from config import RESAMPLED_DIR


OUTPUT_PATH       = "oos_predictions.csv"






# ============================================================================= Data loader


buckets_dir = RESAMPLED_DIR / "volume_buckets_dynamic_150000M"
parquet_files = sorted([f.as_posix() for f in buckets_dir.glob("*.parquet")])
df = pd.concat([pd.read_parquet(f) for f in parquet_files], ignore_index=True)
df = df.sort_values("bar_id").reset_index(drop=True)



# ============================================================================= features_df Dataframe


# Data frame
features_df = pd.DataFrame()

# bar_id index
if "bar_id" in df.columns:
  features_df["bar_id"] = df["bar_id"]



# =============================================================================  Target 



# (Target Definition) ---

features_df['target_next_rs'] = features_df['log_rs_1d'].shift(-1)




# =============================================================================  Feature Selection 



# 1. Prepare the final DataFrame for the model (drop NaNs originating from shifts and rolling windows)
model_df = features_df.dropna().copy()


# --- Explicit feature selection (Whitelist Approach) ---
# Whenever a new feature is created, add its name to this list
feature_cols = [
    'log_rs_1d',
    'log_rs_5d',
    'log_rs_22d',
]


# Define the new target column (forecasting the volatility of the next record)
target_col = 'target_next_rs'


# Matrices
X = model_df[feature_cols]
y = model_df[target_col]




# ============================================================================= 1. CONFIGURATION 


TRAIN_WINDOW      = 250    # fixed-length rolling window (rows); never expands
STEP_SIZE         = 1      # rows advanced per refit == rows predicted per fit (1 = strict 1-step-ahead)
PURGE_GAP         = 1      # rows dropped between the train window and the test row
INNER_PURGE       = 1      # rows dropped between inner-train and inner-validation (early stopping)
TARGET_HORIZON    = 1      # y[t] is the realised vol of bar t + TARGET_HORIZON (y already shifted by -1)


VAL_FRAC          = 0.20   # chronological tail of each window used for early stopping
EARLY_STOP_ROUNDS = 50
MAX_BOOST_ROUNDS  = 1000
MIN_BOOST_ROUNDS  = 10     # floor on rounds: guards against best_iter ~ 1-2 when the window is pure noise
REFIT_FULL_WINDOW = True   # True: refit on all 250 rows with best_iter; False: reuse the early-stopped model
IMPORTANCE_TYPE   = "gain" # "gain" or "split"
SEED              = 42



# ============================================================================= 2. PARAMETER BLOCK


LGB_PARAMS = {
    "objective":               "regression",   # swap to "huber" if the target has heavy tails
    "metric":                  "l2",
    "boosting_type":           "gbdt",
    "learning_rate":           0.02,
    "max_depth":               3,
    "num_leaves":              7,              # <= 2**max_depth - 1
    "min_data_in_leaf":        20,
    "min_sum_hessian_in_leaf": 1e-3,
    "feature_fraction":        0.7,
    "bagging_fraction":        0.7,
    "bagging_freq":            1,
    "lambda_l1":               0.1,
    "lambda_l2":               10.0,
    "min_gain_to_split":       0.0,
    "max_bin":                 63,
    "extra_trees":             True,
    "seed":                    SEED,
    "deterministic":           True,
    "force_row_wise":          True,
    "num_threads":             1,              # 250 rows: threading overhead > gain
    "verbosity":               -1,
}




# ============================================================================= 3. PRE-FLIGHT CHECKS 
# (all positional; nothing here touches the model)



# y = shift(-1) leaves NaN on the final row (its target bar does not exist yet). Drop it explicitly.
if pd.isna(y.iloc[-1]):
    X, y = X.iloc[:-1], y.iloc[:-1]
    print("Dropped trailing row with NaN target (artifact of shift(-1)).")

assert len(X) == len(y), "X / y length mismatch"
assert X.index.equals(y.index), "X / y index mismatch -> misaligned rows"
assert X.index.is_monotonic_increasing, "Index must be chronologically sorted (non-strict: duplicate timestamps OK)"
assert np.isfinite(y.to_numpy(dtype="float64")).all(), "Target contains NaN/inf"



n_samples        = len(X)
FIRST_TEST       = TRAIN_WINDOW + PURGE_GAP          # = 251 -> first window is rows [0, 250)
assert n_samples > FIRST_TEST, "Not enough rows for one full window + purge + test row"


feature_names = [str(c) for c in X.columns]



# Inner chronological split used ONLY for early stopping (window-relative positions):
#   [ inner-train : n_fit ][ INNER_PURGE ][ inner-val : n_val ]  ==  TRAIN_WINDOW

n_val = max(int(round(TRAIN_WINDOW * VAL_FRAC)), 10)           # 50
n_fit = TRAIN_WINDOW - n_val - INNER_PURGE                     # 201
assert n_fit >= 3 * LGB_PARAMS["min_data_in_leaf"], "Inner-train too small for min_data_in_leaf"

# Last inner-train label is the vol of bar (n_fit-1)+H; it must resolve strictly before the first inner-val row.
assert (n_fit - 1) + TARGET_HORIZON < n_fit + INNER_PURGE, "Inner split: label overlap (raise INNER_PURGE)"




# ============================================================================= 4. WALK-FORWARD ROLLING LOOP



records = []



for test_idx in range(FIRST_TEST, n_samples, STEP_SIZE):


    train_end    =  test_idx - PURGE_GAP
    train_start  =  test_idx - TRAIN_WINDOW - PURGE_GAP
    test_batch_end =  min(test_idx + STEP_SIZE, n_samples)



    # ---- positional leakage guards -----------------------------------------------------------------


    assert train_start >= 0
    assert train_end + PURGE_GAP == test_idx, "Purge gap not honoured"

    last_label_bar = (train_end - 1) + TARGET_HORIZON
    assert last_label_bar < test_idx, f"Label overlap with test bar at test_idx={test_idx}"



    X_window = X.iloc[train_start:train_end]    # positional, half-open (never .loc)
    y_window = y.iloc[train_start:train_end]


    assert len(X_window) == len(y_window) == TRAIN_WINDOW, "Window length drifted"
    assert X_window.index[-1] <= X.index[test_idx], "Training data postdates test row"   # <= tolerates duplicate stamps


    # ---- (a) early-stopping fit: inner-train -> purge -> inner-val --------------------------------


    X_fit = X_window.iloc[:n_fit]
    y_fit = y_window.iloc[:n_fit]
    
    X_val = X_window.iloc[n_fit + INNER_PURGE:]
    y_val = y_window.iloc[n_fit + INNER_PURGE:]


    assert len(X_fit) + INNER_PURGE + len(X_val) == TRAIN_WINDOW

    d_fit = lgb.Dataset(X_fit, label=y_fit)
    d_val = lgb.Dataset(X_val, label=y_val, reference=d_fit)      # reuse train bin mappers


    booster = lgb.train(
        LGB_PARAMS,
        d_fit,
        num_boost_round=MAX_BOOST_ROUNDS,
        valid_sets=[d_val],
        callbacks=[lgb.early_stopping(EARLY_STOP_ROUNDS, verbose=False)],
    )

    es_iter   = booster.best_iteration if booster.best_iteration > 0 else booster.current_iteration()
    best_iter = max(es_iter, MIN_BOOST_ROUNDS)              # value actually used downstream and exported



    # ---- (b) refit on the FULL window with a fixed number of rounds, then predict ---------------------


    X_test_batch = X.iloc[test_idx:test_batch_end]
    


    if REFIT_FULL_WINDOW:
        model = lgb.train(
            LGB_PARAMS,
            lgb.Dataset(X_window, label=y_window),
            num_boost_round=best_iter,
        )
        predictions = model.predict(X_test_batch)
        importances = model.feature_importance(importance_type=IMPORTANCE_TYPE)
    



    else:
        predictions = booster.predict(X_test_batch, num_iteration=best_iter)
        importances = booster.feature_importance(
            importance_type=IMPORTANCE_TYPE, 
            iteration=best_iter
        )
    
    

    imp_json = json.dumps(
    dict(zip(feature_names, np.round(importances, 6).tolist()))
    )



    # ---- (c) log one record per predicted row (exactly 1 when STEP_SIZE = 1) --------------------------

    for k, row in enumerate(range(test_idx, test_batch_end)):


        records.append({
            "timestamp":          X.index[row],
            "y_actual":           y.iloc[row],
            "y_pred":             predictions[k],
            "best_iter":          best_iter,
            "feature_importance": imp_json,
        })



    if (test_idx - FIRST_TEST) % 500 == 0:
        print(f"[{test_idx - FIRST_TEST + 1:>6,} / {n_samples - FIRST_TEST:,}] t0={test_idx}  best_iter={best_iter}")






# ============================================================================= 5. EXPORT

oos = pd.DataFrame.from_records(records)
assert len(oos) == n_samples - FIRST_TEST, "Missing OOS rows"
assert oos["y_pred"].notna().all(), "NaN predictions present"

oos.to_csv(OUTPUT_PATH, index=False)
print(f"Saved {len(oos):,} OOS rows -> {OUTPUT_PATH}")







# note

# Timeline at step t0 (positions in X):
#
#    tr_lo ............ tr_hi-1 | tr_hi ... t0-1 | t0 ... t0+STEP-1
#    |<--- TRAIN_WINDOW ------->|<--- PURGE ---->|<--- PREDICTED --->
#
# Train slice = [tr_lo, tr_hi), tr_hi = t0 - PURGE_GAP (exclusive).  Both ends advance every step (rolling).
# Last training row = tr_hi-1; its label is the vol of bar (tr_hi-1)+H = t0 - PURGE_GAP, strictly before bar t0.
# No init_model / warm start: every booster sees ONLY its own window.






# ========================================================== 2- Test 
# یک لیست خالی قبل از شروع حلقه
# feature_importances_collected = []

# for i in range(...):
#   # 1. فیت کردن مدل
#   model = lgb.train(..., params, train_data)

#   # 2. استخراج همان لحظه (قبل از اینکه مدل عوض شود!)
#   importance = model.feature_importance(importance_type="gain")
#   feature_importances_collected.append(importance)

#   # 3. انجام پیش‌بینی
#   preds = model.predict(test_data)
