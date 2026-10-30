



import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error


from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from scipy.stats import pearsonr, spearmanr


import pandas as pd
import numpy as np
from config import MATRICES_DIR



# ۱. لود کردن دیتا
buckets_dir = MATRICES_DIR / "volume_buckets_dynamic_150000M"
parquet_files = sorted([f.as_posix() for f in buckets_dir.glob("*.parquet")])
df = pd.concat([pd.read_parquet(f) for f in parquet_files], ignore_index=True)
df = df.sort_values("bar_id").reset_index(drop=True)



# ---------------------------------------------------------------------------------------- features_df Dataframe

# ۲. ساخت دیتافریم جدید برای فیچرها (برای اینکه دیتافریم اصلی دست‌نخورده بماند)
features_df = pd.DataFrame()

# کپی کردن bar_id یا timestamp برای اینکه شناسه‌ی باکت‌ها حفظ شود
if "bar_id" in df.columns:
  features_df["bar_id"] = df["bar_id"]



# ----------------------------------------------------------------------------------------  RS feature 



# ۱. فرمول RS بر اساس ستون‌های High, Low, Open, Close
u = np.log(df['high'] / df['open'])
d = np.log(df['low'] / df['open'])
c = np.log(df['close'] / df['open'])

# ایمن‌سازی در برابر مقادیر منفیِ ناشی از خطای محاسباتی
features_df['rs_var'] = np.maximum(u * (u - c) + d * (d - c), 0)



# ۲. تبدیل به انحراف معیار (Volatility) در بازه‌های مختلف
features_df['rs_vol_1d'] = np.sqrt(features_df['rs_var'])
features_df['rs_vol_5d'] = np.sqrt(features_df['rs_var'].rolling(window=5).mean())
features_df['rs_vol_22d'] = np.sqrt(features_df['rs_var'].rolling(window=22).mean())



# ۳. تبدیل لگاریتم طبیعی (برای نزدیک شدن به توزیع نرمال و مهار چولگی)
features_df['log_rs_1d'] = np.log(features_df['rs_vol_1d'] + 1e-8)
features_df['log_rs_5d'] = np.log(features_df['rs_vol_5d'] + 1e-8)
features_df['log_rs_22d'] = np.log(features_df['rs_vol_22d'] + 1e-8)



# ۴. استانداردسازی موضعی (Rolling Z-Score با پنجره ۹۰ تایی) و کلیم کردن (Clip)
window_z_rs = 90

mean_1d = features_df['log_rs_1d'].rolling(window=window_z_rs).mean()
std_1d = features_df['log_rs_1d'].rolling(window=window_z_rs).std()
features_df['log_rs_1d_zscore'] = ((features_df['log_rs_1d'] - mean_1d) / std_1d).clip(-3.5, 3.5)


mean_22d = features_df['log_rs_22d'].rolling(window=window_z_rs).mean()
std_22d = features_df['log_rs_22d'].rolling(window=window_z_rs).std()
features_df['log_rs_22d_zscore'] = ((features_df['log_rs_22d'] - mean_22d) / std_22d).clip(-3.5, 3.5)





# ۵. فیچرهای ساختاری نوسان (Term Structure & Divergence & Autocorrelation)
features_df['vol_term_struct_5_22'] = features_df['log_rs_5d'] - features_df['log_rs_22d']
features_df['vol_divergence_1_5'] = features_df['log_rs_1d'] - features_df['log_rs_5d']
features_df['log_rs_autocorr1'] = (
    features_df['log_rs_1d']
    .rolling(window=30)
    .corr(features_df['log_rs_1d'].shift(1))
    .fillna(0)
)



# ----------------------------------------------------------------------------------------  Target 


# --- ساخت تارگت (Target Definition) ---
# پیش‌بینی بازدهی لگاریتمی قیمت از باکت فعلی تا ۵ باکتِ آینده

features_df['target_next_rs'] = features_df['log_rs_1d'].shift(-1)




# ----------------------------------------------------------------------------------------  Feature Selection 



# ۱. آماده‌سازی دیتافریم نهایی برای مدل (حذف مقادیر NaN ناشی از شیفت‌ها و رولینگ‌ها)
model_df = features_df.dropna().copy()



# --- انتخابِ صریحِ فیچرها (Whitelist Approach) ---
# هر بار که فیچرِ جدیدی می‌سازی، اسمش را به این لیست اضافه می‌کنی
feature_cols = [
    'log_rs_1d',
    'log_rs_5d',
    'log_rs_22d',
]


# مشخص کردن ستون تارگت جدید (پیش‌بینی نوسان رکورد بعدی)
target_col = 'target_next_rs'



# ساخت ماتریس‌های نهایی برای مدل
X = model_df[feature_cols]
y = model_df[target_col]








# # ---------------------------------------------------------------------- test Model 



# # --- تنظیمات سخت‌گیرانه‌ی Rolling Window ---
# ROLLING_WINDOW_SIZE = 252  # سایز پنجره دقیقاً روی ۲۵۲ ثابت می‌ماند
# STEP_SIZE = 1  # پیش‌بینی گام به گام (رکورد به رکورد)

# predictions = []
# actuals = []
# dates = []




# # پارامترهای کنترل اورفیت
# xgb_params = {
#     "n_estimators": 100,
#     "max_depth": 3,
#     "learning_rate": 0.03,
#     "subsample": 0.8,
#     "colsample_bytree": 0.8,
#     "random_state": 42,
#     "n_jobs": -1,
# }





# print(
#     f"🚀 اجرای Strict Rolling Window (سایز ثابت: {ROLLING_WINDOW_SIZE} باکت)"
# )





# # حلقه از ایندکس ۲۵۲ شروع می‌شود تا همیشه دقیقاً ۲۵۲ رکورد پشت سرِ خود داشته باشد
# for i in range(ROLLING_WINDOW_SIZE, len(X)):
#   # --- رولینگِ واقعی و ثابت ---
#   # Train: دقیقاً از i منهای ۲۵۲ تا خودِ i (اندازه همیشه ثابت و برابر ۲۵۲ است)
#   X_train = X.iloc[i - ROLLING_WINDOW_SIZE : i]
#   y_train = y.iloc[i - ROLLING_WINDOW_SIZE : i]

#   # Test: فقط رکوردِ بعدی (`i`)
#   X_test = X.iloc[i : i + STEP_SIZE]
#   y_test = y.iloc[i : i + STEP_SIZE]

#   # ساخت و آموزش مدل روی پنجره‌ی کاملاً محلی و ثابت
#   model = lgb.LGBMRegressor(**xgb_params)
#   model.fit(X_train, y_train)

#   # پیش‌بینی
#   pred = model.predict(X_test)[0]

#   predictions.append(pred)
#   actuals.append(y_test.values[0])
#   dates.append(X_test.index[0])






# # ------------------------------------------------------------------- Validation




# # --- ارزیابی نهایی نتایج رولینگ ---
# results_df = pd.DataFrame(
#     {"Actual": actuals, "Predicted": predictions}, index=dates
# )

# ic_pearson = np.corrcoef(results_df["Actual"], results_df["Predicted"])[0, 1]
# ic_spearman, _ = spearmanr(results_df["Actual"], results_df["Predicted"])
# rmse = np.sqrt(
#     mean_squared_error(results_df["Actual"], results_df["Predicted"])
# )
# mae = mean_absolute_error(results_df["Actual"], results_df["Predicted"])

# print("\n==============================================")
# print("📊 گزارش ارزیابی با Strict Rolling Window (252)")
# print("==============================================")
# print(f"1. Pearson IC: {ic_pearson:.4f}")
# print(f"2. Spearman IC (Rank IC): {ic_spearman:.4f}")
# print(f"3. RMSE: {rmse:.6f}")
# print(f"4. MAE: {mae:.6f}")
# print("==============================================\n")











# -------------------------------------------------------- Deepseek model 


# # --- پارامترها ---
# initial_train_size = 252  # تعداد باکت‌های آموزش اولیه
# purge = 1                 # فاصله برای جلوگیری از نشت داده


# predictions = []
# actuals = []

# # مدل را یک بار تعریف می‌کنیم
# model = lgb.LGBMRegressor(**params, n_estimators=100)


# # حلقه از جایی شروع می‌شود که ۲۵۲ باکت اول برای آموزش داریم
# for i in range(initial_train_size, len(model_df) - purge):
    
#     # --- تفکیک آموزش و تست ---
#     # Train: از ابتدا تا i (به صورت Expanding Window)
#     X_train = X.iloc[:i]
#     y_train = y.iloc[:i]
    
#     # Test: فقط یک رکورد بعدی (با در نظر گرفتن Purge)
#     test_idx = i + purge
#     X_test = X.iloc[test_idx:test_idx+1]
#     y_test = y.iloc[test_idx:test_idx+1]
    
#     if len(X_test) == 0:
#         break

#     # --- آموزش مدل ---
#     # نکته: برای سرعت بیشتر می‌توانی هر 10 گام یکبار مدل را آموزش دهی،
#     # اما برای دقت حداکثری، هر بار آموزش می‌بینیم.
#     model.fit(X_train, y_train)
    
#     # --- پیش‌بینی یک رکورد ---
#     pred = model.predict(X_test)[0]
    
#     predictions.append(pred)
#     actuals.append(y_test.values[0])






# ----------------------------------------------------------------------------------------------------------------------------------------------- Claude



import numpy as np
import pandas as pd
import lightgbm as lgb
from scipy.stats import pearsonr, spearmanr

# =============================================================================
# 1. PARAMETER BLOCK
# =============================================================================


TRAIN_WINDOW      = 252    # Fixed-length rolling window (records). Never expands.
STEP_SIZE         = 1      # Bars advanced per refit; also #rows predicted per fit (1 = strict 1-step-ahead)
PURGE_GAP         = 1      # Records dropped between last train row and first test row (label-overlap guard)

VAL_FRAC          = 0.20   # Chronological tail of each window reserved for early stopping
EARLY_STOP_ROUNDS = 50
MAX_BOOST_ROUNDS  = 1000
MIN_BOOST_ROUNDS  = 10     # Floor on rounds: guards against degenerate best_iter = 1-2 in pure noise
REFIT_FULL_WINDOW = True   # True: refit on the full 252 rows using best_iter (keeps the most recent
                           #       observations, which matter for vol clustering). False: use the
                           #       early-stopped model trained on ~80% of the window (2x faster).
SEED              = 42

# Tailored for low-SNR financial data: slow learning, very shallow trees, heavy
# stochastic + L1/L2 regularisation, coarse binning, randomised split thresholds.
LGB_PARAMS = {
    "objective":              "regression",   # L2 on log-vol (approx. Gaussian); swap to "huber" if heavy tails
    "metric":                 "l2",
    "boosting_type":          "gbdt",
    "learning_rate":          0.02,
    "max_depth":              3,
    "num_leaves":             7,              # <= 2**max_depth - 1
    "min_data_in_leaf":       20,             # ~8% of window; prevents leaves fitting a handful of bars
    "min_sum_hessian_in_leaf": 1e-3,
    "feature_fraction":       0.7,            # column subsampling per tree
    "bagging_fraction":       0.7,            # row subsampling
    "bagging_freq":           1,
    "lambda_l1":              0.1,
    "lambda_l2":              10.0,
    "min_gain_to_split":      0.0,
    "max_bin":                63,             # coarse bins = less noise-fitting + faster Dataset build
    "extra_trees":            True,           # random thresholds: extra variance reduction on noisy data
    "seed":                   SEED,
    "deterministic":          True,
    "force_row_wise":         True,           # skips row/col-wise auto-benchmark on every tiny Dataset
    "num_threads":            1,              # 252 rows: OpenMP overhead > gain. Steps are independent
                                              # (no warm start) -> parallelise ACROSS steps if needed
                                              # (joblib, backend="threading"; LightGBM releases the GIL).
    "verbosity":              -1,
}

# =============================================================================
# 2. PRE-FLIGHT: ONE-TIME CONVERSION TO CONTIGUOUS NUMPY (no pandas/polars inside the loop)
# =============================================================================

# Assumes X (features) and y (log realized vol) are already defined, row-aligned and time-ordered.
X_np = np.ascontiguousarray(X.to_numpy(), dtype=np.float32)
y_np = np.asarray(y.to_numpy() if hasattr(y, "to_numpy") else y, dtype=np.float64).ravel()
idx  = X.index if hasattr(X, "index") else pd.RangeIndex(len(X_np))   # keep timestamps if pandas

n, n_feat = X_np.shape
assert len(y_np) == n, "X / y length mismatch"
assert np.isfinite(y_np).all(), "Target contains NaN/inf"

first_test = TRAIN_WINDOW + PURGE_GAP          # first t0 such that tr_lo == 0
assert n > first_test, "Not enough data for one full window + purge"

# Inner chronological split used ONLY for early stopping (also purged -> no label overlap).
#   [ inner-train: n_fit ][ PURGE_GAP ][ inner-val: n_val ]  == TRAIN_WINDOW
n_val  = max(int(round(TRAIN_WINDOW * VAL_FRAC)), 10)
n_fit  = TRAIN_WINDOW - n_val - PURGE_GAP
assert n_fit >= 3 * LGB_PARAMS["min_data_in_leaf"], "Inner-train too small for min_data_in_leaf"

# Pre-allocated outputs (NaN until predicted) -> O(1) writes, perfect index alignment.
pred         = np.full(n, np.nan)
anchor       = np.full(n, np.nan)   # last label KNOWN at decision time (for leak-free directional accuracy)
best_iters   = []




# =============================================================================
# 3. WALK-FORWARD ROLLING LOOP
# =============================================================================


# Timeline for a fit at t0 (STEP_SIZE=1, PURGE_GAP=1):
#
#   idx:   tr_lo ............... tr_hi-1 | tr_hi ... t0-1 | t0 .. t0+STEP-1
#          |<--- TRAIN_WINDOW (fixed) --->|<-- PURGED -->|<-- PREDICTED -->
#
# Train slice is [tr_lo, tr_hi) with tr_hi = t0 - PURGE_GAP. Both ends advance every step
# => strictly ROLLING. No warm-start / init_model: each booster sees ONLY its own window, so
# no information from rows outside the window leaks via inherited trees.
for t0 in range(first_test, n, STEP_SIZE):
    tr_hi = t0 - PURGE_GAP                 # exclusive upper bound of training rows
    tr_lo = tr_hi - TRAIN_WINDOW           # fixed length window
    te_hi = min(t0 + STEP_SIZE, n)         # exclusive upper bound of rows predicted by this fit

    # Hard leakage guard: every training row strictly precedes the purge zone.
    assert tr_lo >= 0 and tr_hi <= t0 - PURGE_GAP

    Xw, yw = X_np[tr_lo:tr_hi], y_np[tr_lo:tr_hi]

    # ---- (a) Early-stopping fit: inner-train -> purge -> inner-val (chronological) ----
    Xf, yf = Xw[:n_fit], yw[:n_fit]
    Xv, yv = Xw[n_fit + PURGE_GAP:], yw[n_fit + PURGE_GAP:]

    d_fit = lgb.Dataset(Xf, label=yf)
    d_val = lgb.Dataset(Xv, label=yv, reference=d_fit)    # reuse train bin mappers

    booster = lgb.train(
        LGB_PARAMS,
        d_fit,
        num_boost_round=MAX_BOOST_ROUNDS,
        valid_sets=[d_val],
        callbacks=[lgb.early_stopping(EARLY_STOP_ROUNDS, verbose=False)],
    )
    best_iter = max(booster.best_iteration, MIN_BOOST_ROUNDS)
    best_iters.append(best_iter)

    # ---- (b) Predict the next STEP_SIZE rows (exactly 1 row when STEP_SIZE = 1) ----
    X_te = X_np[t0:te_hi]
    if REFIT_FULL_WINDOW:
        # Fixed number of rounds from (a): no validation set needed, no extra leakage.
        final = lgb.train(LGB_PARAMS, lgb.Dataset(Xw, label=yw), num_boost_round=best_iter)
        pred[t0:te_hi] = final.predict(X_te)
    else:
        pred[t0:te_hi] = booster.predict(X_te, num_iteration=best_iter)

    # Last label inside the training window = last label observable at decision time.
    anchor[t0:te_hi] = yw[-1]




# =============================================================================
# 4. EVALUATION
# =============================================================================

mask = ~np.isnan(pred)
p, a, anc = pred[mask], y_np[mask], anchor[mask]

ic_pearson,  _ = pearsonr(p, a)        # linear IC
ic_spearman, _ = spearmanr(p, a)       # rank IC (robust to outliers / monotone nonlinearity)
rmse = float(np.sqrt(np.mean((p - a) ** 2)))
mae  = float(np.mean(np.abs(p - a)))

# Directional accuracy: does the model call the sign of the vol move correctly relative to the
# last label known at prediction time? (Leak-free anchor; exact ties in the actual move excluded.)
d_pred, d_act = np.sign(p - anc), np.sign(a - anc)
valid    = d_act != 0
hit_rate = float(np.mean(d_pred[valid] == d_act[valid]))

# Sanity benchmark: persistence forecast (pred = last known label). Model must beat this to be useful.
rmse_persist = float(np.sqrt(np.mean((anc - a) ** 2)))

wf_results = pd.DataFrame({"y_true": a, "y_pred": p, "anchor": anc}, index=idx[mask])

print("=" * 55)
print(f" Walk-Forward Results | window={TRAIN_WINDOW} step={STEP_SIZE} purge={PURGE_GAP}")
print("=" * 55)
print(f" OOS predictions        : {len(p):,}")
print(f" Median best_iter       : {int(np.median(best_iters))}")
print(f" IC (Pearson)           : {ic_pearson: .4f}")
print(f" IC (Spearman)          : {ic_spearman: .4f}")
print(f" RMSE                   : {rmse: .6f}   (persistence benchmark: {rmse_persist:.6f})")
print(f" MAE                    : {mae: .6f}")
print(f" Directional Accuracy   : {hit_rate: .2%}")
print("=" * 55)










































# ========================================================================================================================================================== GPT


# from __future__ import annotations

# import numpy as np
# import pandas as pd
# import lightgbm as lgb



# # 1. CONFIGURATION
# # =============================================================================

# # Strict rolling-window walk-forward validation.
# TRAIN_WINDOW = 252
# STEP_SIZE = 1
# PURGE_GAP = 1

# # Chronological validation split used exclusively to select boosting rounds.
# VALIDATION_FRACTION = 0.20
# MIN_VALIDATION_SIZE = 25

# # LightGBM early-stopping configuration.
# MAX_BOOST_ROUNDS = 1500
# EARLY_STOPPING_ROUNDS = 50

# # Reproducibility.
# RANDOM_STATE = 42

# # Assumption: X and y are already aligned, cleaned, and ordered chronologically.
# # Target: log realized volatility.
# # Feature engineering and target construction are intentionally omitted.



# # 2. LIGHTGBM PARAMETERS
# # =============================================================================

# LGBM_PARAMS = {
#     "objective": "regression",
#     "metric": "rmse",

#     # Control tree complexity for noisy financial observations.
#     "boosting_type": "gbdt",
#     "max_depth": 3,
#     "num_leaves": 7,
#     "min_child_samples": 25,
#     "min_child_weight": 1e-3,
#     "min_split_gain": 0.01,

#     # Conservative boosting and stochastic regularization.
#     "learning_rate": 0.02,
#     "subsample": 0.80,
#     "subsample_freq": 1,
#     "colsample_bytree": 0.80,
#     "max_bin": 63,

#     # L1/L2 regularization.
#     "reg_alpha": 0.50,
#     "reg_lambda": 5.00,

#     # Deterministic CPU execution.
#     "random_state": RANDOM_STATE,
#     "random_state": RANDOM_STATE,
#     "deterministic": True,
#     "force_col_wise": True,
#     "n_jobs": -1,
#     "verbosity": -1,
# }

# # One estimator object is reused. Every fit starts a fresh Booster because
# # init_model is never supplied; previous folds are not carried forward.
# model = lgb.LGBMRegressor(
#     **LGBM_PARAMS,
#     n_estimators=MAX_BOOST_ROUNDS,
# )



# # 3. INPUT NORMALIZATION AND VALIDATION
# # =============================================================================

# def to_pandas_frame(data) -> pd.DataFrame:
#     """Normalize pandas, Polars, or array-like features to a pandas DataFrame."""
#     if isinstance(data, pd.DataFrame):
#         return data.copy()

#     if hasattr(data, "to_pandas"):
#         converted = data.to_pandas()
#         if isinstance(converted, pd.Series):
#             converted = converted.to_frame()
#         if isinstance(converted, pd.DataFrame):
#             return converted

#     return pd.DataFrame(data)


# def to_pandas_target(data, index: pd.Index) -> pd.Series:
#     """Normalize a one-dimensional target while preserving available indices."""
#     if isinstance(data, pd.Series):
#         target = data.copy()
#     elif isinstance(data, pd.DataFrame):
#         if data.shape[1] != 1:
#             raise ValueError("y must contain exactly one target column.")
#         target = data.iloc[:, 0].copy()
#     elif hasattr(data, "to_pandas"):
#         converted = data.to_pandas()
#         if isinstance(converted, pd.DataFrame):
#             if converted.shape[1] != 1:
#                 raise ValueError("y must contain exactly one target column.")
#             target = converted.iloc[:, 0].copy()
#         else:
#             target = pd.Series(np.asarray(converted).reshape(-1), index=index)
#     else:
#         target = pd.Series(np.asarray(data).reshape(-1), index=index)

#     if len(target) != len(index):
#         raise ValueError("X and y must contain the same number of observations.")

#     return target


# X_df = to_pandas_frame(X)
# y_series = to_pandas_target(y, X_df.index)

# if X_df.empty or X_df.shape[1] == 0:
#     raise ValueError("X must contain at least one observation and one feature.")

# if not X_df.index.equals(y_series.index):
#     raise ValueError(
#         "X and y indices must match exactly and in chronological order. "
#         "Align them before running walk-forward validation."
#     )

# if X_df.columns.has_duplicates:
#     raise ValueError("X contains duplicate feature column names.")

# # Ensure feature names are compatible with LightGBM.
# feature_names = X_df.columns.map(str)
# if feature_names.has_duplicates:
#     raise ValueError(
#         "Feature names must remain unique after conversion to strings."
#     )
# X_df.columns = feature_names

# # LightGBM can natively handle NaN feature values, but not positive/negative
# # infinity. No imputation or other feature transformations are performed here.
# try:
#     X_values = X_df.to_numpy(dtype=np.float64, copy=True)
# except (TypeError, ValueError) as exc:
#     raise TypeError("X must contain numeric features only.") from exc

# if np.isinf(X_values).any():
#     raise ValueError("X contains infinite values; clean these before training.")

# X_df = pd.DataFrame(
#     X_values,
#     index=X_df.index,
#     columns=X_df.columns,
# )

# try:
#     y_values = y_series.to_numpy(dtype=np.float64, copy=True)
# except (TypeError, ValueError) as exc:
#     raise TypeError("y must contain numeric target values.") from exc

# if not np.isfinite(y_values).all():
#     raise ValueError("y contains NaN or infinite values; clean the target first.")

# y_series = pd.Series(y_values, index=X_df.index, name=y_series.name)

# n_samples = len(X_df)

# FIRST_TEST_IDX = TRAIN_WINDOW + PURGE_GAP

# if n_samples <= FIRST_TEST_IDX:
#     raise ValueError(
#         f"Insufficient observations: at least {FIRST_TEST_IDX + 1} "
#         f"are required for TRAIN_WINDOW={TRAIN_WINDOW} "
#         f"and PURGE_GAP={PURGE_GAP}."
#     )

# # The validation tail is strictly chronological. One additional observation
# # is excluded between the internal fitting sample and validation sample.
# VALIDATION_SIZE = max(
#     MIN_VALIDATION_SIZE,
#     int(np.ceil(TRAIN_WINDOW * VALIDATION_FRACTION)),
# )
# VALIDATION_START = TRAIN_WINDOW - VALIDATION_SIZE
# INNER_TRAIN_END = VALIDATION_START - PURGE_GAP

# if INNER_TRAIN_END < max(100, 2 * LGBM_PARAMS["num_leaves"]):
#     raise ValueError(
#         "The internal training sample is too small for the configured "
#         "window, validation fraction, and purge gap."
#     )



# # 4. STRICT ROLLING WALK-FORWARD LOOP
# # =============================================================================

# oos_predictions = []
# best_iterations = []
# test_positions = []

# for test_idx in range(
#     FIRST_TEST_IDX,
#     n_samples,
#     STEP_SIZE,
# ):
#     # -------------------------------------------------------------------------
#     # A. Outer rolling window.
#     #
#     # For test index t:
#     #   Training rows: [t - PURGE_GAP - TRAIN_WINDOW, t - PURGE_GAP)
#     #   Purged rows:   [t - PURGE_GAP, t)
#     #   Test row:      t
#     #
#     # With PURGE_GAP=1, row t-1 is excluded from the outer training sample.
#     # The training window always contains exactly TRAIN_WINDOW observations.
#     # -------------------------------------------------------------------------

#     train_start = test_idx - PURGE_GAP - TRAIN_WINDOW
#     train_end = test_idx - PURGE_GAP

#     X_train = X_df.iloc[train_start:train_end]
#     y_train = y_series.iloc[train_start:train_end]

#     X_test = X_df.iloc[[test_idx]]

#     if len(X_train) != TRAIN_WINDOW:
#         raise RuntimeError("Rolling training window has an unexpected length.")

#     # -------------------------------------------------------------------------
#     # B. Inner chronological split for early stopping.
#     #
#     # Early stopping must not evaluate on observations used to fit the
#     # candidate model. A separate internal purge gap protects against
#     # overlapping forward-looking labels.
#     # -------------------------------------------------------------------------

#     X_inner_train = X_train.iloc[:INNER_TRAIN_END]
#     y_inner_train = y_train.iloc[:INNER_TRAIN_END]

#     X_validation = X_train.iloc[VALIDATION_START:]
#     y_validation = y_train.iloc[VALIDATION_START:]

#     if len(X_validation) != VALIDATION_SIZE:
#         raise RuntimeError("Internal validation window has an unexpected length.")

#     # Reset the estimator's boosting-round limit for each fresh candidate fit.
#     # Do not pass init_model: every rolling fold starts from scratch.
#     model.set_params(n_estimators=MAX_BOOST_ROUNDS)

#     model.fit(
#         X_inner_train,
#         y_inner_train,
#         eval_set=[(X_validation, y_validation)],
#         eval_metric="rmse",
#         callbacks=[
#             lgb.early_stopping(
#                 stopping_rounds=EARLY_STOPPING_ROUNDS,
#                 first_metric_only=True,
#                 verbose=False,
#             ),
#             lgb.log_evaluation(period=0),
#         ],
#     )

#     selected_iteration = getattr(model, "best_iteration_", None)

#     if selected_iteration is None or selected_iteration < 1:
#         selected_iteration = MAX_BOOST_ROUNDS

#     selected_iteration = int(
#         np.clip(selected_iteration, 1, MAX_BOOST_ROUNDS)
#     )

#     # -------------------------------------------------------------------------
#     # C. Refit using the complete outer rolling window.
#     #
#     # The internal validation sample selects only the number of boosting
#     # rounds. All 252 outer training observations are then used for the final
#     # model, with the selected number of rounds fixed in advance.
#     # -------------------------------------------------------------------------

#     model.set_params(n_estimators=selected_iteration)

#     model.fit(
#         X_train,
#         y_train,
#     )

#     # Predict exactly one observation at the current test position.
#     prediction = float(
#         model.predict(
#             X_test,
#             num_iteration=selected_iteration,
#             validate_features=True,
#         )[0]
#     )

#     oos_predictions.append(prediction)
#     best_iterations.append(selected_iteration)
#     test_positions.append(test_idx)



# # 5. AGGREGATE OUT-OF-SAMPLE PREDICTIONS
# # =============================================================================

# test_positions_array = np.asarray(test_positions, dtype=np.int64)
# predictions_array = np.asarray(oos_predictions, dtype=np.float64)
# actuals_array = y_values[test_positions_array]

# oos_predictions = pd.DataFrame(
#     {
#         "actual": actuals_array,
#         "prediction": predictions_array,
#         "best_iteration": np.asarray(best_iterations, dtype=np.int64),
#     },
#     index=X_df.index[test_positions_array],
# )

# oos_predictions.index.name = X_df.index.name

# if oos_predictions.empty:
#     raise RuntimeError("No out-of-sample predictions were generated.")

# if not np.isfinite(oos_predictions[["actual", "prediction"]].to_numpy()).all():
#     raise RuntimeError("Out-of-sample results contain non-finite values.")



# # 6. EVALUATION METRICS
# # =============================================================================

# actual = oos_predictions["actual"].to_numpy(dtype=np.float64)
# predicted = oos_predictions["prediction"].to_numpy(dtype=np.float64)

# errors = predicted - actual

# # Information Coefficient: correlation between the predicted and actual
# # target levels, calculated strictly on out-of-sample observations.
# pearson_ic = oos_predictions["actual"].corr(
#     oos_predictions["prediction"],
#     method="pearson",
# )

# spearman_ic = oos_predictions["actual"].corr(
#     oos_predictions["prediction"],
#     method="spearman",
# )

# # Forecast errors in the original target space: log realized volatility.
# rmse = float(np.sqrt(np.mean(np.square(errors))))
# mae = float(np.mean(np.abs(errors)))

# # Directional Accuracy / Hit Rate:
# # Measure whether the forecast correctly predicts an increase, decrease, or
# # tie relative to the immediately preceding observed target level.
# #
# # This convention is appropriate for a continuous volatility-level target.
# # It avoids evaluating direction using sign(y), which is generally not
# # meaningful when y is a logarithm of realized volatility.
# previous_actual = y_values[test_positions_array - 1]

# actual_change = actual - previous_actual
# predicted_change = predicted - previous_actual

# directional_accuracy = float(
#     np.mean(np.sign(actual_change) == np.sign(predicted_change))
# )

# # Retain a compact metrics dictionary for downstream reporting.
# evaluation_metrics = {
#     "OOS Observations": int(len(actual)),
#     "Pearson IC": float(pearson_ic),
#     "Spearman IC": float(spearman_ic),
#     "RMSE": rmse,
#     "MAE": mae,
#     "Directional Accuracy": directional_accuracy,
#     "Directional Hit Rate (%)": directional_accuracy * 100.0,
#     "Mean Best Iteration": float(np.mean(best_iterations)),
#     "Median Best Iteration": float(np.median(best_iterations)),
# }

# print("\n" + "=" * 60)
# print("ROLLING WALK-FORWARD VALIDATION — LIGHTGBM")
# print("=" * 60)
# print(f"Training Window          : {TRAIN_WINDOW}")
# print(f"Step Size                : {STEP_SIZE}")
# print(f"Outer Purge Gap          : {PURGE_GAP}")
# print(f"Validation Fraction      : {VALIDATION_FRACTION:.0%}")
# print(f"Early Stopping Rounds    : {EARLY_STOPPING_ROUNDS}")
# print(f"OOS Observations         : {evaluation_metrics['OOS Observations']}")
# print("-" * 60)
# print(f"Pearson IC               : {evaluation_metrics['Pearson IC']:.6f}")
# print(f"Spearman IC              : {evaluation_metrics['Spearman IC']:.6f}")
# print(f"RMSE                     : {evaluation_metrics['RMSE']:.6f}")
# print(f"MAE                      : {evaluation_metrics['MAE']:.6f}")
# print(
#     f"Directional Accuracy     : "
#     f"{evaluation_metrics['Directional Accuracy']:.4f}"
# )
# print(
#     f"Directional Hit Rate     : "
#     f"{evaluation_metrics['Directional Hit Rate (%)']:.2f}%"
# )
# print(
#     f"Mean Best Iteration      : "
#     f"{evaluation_metrics['Mean Best Iteration']:.2f}"
# )
# print(
#     f"Median Best Iteration    : "
#     f"{evaluation_metrics['Median Best Iteration']:.0f}"
# )
# print("=" * 60)

# # Available outputs:
# #   oos_predictions    : indexed out-of-sample actuals, predictions, iterations
# #   evaluation_metrics : summary metrics dictionary
# #   model              : final fitted LightGBM estimator