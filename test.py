


import polars as pl
from config import RESAMPLED_DIR

# 1. Load all daily bars
daily_dir = RESAMPLED_DIR / "time_bars_1d"
files = sorted(daily_dir.glob("EURUSD_*.parquet"))
df_daily = pl.read_parquet([f.as_posix() for f in files]).sort("session_date")

# 2. Get the first row (e.g., 2012-03-01)
sample_row = df_daily.head(1).to_dicts()[0]

# 3. Print vertically
print(f"{'='*60}")
print(f"Daily Bar Sample (Date: {sample_row['session_date']})")
print(f"{'='*60}")
print(f"{'Column Name':<20} | {'Sample Value':<20}")
print(f"{'-'*60}")

for col, val in sample_row.items():
    # Format floats to avoid scientific notation clutter
    if isinstance(val, float):
        val_str = f"{val:.6f}" if abs(val) > 1e-5 else f"{val:.3e}"
    else:
        val_str = str(val)
    
    print(f"{col:<20} | {val_str}")
print(f"{'='*60}")

# 4. (Optional) Print a high volatility day for comparison
print("\n")
high_vol_date = df_daily.filter(pl.col("session_date") == pl.date(2016, 6, 24))
if high_vol_date.height > 0:
    hv_row = high_vol_date.to_dicts()[0]
    print(f"{'='*60}")
    print(f"High Volatility Day (Brexit: 2016-06-24)")
    print(f"{'='*60}")
    print(f"{'Column Name':<20} | {'Sample Value':<20}")
    print(f"{'-'*60}")
    for col, val in hv_row.items():
        if isinstance(val, float):
            val_str = f"{val:.6f}" if abs(val) > 1e-5 else f"{val:.3e}"
        else:
            val_str = str(val)
        print(f"{col:<20} | {val_str}")
    print(f"{'='*60}")















# # ====================================== GPT ======================================= 4. STRICT ROLLING WALK-FORWARD LOOP


# oos_predictions = []
# best_iterations = []
# test_positions = []




# for test_idx in range(FIRST_TEST_IDX, n_samples, STEP_SIZE,):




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



















# # ======================================= Deepseek ======================================  2. WALK-FORWARD ROLLING LOOP



# def walk_forward_validate(
#     X: pd.DataFrame,
#     y: pd.Series,
#     params: dict = PARAMS,
# ) -> pd.DataFrame:


#     """
#     Strict rolling-window walk-forward validation.

#     Returns a DataFrame indexed by the *test* timestamps containing:
#         y_true, y_pred, model (LightGBM Booster), n_train, best_iter.
#     """


#     assert len(X) == len(y), "X and y must be aligned in length."
#     assert X.index.equals(y.index), "X and y must share the same index."



#     tw      = params["train_window"]
#     step    = params["step_size"]
#     purge   = params["purge_gap"]
#     es_r    = params["early_stopping_rounds"]
#     val_fr  = params["internal_val_frac"]
#     n_round = params["num_boost_round"]
#     lgb_p   = params["lgb"]




#     n = len(X)
#     # First test index = train_window + purge (need full window + gap before predict)
#     first_test = tw + purge
#     if first_test >= n:
#         raise ValueError(
#             f"Not enough data: n={n}, need > train_window+purge={first_test}."
#         )

#     results = []
#     feature_names = list(X.columns)



#     # Materialise numpy views once; slicing is O(1) and avoids pandas overhead
#     X_vals = X.values
#     y_vals = y.values
#     idx    = X.index





#     for t in range(first_test, n, step):
#         # ---- 1) Training slice: [t - purge - tw, t - purge) ----
#         train_end   = t - purge                 # exclusive
#         train_start = train_end - tw            # inclusive
#         if train_start < 0:
#             continue                            # shouldn't happen w/ first_test guard

#         X_tr_full = X_vals[train_start:train_end]
#         y_tr_full = y_vals[train_start:train_end]

#         # ---- 2) Internal hold-out for early stopping (chronological split) ----
#         n_val   = max(int(len(X_tr_full) * val_fr), 20)
#         n_fit   = len(X_tr_full) - n_val
#         X_fit, y_fit = X_tr_full[:n_fit], y_tr_full[:n_fit]
#         X_val, y_val = X_tr_full[n_fit:], y_tr_full[n_fit:]

#         dtrain = lgb.Dataset(X_fit, label=y_fit, feature_name=feature_names,
#                              free_raw_data=True)
#         dvalid = lgb.Dataset(X_val, label=y_val, reference=dtrain,
#                              feature_name=feature_names, free_raw_data=True)

#         # ---- 3) Fit with early stopping on internal (in-window) validation ----
#         booster = lgb.train(
#             lgb_p,
#             dtrain,
#             num_boost_round=n_round,
#             valid_sets=[dvalid],
#             valid_names=["internal_val"],
#             callbacks=[
#                 lgb.early_stopping(es_r, verbose=False),
#                 lgb.log_evaluation(period=0),
#             ],
#         )

#         # ---- 4) Predict the single next step: index t ----
#         x_test = X_vals[t : t + step]           # shape (step, n_features)
#         preds  = booster.predict(x_test, num_iteration=booster.best_iteration)

#         # ---- 5) Store results ----
#         for k in range(len(preds)):
#             j = t + k
#             if j >= n:
#                 break
#             results.append({
#                 "timestamp": idx[j],
#                 "y_true":    float(y_vals[j]),
#                 "y_pred":    float(preds[k]),
#                 "n_train":   len(X_tr_full),
#                 "best_iter": int(booster.best_iteration),
#             })




#     return pd.DataFrame(results).set_index("timestamp")