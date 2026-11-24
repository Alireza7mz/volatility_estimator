
import polars as pl
from config import RESAMPLED_DIR

def test_new_daily_features():
    # 1. Load all daily bars
    daily_dir = RESAMPLED_DIR / "time_bars_1d"
    files = sorted(daily_dir.glob("EURUSD_*.parquet"))
    
    if not files:
        print(f"No daily files found in {daily_dir}")
        return
        
    df = pl.read_parquet([f.as_posix() for f in files]).sort("session_date")
    print(f"Loaded {len(df):,} daily bars with {df.width} columns.\n")

    # 2. Print the first row vertically to see all columns
    print("=" * 70)
    print("1. SAMPLE ROW (First Session)")
    print("=" * 70)
    first_row = df.head(1).to_dicts()[0]
    print(f"{'Column Name':<25} | {'Value':<20}")
    print("-" * 70)
    for col, val in first_row.items():
        if isinstance(val, float):
            val_str = f"{val:.6f}" if abs(val) > 1e-5 else f"{val:.3e}"
        else:
            val_str = str(val)
        print(f"{col:<25} | {val_str}")

    # 3. Validate the Session Activity features (Asia / London / NY)
    print("\n" + "=" * 70)
    print("2. VALIDATION: Session Activity (Asia / London / NY)")
    print("=" * 70)
    
    # Check if the sum of ticks in sessions equals total tick_count
    bad_ticks = df.filter(
        (pl.col("ticks_asia") + pl.col("ticks_london") + pl.col("ticks_ny")) != pl.col("tick_count")
    )
    print(f"Tick count sum (Asia + London + NY) == Total Ticks: {'PASS' if bad_ticks.height == 0 else 'FAIL'}")
    
    # Show a sample of the session breakdown for top 5 high volatility days
    print("\nSession Tick Breakdown (Top 5 High Volatility Days):")
    top_vol = df.sort("rv_5m", descending=True).head(5)
    print(top_vol.select(
        "session_date", 
        "tick_count", 
        "ticks_asia", 
        "ticks_london", 
        "ticks_ny",
        "rv_asia",
        "rv_london",
        "rv_ny"
    ))

    # 4. Validate Derived Shares & Ratios
    print("\n" + "=" * 70)
    print("3. VALIDATION: Update Shares & OFI")
    print("=" * 70)
    
    # Update shares must sum to 1
    bad_shares = df.filter(
        ((pl.col("px_change_share") + pl.col("size_only_share") + pl.col("dup_share")) - 1).abs() > 1e-9
    )
    print(f"Update shares sum to 1: {'PASS' if bad_shares.height == 0 else 'FAIL'}")
    
    # OFI one-sidedness must be between 0 and 1
    bad_ofi = df.filter(
        ~pl.col("ofi_one_sidedness").is_between(0, 1)
    )
    print(f"OFI one-sidedness in [0, 1]: {'PASS' if bad_ofi.height == 0 else 'FAIL'}")

    # 5. Check Coverage Flags
    print("\n" + "=" * 70)
    print("4. VALIDATION: Coverage & Missing Slots")
    print("=" * 70)
    
    n_partial = df.filter(pl.col("is_partial")).height
    n_gaps = df.filter(pl.col("missing_slots") > 0).height
    print(f"Total Sessions: {len(df):,}")
    print(f"Partial Sessions (is_partial): {n_partial}")
    print(f"Sessions with missing slots: {n_gaps}")
    
    # Show a sample of partial sessions
    if n_partial > 0:
        print("\nSample of Partial Sessions:")
        print(df.filter(pl.col("is_partial")).select(
            "session_date", "first_slot", "last_slot", "n_bars_5m", "missing_slots"
        ).head(5))

if __name__ == "__main__":
    test_new_daily_features()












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