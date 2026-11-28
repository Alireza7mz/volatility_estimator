


# from __future__ import annotations

# import numpy as np
# import pandas as pd
# import lightgbm as lgb








# # =============================================================================  linear-Claude  EVALUATION


# def evaluate_predictions(
#     predictions_df: pd.DataFrame,
#     coefficients_df: pd.DataFrame,
#     feature_columns: List[str],
# ) -> Tuple[Dict[str, float], pd.DataFrame]:
#     """Print and return out-of-sample metrics plus the coefficient-stability table."""
#     y_true       = predictions_df["y_true"].to_numpy(dtype="float64")
#     y_pred_ridge = predictions_df["y_pred_ridge"].to_numpy(dtype="float64")
#     y_last_known = predictions_df["y_last_known"].to_numpy(dtype="float64")

#     # ---- level accuracy ----
#     ic_pearson, _  = pearsonr(y_pred_ridge, y_true)      # linear information coefficient
#     ic_spearman, _ = spearmanr(y_pred_ridge, y_true)     # rank IC: robust to outliers and monotone nonlinearity
#     rmse             = float(np.sqrt(np.mean((y_pred_ridge - y_true) ** 2)))
#     mae              = float(np.mean(np.abs(y_pred_ridge - y_true)))
#     rmse_persistence = float(np.sqrt(np.mean((y_last_known - y_true) ** 2)))   # benchmark: "tomorrow = today"

#     # ---- directional hit rate on first differences (exact ties in the realised move are excluded) ----
#     # (a) change relative to the last label known at forecast time: did the model call up/down correctly?
#     predicted_change = y_pred_ridge - y_last_known
#     realised_change  = y_true - y_last_known
#     has_move_a       = realised_change != 0
#     hit_rate_vs_last_known = float(np.mean(np.sign(predicted_change[has_move_a]) == np.sign(realised_change[has_move_a])))

#     # (b) change between consecutive sessions: sign(diff of forecasts) vs sign(diff of realised values)
#     predicted_diff = np.diff(y_pred_ridge)
#     realised_diff  = np.diff(y_true)
#     has_move_b     = realised_diff != 0
#     hit_rate_consecutive = float(np.mean(np.sign(predicted_diff[has_move_b]) == np.sign(realised_diff[has_move_b])))

#     # ---- coefficient stability across folds ----
#     # One row per fold (step_size > 1 repeats a fold's coefficients on every row it predicts).
#     # Consecutive windows share train_window - 1 rows, so folds are NOT independent: the std below
#     # measures coefficient drift over time, and understates true sampling uncertainty.
#     coefficient_columns = list(feature_columns) + ["intercept"]
#     fold_coefficients = coefficients_df.drop_duplicates(subset="fold_id")[coefficient_columns]
#     coefficient_stability = pd.DataFrame({
#         "mean":          fold_coefficients.mean(),
#         "std":           fold_coefficients.std(),
#         "frac_positive": (fold_coefficients > 0).mean(),
#     })

#     metrics = {
#         "n_predictions":          float(len(predictions_df)),
#         "n_folds":                float(predictions_df["fold_id"].nunique()),
#         "ic_pearson":             float(ic_pearson),
#         "ic_spearman":            float(ic_spearman),
#         "rmse":                   rmse,
#         "mae":                    mae,
#         "rmse_persistence":       rmse_persistence,
#         "hit_rate_vs_last_known": hit_rate_vs_last_known,
#         "hit_rate_consecutive":   hit_rate_consecutive,
#     }

#     print("=" * 62)
#     print(" Ridge walk-forward: out-of-sample summary")
#     print("=" * 62)
#     print(f" OOS predictions / folds        : {int(metrics['n_predictions']):,} / {int(metrics['n_folds']):,}")
#     print(f" IC (Pearson)                   : {ic_pearson: .4f}")
#     print(f" IC (Spearman)                  : {ic_spearman: .4f}")
#     print(f" RMSE                           : {rmse: .6f}   (persistence benchmark: {rmse_persistence:.6f})")
#     print(f" MAE                            : {mae: .6f}")
#     print(f" Hit rate, change vs last known : {hit_rate_vs_last_known: .2%}")
#     print(f" Hit rate, consecutive diffs    : {hit_rate_consecutive: .2%}")
#     print("-" * 62)
#     print(" Coefficients across folds (standardized units if standardize=True)")
#     print(coefficient_stability.to_string(float_format=lambda value: f"{value: .4f}"))
#     print("=" * 62)

#     return metrics, coefficient_stability








# # =============================================================================  Claude 4. EVALUATION




# mask = ~np.isnan(pred)
# p, a, anc = pred[mask], y_np[mask], anchor[mask]

# ic_pearson,  _ = pearsonr(p, a)        # linear IC
# ic_spearman, _ = spearmanr(p, a)       # rank IC (robust to outliers / monotone nonlinearity)
# rmse = float(np.sqrt(np.mean((p - a) ** 2)))
# mae  = float(np.mean(np.abs(p - a)))

# # Directional accuracy: does the model call the sign of the vol move correctly relative to the
# # last label known at prediction time? (Leak-free anchor; exact ties in the actual move excluded.)
# d_pred, d_act = np.sign(p - anc), np.sign(a - anc)
# valid    = d_act != 0
# hit_rate = float(np.mean(d_pred[valid] == d_act[valid]))

# # Sanity benchmark: persistence forecast (pred = last known label). Model must beat this to be useful.
# rmse_persist = float(np.sqrt(np.mean((anc - a) ** 2)))

# wf_results = pd.DataFrame({"y_true": a, "y_pred": p, "anchor": anc}, index=idx[mask])





# print("=" * 55)
# print(f" Walk-Forward Results | window={TRAIN_WINDOW} step={STEP_SIZE} purge={PURGE_GAP}")
# print("=" * 55)
# print(f" OOS predictions        : {len(p):,}")
# print(f" Median best_iter       : {int(np.median(best_iters))}")
# print(f" IC (Pearson)           : {ic_pearson: .4f}")
# print(f" IC (Spearman)          : {ic_spearman: .4f}")
# print(f" RMSE                   : {rmse: .6f}   (persistence benchmark: {rmse_persist:.6f})")
# print(f" MAE                    : {mae: .6f}")
# print(f" Directional Accuracy   : {hit_rate: .2%}")
# print("=" * 55)










# # ============================================================================= GPT EVALUATION METRICS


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

