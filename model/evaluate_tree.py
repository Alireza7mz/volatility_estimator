


from __future__ import annotations

import argparse
import contextlib
import importlib
import io
import json
import math
import tempfile
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy import stats
from config import MODEL_DATA_DIR



def _import_sibling(module_name: str):
    """Import a sibling module whether this file runs as part of a package or as a flat script."""
    if __package__:
        return importlib.import_module(f".{module_name}", package=__package__)
    return importlib.import_module(module_name)






"""
Deep evaluation of the tree stage (ridge + tree residual model).

PART A  uses only the saved tree outputs (tree_predictions.csv, tree_feature_importance.csv,
        tree_fold_diagnostics.csv, tree_importance_summary.csv, tree_run_config.json):
        integrity, hybrid vs ridge vs benchmarks, Diebold-Mariano tests, calibration of the tree correction
        (does the tree over- or under-correct?), yearly / regime / weekday / correction-size breakdowns,
        residual diagnostics, tail behaviour, rolling stability, overfitting gauge, importance stability.

PART B  re-runs the tree with the production code (prep_tree + model_lgbm) to answer what outputs cannot:
          B1 reproducibility of the saved predictions
          B2 leakage battery for the stacked model (look-ahead perturbation, shuffled-label placebo,
             next-row label placebo, positive control, purge sensitivity, single-feature dominance,
             implausible-gain check, noise-feature importance floor)
          B3 "is the tree adding anything beyond simple linear fixes?" (ridge + linear recalibration,
             ridge + recalibration + weekday dummies)
          B4 training-window sweep (honest early-select / late-report)
          B5 feature-group ablation and top-k drop-one
          B6 hyper-parameter sensitivity (one-at-a-time around the production setting)
          B7 residual screen: what the hybrid still misses

Everything ends with a PASS / WARN / FAIL scorecard and rule-based findings. Tables go to CSV, figures to PNG.

Limits: the battery detects misaligned labels, features that carry the label, scaling / ordering mistakes and
future-dependent forecasts. It cannot prove that no leak exists in the construction of one feature or in the ridge
stage that feeds the tree (see evaluate_linear for the ridge stage). Sweeps use SWEEP_STEP_ROWS (refit every few rows)
for speed; the production run itself may refit every row.

Run:  python -m model.evaluate_tree [--run-dir ...] [--quick] [--no-plots] [--skip-part-b] [--skip-hyperparameters]
"""





# ============================================================================= SETTINGS


RUN_DIRECTORY = Path(MODEL_DATA_DIR / "tree")
PREPROCESSING_MODULE_NAME = "prep_tree"
TREE_MODEL_MODULE_NAME = "model_lgbm"

RUN_PART_B = True
RUN_LEAKAGE_BATTERY = True
RUN_LINEAR_BENCHMARKS = True
RUN_WINDOW_SWEEP = True
RUN_FEATURE_GROUP_ABLATION = True
RUN_HYPERPARAMETER_SENSITIVITY = True
RUN_RESIDUAL_SCREEN = True
MAKE_PLOTS = True
QUICK = False

SWEEP_STEP_ROWS = 5                              # refit step used in Part B experiments (speed)
WINDOWS_TO_TEST = [250, 500, 750, 1000, None]    # None = expanding (starts at the largest fixed window)
PURGES_TO_TEST = [1, 5, 22]                      # purge 0 is the baseline
EARLY_LATE_SPLIT_DATE = "2021-01-01"             # early period selects, late period reports
ROLLING_WINDOW_SESSIONS = 250
TOP_K_DROP_ONE = 5
NUMBER_OF_NOISE_FEATURES = 3
REPRODUCIBILITY_ROWS = 300                       # number of folds re-run for the reproducibility check
RANDOM_SEED = 0
RESIDUAL_SCREEN_T_THRESHOLD = 3.5

HYPERPARAMETER_GRID = {                          # backend-agnostic names, translated per library
    "number_of_trees": [50, 100, 150, 300, 600],
    "learning_rate": [0.01, 0.03, 0.1],
    "max_depth": [2, 3, 4],
    "min_leaf_rows": [15, 30, 60, 120],
    "l2_regularization": [1.0, 20.0, 100.0],
    "column_fraction": [0.3, 0.5, 0.8],
    "row_fraction": [0.5, 0.7, 1.0],
}

SCORE: List[Dict[str, str]] = []
FINDINGS: List[str] = []


def flag(check_name: str, status: str, detail: str) -> None:
    SCORE.append({"check": check_name, "status": status, "detail": detail})
    print(f"  [{status:4s}] {check_name}: {detail}")


def banner(title: str) -> None:
    print(f"\n{'=' * 92}\n{title}\n{'=' * 92}")


# =============================================================================
# STATS UTILITIES (same definitions as evaluate_linear)
# =============================================================================
def qlike(error: np.ndarray) -> np.ndarray:
    """QLIKE on variance for log-vol errors e = y - forecast: r - log r - 1 with r = exp(2e)."""
    return np.exp(2 * error) - 2 * error - 1


def rmse(error: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.asarray(error, dtype=float) ** 2)))


def error_metrics(error: np.ndarray, true_values: np.ndarray) -> Dict[str, float]:
    sst = np.sum((true_values - true_values.mean()) ** 2)
    return {
        "n": len(error),
        "RMSE": rmse(error),
        "MAE": float(np.mean(np.abs(error))),
        "bias": float(np.mean(error)),
        "QLIKE": float(np.mean(qlike(error))),
        "R2": float(1 - np.sum(error ** 2) / sst),
    }


def newey_west_variance_of_mean(values: np.ndarray, lags: int) -> float:
    values = values - values.mean()
    n = len(values)
    total = values @ values / n
    for lag in range(1, lags + 1):
        total += 2 * (1 - lag / (lags + 1)) * (values[lag:] @ values[:-lag]) / n
    return total / n


def diebold_mariano(loss_model: np.ndarray, loss_benchmark: np.ndarray) -> Dict[str, float]:
    """mean_diff < 0 means the model has the lower loss."""
    difference = loss_model - loss_benchmark
    lags = max(1, int(round(len(difference) ** (1 / 3))))
    standard_error = math.sqrt(max(newey_west_variance_of_mean(difference, lags), 1e-18))
    statistic = difference.mean() / standard_error
    return {
        "mean_diff": float(difference.mean()),
        "stat": float(statistic),
        "p": float(2 * (1 - stats.norm.cdf(abs(statistic)))),
    }


def ols_with_hac(design: np.ndarray, response: np.ndarray, lags: int):
    coefficients = np.linalg.lstsq(design, response, rcond=None)[0]
    residuals = response - design @ coefficients
    scores = design * residuals[:, None]
    omega = scores.T @ scores
    for lag in range(1, lags + 1):
        cross = scores[lag:].T @ scores[:-lag]
        omega += (1 - lag / (lags + 1)) * (cross + cross.T)
    xtx_inverse = np.linalg.inv(design.T @ design)
    covariance = xtx_inverse @ omega @ xtx_inverse
    return coefficients, np.sqrt(np.diag(covariance)), covariance


def autocorrelations(values: np.ndarray, number_of_lags: int) -> np.ndarray:
    values = values - values.mean()
    denominator = values @ values
    return np.array([values[lag:] @ values[:-lag] / denominator for lag in range(1, number_of_lags + 1)])


def ljung_box_p_value(values: np.ndarray, number_of_lags: int) -> float:
    r = autocorrelations(values, number_of_lags)
    n = len(values)
    q = n * (n + 2) * np.sum(r ** 2 / (n - np.arange(1, number_of_lags + 1)))
    return float(stats.chi2.sf(q, number_of_lags))


def residual_r_squared(target_residual: np.ndarray, predicted_residual: np.ndarray) -> float:
    total = np.sum((target_residual - target_residual.mean()) ** 2)
    return float(1 - np.sum((target_residual - predicted_residual) ** 2) / total)


# =============================================================================
# LOADING
# =============================================================================
def load_run_outputs(run_directory: Path):
    predictions = pd.read_csv(run_directory / "tree_predictions.csv", parse_dates=["session_date", "train_start_date", "train_end_date"])
    importance_table = pd.read_csv(run_directory / "tree_feature_importance.csv", parse_dates=["session_date"])
    diagnostics = pd.read_csv(run_directory / "tree_fold_diagnostics.csv", parse_dates=["session_date", "train_start_date", "train_end_date"])
    config = json.loads((run_directory / "tree_run_config.json").read_text())
    return predictions.sort_values("session_date").reset_index(drop=True), importance_table, diagnostics, config


# =============================================================================
# PART A: diagnostics from the saved outputs
# =============================================================================
def part_a(predictions: pd.DataFrame, importance_table: pd.DataFrame, diagnostics: pd.DataFrame, config: dict, out_dir: Path) -> Dict[str, object]:
    banner("PART A: diagnostics from the saved tree outputs")
    results: Dict[str, object] = {}
    dates = predictions["session_date"]
    true_target = predictions["true_target"].to_numpy()
    ridge_forecast = predictions["ridge_prediction"].to_numpy()
    hybrid_forecast = predictions["hybrid_prediction"].to_numpy()
    predicted_residual = predictions["predicted_residual"].to_numpy()
    ridge_error = true_target - ridge_forecast
    hybrid_error = true_target - hybrid_forecast
    geometry = config.get("window_geometry", {})

    # ---- A1 integrity ----------------------------------------------------------------------------------------------
    print("\nA1. Output integrity")
    flag("dates sorted and unique", "PASS" if dates.is_monotonic_increasing and dates.is_unique else "FAIL", f"{len(predictions):,} sessions")
    main_columns = ["true_target", "ridge_prediction", "predicted_residual", "hybrid_prediction", "ridge_error", "hybrid_error"]
    flag("no NaN in forecasts and errors", "PASS" if np.isfinite(predictions[main_columns].to_numpy()).all() else "FAIL", "")
    identity_gap = max(
        np.abs(hybrid_forecast - (ridge_forecast + predicted_residual)).max(),
        np.abs(predictions["ridge_error"].to_numpy() - ridge_error).max(),
        np.abs(predictions["hybrid_error"].to_numpy() - hybrid_error).max(),
    )
    flag("saved columns are internally consistent", "PASS" if identity_gap < 1e-9 else "FAIL", f"max identity gap {identity_gap:.1e}")
    flag("training ends before the forecast origin", "PASS" if (predictions["train_end_date"] < dates).all() else "FAIL", "")
    training_sizes = predictions["n_train_rows"].unique()
    expected_window = geometry.get("train_window_rows")
    if expected_window is not None:
        flag(
            "training size equals the configured window",
            "PASS" if list(training_sizes) == [expected_window] else "WARN",
            f"sizes {training_sizes[:5]}, configured {expected_window}",
        )
    gaps = dates.diff().dt.days.dropna()
    flag(
        "calendar gaps between predicted sessions > 7 days",
        "PASS" if (gaps > 7).sum() == 0 else "WARN",
        f"{int((gaps > 7).sum())} gaps, largest {int(gaps.max())} days",
    )
    print(
        f"  backend: {config.get('backend')} | window {geometry.get('train_window_rows')} | step {geometry.get('step_rows')} | purge {geometry.get('purge_rows')} "
        f"| {len(config.get('feature_names', []))} features | sessions {dates.min():%Y-%m-%d} -> {dates.max():%Y-%m-%d}"
    )

    # ---- A2 metrics and benchmarks ----------------------------------------------------------------------------------
    print("\nA2. Metrics on identical sessions (benchmarks use only labels already realised at forecast time)")
    last_known = predictions["last_known_target"].to_numpy()
    target_series = pd.Series(true_target)
    forecasts = {
        "ridge": ridge_forecast,
        "HYBRID (ridge + tree)": hybrid_forecast,
        "persistence": last_known,
        "mean5": target_series.shift(1).rolling(5).mean().to_numpy(),
        "mean22": target_series.shift(1).rolling(22).mean().to_numpy(),
    }
    valid = np.all([np.isfinite(v) for v in forecasts.values()], axis=0)
    metric_table = pd.DataFrame({name: error_metrics(true_target[valid] - f[valid], true_target[valid]) for name, f in forecasts.items()}).T
    print(metric_table.round(4).to_string())
    metric_table.to_csv(out_dir / "metrics_vs_benchmarks.csv")
    results["metrics"] = metric_table
    rmse_ridge, rmse_hybrid = metric_table.loc["ridge", "RMSE"], metric_table.loc["HYBRID (ridge + tree)", "RMSE"]
    change_pct = 100 * (rmse_hybrid / rmse_ridge - 1)
    print(
        f"RMSE change hybrid vs ridge: {change_pct:+.2f}% | MSE skill of hybrid over ridge: {1 - (rmse_hybrid / rmse_ridge) ** 2:+.2%} | "
        f"QLIKE {metric_table.loc['ridge', 'QLIKE']:.4f} -> {metric_table.loc['HYBRID (ridge + tree)', 'QLIKE']:.4f}"
    )
    results["rmse_change_pct"] = change_pct

    dm_rows = []
    for benchmark_name in ("ridge", "persistence", "mean5", "mean22"):
        for loss_name, loss_function in (("squared", lambda x: x ** 2), ("qlike", qlike)):
            dm_rows.append({
                "hybrid_vs": benchmark_name,
                "loss": loss_name,
                **diebold_mariano(
                    loss_function(true_target[valid] - hybrid_forecast[valid]),
                    loss_function(true_target[valid] - forecasts[benchmark_name][valid]),
                ),
            })
    dm_table = pd.DataFrame(dm_rows)
    print("\nDiebold-Mariano, HYBRID against each benchmark (negative mean_diff = hybrid better):")
    print(dm_table.round(5).to_string(index=False))
    dm_table.to_csv(out_dir / "dm_tests_hybrid_vs_benchmarks.csv", index=False)
    squared_vs_ridge = dm_table[(dm_table["hybrid_vs"] == "ridge") & (dm_table["loss"] == "squared")].iloc[0]
    qlike_vs_ridge = dm_table[(dm_table["hybrid_vs"] == "ridge") & (dm_table["loss"] == "qlike")].iloc[0]
    results["dm_vs_ridge_p"] = float(squared_vs_ridge["p"])
    if squared_vs_ridge["mean_diff"] < 0 and squared_vs_ridge["p"] < 0.05:
        flag("tree improves on ridge (squared loss)", "PASS", f"RMSE {change_pct:+.2f}%, DM p={squared_vs_ridge['p']:.4f}; QLIKE DM p={qlike_vs_ridge['p']:.3f}")
    elif squared_vs_ridge["mean_diff"] > 0 and squared_vs_ridge["p"] < 0.05:
        flag("tree improves on ridge (squared loss)", "WARN", f"hybrid is significantly WORSE (RMSE {change_pct:+.2f}%, p={squared_vs_ridge['p']:.4f})")
        FINDINGS.append(
            f"The hybrid is significantly worse than the ridge alone (RMSE {change_pct:+.2f}%): the tree is overfitting or adding noise. "
            f"Shrink it (fewer trees, lower learning rate, larger leaves) or use a longer window."
        )
    else:
        flag("tree improves on ridge (squared loss)", "WARN", f"no significant gain (RMSE {change_pct:+.2f}%, DM p={squared_vs_ridge['p']:.3f})")
        FINDINGS.append(
            f"No significant gain from the tree (RMSE {change_pct:+.2f}%, DM p={squared_vs_ridge['p']:.2f}). "
            f"Check the benchmark section (B3) to see whether simple linear fixes already capture what the tree finds."
        )
    if change_pct < -20:
        flag("gain plausibility", "FAIL", f"RMSE {change_pct:+.1f}% from a residual model is far beyond what weak daily signals allow: audit for leakage")
    elif change_pct < -8:
        flag("gain plausibility", "WARN", f"RMSE {change_pct:+.1f}% is larger than typical for a residual stage (1-3%): verify with the leakage battery")
    else:
        flag("gain plausibility", "PASS", f"RMSE {change_pct:+.2f}% is within the plausible range for a residual stage")

    # ---- A3 what the tree learned: calibration of its correction ---------------------------------------------------
    print("\nA3. Calibration of the tree correction (regress the ridge error on the predicted residual)")
    r2_residual = residual_r_squared(ridge_error, predicted_residual)
    correlation = float(np.corrcoef(ridge_error, predicted_residual)[0, 1])
    design = np.column_stack([np.ones(len(predicted_residual)), predicted_residual])
    coefficients, standard_errors, _ = ols_with_hac(design, ridge_error, lags=5)
    slope, slope_se = float(coefficients[1]), float(standard_errors[1])
    print(
        f"out-of-sample R2 of the predicted residual: {r2_residual:+.4f} | correlation {correlation:+.3f} | slope of ridge error on prediction {slope:.3f} "
        f"(HAC se {slope_se:.3f}) | intercept {coefficients[0]:+.4f}"
    )
    results.update(residual_r2=r2_residual, correction_slope=slope)
    if slope - 2 * slope_se > 1:
        flag("tree correction scale", "WARN", f"slope {slope:.2f} > 1: the tree UNDER-corrects (more trees / higher learning rate could help)")
        FINDINGS.append(f"The tree under-corrects (slope {slope:.2f}): its corrections point the right way but are too small.")
    elif slope + 2 * slope_se < 1:
        flag("tree correction scale", "WARN", f"slope {slope:.2f} < 1: the tree OVER-corrects (shrink its output or regularize more)")
        FINDINGS.append(f"The tree over-corrects (slope {slope:.2f}): scaling its output by about {max(slope, 0):.2f}, or stronger regularization, should help.")
    else:
        flag("tree correction scale", "PASS", f"slope {slope:.2f} (band {slope - 2 * slope_se:.2f}..{slope + 2 * slope_se:.2f}) includes 1")
    hit_rate = float(np.mean(np.sign(predicted_residual) == np.sign(ridge_error)))
    hit_p = float(stats.binomtest(int(np.sum(np.sign(predicted_residual) == np.sign(ridge_error))), len(ridge_error), 0.5).pvalue)
    print(f"sign hit rate of the correction: {hit_rate:.1%} (binomial p={hit_p:.4f})")

    decile = pd.DataFrame({"pred": predicted_residual, "actual": ridge_error}).assign(bin=pd.qcut(predicted_residual, 10, labels=False, duplicates="drop"))
    decile_table = decile.groupby("bin").agg(n=("actual", "size"), mean_predicted_correction=("pred", "mean"), mean_actual_ridge_error=("actual", "mean"))
    decile_table["gap"] = decile_table["mean_actual_ridge_error"] - decile_table["mean_predicted_correction"]
    print("\nPredicted-correction deciles (actual ridge error should rise with the prediction, slope near 1):")
    print(decile_table.round(4).to_string())
    decile_table.to_csv(out_dir / "correction_deciles.csv")
    results["deciles"] = decile_table
    monotonic_rho = stats.spearmanr(decile_table["mean_predicted_correction"], decile_table["mean_actual_ridge_error"])[0]
    print(f"Spearman correlation across deciles: {monotonic_rho:+.2f}")

    mz_hybrid = ols_with_hac(np.column_stack([np.ones(len(hybrid_forecast)), hybrid_forecast]), true_target, 5)
    mz_ridge = ols_with_hac(np.column_stack([np.ones(len(ridge_forecast)), ridge_forecast]), true_target, 5)
    print(f"\nMincer-Zarnowitz slope (actual on forecast): ridge {mz_ridge[0][1]:.3f} (se {mz_ridge[1][1]:.3f}) | hybrid {mz_hybrid[0][1]:.3f} (se {mz_hybrid[1][1]:.3f})")
    results["mz_slopes"] = (float(mz_ridge[0][1]), float(mz_hybrid[0][1]))
    flag(
        "hybrid calibration (MZ slope)",
        "PASS" if abs(mz_hybrid[0][1] - 1) < 2 * mz_hybrid[1][1] + 0.02 else "WARN",
        f"hybrid slope {mz_hybrid[0][1]:.3f} vs ridge {mz_ridge[0][1]:.3f}",
    )

    # ---- A4 yearly ------------------------------------------------------------------------------------------------------
    print("\nA4. Performance by year (hybrid vs ridge)")
    yearly_rows = []
    for year, group in predictions.assign(year=dates.dt.year).groupby("year"):
        group_ridge_error = (group["true_target"] - group["ridge_prediction"]).to_numpy()
        group_hybrid_error = (group["true_target"] - group["hybrid_prediction"]).to_numpy()
        yearly_rows.append({
            "year": year,
            "n": len(group),
            "RMSE_ridge": rmse(group_ridge_error),
            "RMSE_hybrid": rmse(group_hybrid_error),
            "change_pct": 100 * (rmse(group_hybrid_error) / rmse(group_ridge_error) - 1),
            "QLIKE_ridge": float(qlike(group_ridge_error).mean()),
            "QLIKE_hybrid": float(qlike(group_hybrid_error).mean()),
            "residual_R2": residual_r_squared(group_ridge_error, group["predicted_residual"].to_numpy()) if len(group) > 10 else np.nan,
        })
    yearly = pd.DataFrame(yearly_rows)
    print(yearly.round(4).to_string(index=False))
    yearly.to_csv(out_dir / "yearly.csv", index=False)
    results["yearly"] = yearly
    years_better = int((yearly["change_pct"] < 0).sum())
    flag("hybrid beats ridge in most years", "PASS" if years_better >= 0.7 * len(yearly) else "WARN", f"{years_better} of {len(yearly)} years")

    # ---- A5 regimes -------------------------------------------------------------------------------------------------------
    print("\nA5. Where does the tree help? (ridge vs hybrid RMSE inside each bucket)")
    regime_rows = []

    def add_bucket(split: str, bucket: str, mask: np.ndarray) -> None:
        if mask.sum() > 20:
            regime_rows.append({
                "split": split,
                "bucket": bucket,
                "n": int(mask.sum()),
                "RMSE_ridge": rmse(ridge_error[mask]),
                "RMSE_hybrid": rmse(hybrid_error[mask]),
                "change_pct": 100 * (rmse(hybrid_error[mask]) / rmse(ridge_error[mask]) - 1),
                "bias_ridge": float(ridge_error[mask].mean()),
                "bias_hybrid": float(hybrid_error[mask].mean()),
            })

    tercile = pd.qcut(ridge_forecast, 3, labels=["low-vol forecast", "mid", "high-vol forecast"])
    for label in tercile.categories:
        add_bucket("ridge forecast tercile", str(label), np.asarray(tercile == label))
    weekday = dates.dt.weekday.to_numpy()
    for code, name in enumerate(["Mon", "Tue", "Wed", "Thu", "Fri"]):
        add_bucket("origin weekday", f"{name}->next", weekday == code)
    half = len(predictions) // 2
    add_bucket("half", "first half", np.arange(len(predictions)) < half)
    add_bucket("half", "second half", np.arange(len(predictions)) >= half)
    quartile = pd.qcut(np.abs(predicted_residual), 4, labels=["smallest |correction|", "q2", "q3", "largest |correction|"], duplicates="drop")
    for label in quartile.categories:
        add_bucket("size of the tree correction", str(label), np.asarray(quartile == label))
    regimes = pd.DataFrame(regime_rows)
    print(regimes.round(4).to_string(index=False))
    regimes.to_csv(out_dir / "regimes.csv", index=False)
    results["regimes"] = regimes
    largest = regimes[regimes["bucket"] == "largest |correction|"]
    if len(largest) and largest["change_pct"].iloc[0] > 0:
        FINDINGS.append(
            "When the tree makes its largest corrections it is worse than the ridge: its confident calls are not reliable. "
            "Shrink the output or regularize more."
        )

    # ---- A6 residual diagnostics -------------------------------------------------------------------------------------------
    print("\nA6. Residual diagnostics (ridge error vs hybrid error)")
    for label, error in (("ridge", ridge_error), ("hybrid", hybrid_error)):
        acf = autocorrelations(error, 22)
        print(
            f"{label:6s}: mean {error.mean():+.4f} sd {error.std():.4f} skew {stats.skew(error):+.3f} ex.kurtosis {stats.kurtosis(error):+.3f} | "
            f"ACF 1-5 {np.round(acf[:5], 3).tolist()} lag10 {acf[9]:+.3f} | Ljung-Box(10) p={ljung_box_p_value(error, 10):.4f} | ARCH p={ljung_box_p_value(error ** 2, 10):.4f}"
        )
    acf_ridge, acf_hybrid = autocorrelations(ridge_error, 10), autocorrelations(hybrid_error, 10)
    results["acf_hybrid"] = autocorrelations(hybrid_error, 22)
    lb_ridge, lb_hybrid = ljung_box_p_value(ridge_error, 10), ljung_box_p_value(hybrid_error, 10)
    flag(
        "hybrid residual autocorrelation (Ljung-Box 10)",
        "PASS" if lb_hybrid > 0.05 else "WARN",
        f"hybrid p={lb_hybrid:.4f} (ridge p={lb_ridge:.4f}); lag5 {acf_hybrid[4]:+.3f} vs {acf_ridge[4]:+.3f}",
    )
    if lb_hybrid <= 0.05:
        FINDINGS.append(
            f"Hybrid errors are still autocorrelated (lag 5 {acf_hybrid[4]:+.3f}, lag 10 {acf_hybrid[9]:+.3f}): weekday / event structure remains. "
            f"Check the residual screen (B7)."
        )
    weekday_means = pd.DataFrame({"weekday": weekday, "ridge": ridge_error, "hybrid": hybrid_error}).groupby("weekday")[["ridge", "hybrid"]].mean()
    weekday_means.index = ["Mon", "Tue", "Wed", "Thu", "Fri"][: len(weekday_means)]
    print("\nMean error by origin weekday (target = next session):")
    print(weekday_means.round(4).to_string())
    results["weekday_means"] = weekday_means

    # ---- A7 tails ------------------------------------------------------------------------------------------------------------
    print("\nA7. Tail behaviour")
    for label, error in (("ridge", ridge_error), ("hybrid", hybrid_error)):
        squared = error ** 2
        order = np.argsort(-squared)
        print(
            f"{label:6s}: worst 1% of days = {squared[order[: max(1, len(squared) // 100)]].sum() / squared.sum():.1%} of squared error | "
            f"worst 5% = {squared[order[: max(1, len(squared) // 20)]].sum() / squared.sum():.1%}"
        )
    worst_order = np.argsort(-np.abs(ridge_error))[:15]
    worst_table = predictions.iloc[worst_order][["session_date"]].assign(
        ridge_error=ridge_error[worst_order],
        tree_correction=predicted_residual[worst_order],
        hybrid_error=hybrid_error[worst_order],
    )
    print("\nThe 15 largest ridge errors and what the tree did with them:")
    print(worst_table.round(3).to_string(index=False))
    worst_table.to_csv(out_dir / "worst_days.csv", index=False)
    correct_direction = float(np.mean(np.sign(worst_table["tree_correction"]) == np.sign(worst_table["ridge_error"])))
    top5_mask = np.abs(ridge_error) >= np.quantile(np.abs(ridge_error), 0.95)
    tail_change = 100 * (rmse(hybrid_error[top5_mask]) / rmse(ridge_error[top5_mask]) - 1)
    print(f"on the 5% largest ridge errors the hybrid RMSE changes by {tail_change:+.1f}% | tree moved the right way on {correct_direction:.0%} of the 15 worst days")
    results["tail_change_pct"] = tail_change

    # ---- A8 rolling stability -------------------------------------------------------------------------------------------------
    print("\nA8. Rolling stability")
    rolling = pd.DataFrame({"date": dates, "se_ridge": ridge_error ** 2, "se_hybrid": hybrid_error ** 2})
    rolling["rmse_ridge"] = np.sqrt(rolling["se_ridge"].rolling(ROLLING_WINDOW_SESSIONS).mean())
    rolling["rmse_hybrid"] = np.sqrt(rolling["se_hybrid"].rolling(ROLLING_WINDOW_SESSIONS).mean())
    rolling["gain_pct"] = 100 * (rolling["rmse_hybrid"] / rolling["rmse_ridge"] - 1)
    rolling["cumulative_se_advantage"] = (rolling["se_ridge"] - rolling["se_hybrid"]).cumsum()
    share_better = float((rolling["gain_pct"].dropna() < 0).mean())
    longest_streak, streak = 0, 0
    for is_worse in (rolling["gain_pct"].dropna() > 0):
        streak = streak + 1 if is_worse else 0
        longest_streak = max(longest_streak, streak)
    print(
        f"rolling {ROLLING_WINDOW_SESSIONS}-session RMSE change: min {rolling['gain_pct'].min():+.1f}%, median {rolling['gain_pct'].median():+.1f}%, max {rolling['gain_pct'].max():+.1f}% "
        f"| hybrid better in {share_better:.0%} of windows | longest run of windows where it is worse: {longest_streak} sessions"
    )
    flag("rolling advantage over ridge", "PASS" if share_better > 0.7 else "WARN", f"hybrid better in {share_better:.0%} of rolling windows")
    results["rolling"] = rolling

    # ---- A9 overfitting gauge ---------------------------------------------------------------------------------------------------
    print("\nA9. Overfitting gauge from the fold diagnostics")
    in_sample_r2 = float(diagnostics["train_in_sample_r2"].mean())
    print(
        f"mean in-sample R2 of the tree on its training window: {in_sample_r2:.3f} | out-of-sample R2 of its correction: {r2_residual:+.4f} | "
        f"mean trees {diagnostics['number_of_trees_fitted'].mean():.0f} | mean features used {diagnostics['number_of_features_used'].mean():.1f} of {len(config.get('feature_names', []))} "
        f"| mean fit {1000 * diagnostics['fit_seconds'].mean():.0f} ms | total {diagnostics['fit_seconds'].sum() / 60:.1f} min"
    )
    gap_ratio = in_sample_r2 / max(r2_residual, 1e-4)
    flag(
        "in-sample vs out-of-sample fit",
        "WARN" if (in_sample_r2 > 0.25 and r2_residual < 0.02) else "PASS",
        f"in-sample R2 {in_sample_r2:.2f} vs out-of-sample {r2_residual:+.3f}" + (" (the tree memorises its window)" if in_sample_r2 > 0.25 and r2_residual < 0.02 else ""),
    )
    if in_sample_r2 > 0.25 and r2_residual < 0.02:
        FINDINGS.append(
            f"The tree fits {in_sample_r2:.0%} of its training residual but only {r2_residual:.1%} out of sample: "
            f"reduce capacity (depth 2, larger min leaf rows, fewer trees, stronger L2)."
        )
    results["in_sample_r2"] = in_sample_r2

    # ---- A10 importance stability -------------------------------------------------------------------------------------------------
    print("\nA10. Feature importance (total gain share)")
    feature_names = [c for c in importance_table.columns if c not in ("session_date", "fold_id")]
    gains = importance_table[feature_names]
    share = gains.div(gains.sum(axis=1).replace(0, np.nan), axis=0)
    summary = pd.DataFrame({
        "mean_gain_share": share.mean(),
        "std_gain_share": share.std(),
        "share_of_folds_used": (gains > 0).mean(),
    }).sort_values("mean_gain_share", ascending=False)
    print(summary.head(15).round(4).to_string())
    summary.to_csv(out_dir / "importance_summary_eval.csv")
    results["importance_summary"] = summary
    first_half, second_half = share.iloc[: len(share) // 2].mean(), share.iloc[len(share) // 2:].mean()
    rank_stability = float(stats.spearmanr(first_half, second_half)[0])
    top3_share = float(summary["mean_gain_share"].head(3).sum())
    unused = summary[summary["share_of_folds_used"] == 0].index.tolist()
    print(f"rank correlation of importance between the first and second half: {rank_stability:+.2f} | top-3 features hold {top3_share:.0%} of the gain | never used: {unused}")
    flag("importance stability", "PASS" if rank_stability > 0.6 else "WARN", f"rank correlation {rank_stability:+.2f} between halves")
    if unused:
        FINDINGS.append(f"Features never used by the tree (safe to remove from the whitelist): {unused}.")
    if top3_share > 0.7:
        FINDINGS.append(f"Three features carry {top3_share:.0%} of the gain: check them (and the ridge_prediction feature) for dominance in B2.")
    return results


# =============================================================================
# PART B helpers
# =============================================================================
def execute_tree_run(
    model_module,
    dataset,
    backend: str,
    hyperparameters: dict,
    train_window_rows: Optional[int],
    min_train_rows: int,
    step_rows: int,
    purge_rows: int,
    keep_importance: bool = False,
) -> Tuple[pd.DataFrame, Optional[pd.DataFrame]]:
    """One walk-forward with the production code; prints are silenced."""
    temporary_directory = tempfile.mkdtemp() if keep_importance else None
    with contextlib.redirect_stdout(io.StringIO()):
        table = model_module.run_tree_walk_forward(
            dataset,
            out_dir=temporary_directory,
            backend=backend,
            hyperparameters=dict(hyperparameters),
            train_window_rows=train_window_rows,
            min_train_rows=min_train_rows,
            test_window_rows=step_rows,
            step_rows=step_rows,
            purge_rows=purge_rows,
            save_outputs=keep_importance,
        )
    importance_summary = pd.read_csv(Path(temporary_directory) / "tree_importance_summary.csv", index_col=0) if keep_importance else None
    return table, importance_summary


def summarize_run(table: pd.DataFrame, label: str) -> Dict[str, object]:
    ridge_error = table["true_target"].to_numpy() - table["ridge_prediction"].to_numpy()
    hybrid_error = table["true_target"].to_numpy() - table["hybrid_prediction"].to_numpy()
    return {
        "setting": label,
        "n": len(table),
        "RMSE_ridge": rmse(ridge_error),
        "RMSE_hybrid": rmse(hybrid_error),
        "change_pct": 100 * (rmse(hybrid_error) / rmse(ridge_error) - 1),
        "QLIKE_change": float(qlike(hybrid_error).mean() - qlike(ridge_error).mean()),
        "residual_R2": residual_r_squared(ridge_error, table["predicted_residual"].to_numpy()),
        "DM_p_vs_ridge": diebold_mariano(hybrid_error ** 2, ridge_error ** 2)["p"],
    }


def restrict_to_period(table: pd.DataFrame, first_date=None, last_date=None) -> pd.DataFrame:
    mask = np.ones(len(table), dtype=bool)
    if first_date is not None:
        mask &= (table["session_date"] >= first_date).to_numpy()
    if last_date is not None:
        mask &= (table["session_date"] < last_date).to_numpy()
    return table[mask]


def make_dataset_variant(prep_module, dataset, aligned_table: Optional[pd.DataFrame] = None, feature_names: Optional[List[str]] = None):
    return prep_module.TreeDataset(
        aligned_table=(dataset.aligned_table if aligned_table is None else aligned_table),
        feature_names=(dataset.feature_names if feature_names is None else feature_names),
        metadata=dataset.metadata,
    )


def apply_setting(base_hyperparameters: dict, backend: str, setting_name: str, value) -> dict:
    parameters = dict(base_hyperparameters)
    if setting_name == "number_of_trees":
        parameters["n_estimators"] = value
    elif setting_name == "learning_rate":
        parameters["learning_rate"] = value
    elif setting_name == "max_depth":
        parameters["max_depth"] = value
        if backend == "lightgbm":
            parameters["num_leaves"] = 2 ** value - 1
    elif setting_name == "min_leaf_rows":
        parameters["min_child_samples" if backend == "lightgbm" else "min_child_weight"] = value
    elif setting_name == "l2_regularization":
        parameters["reg_lambda"] = value
    elif setting_name == "column_fraction":
        parameters["colsample_bytree"] = value
    elif setting_name == "row_fraction":
        parameters["subsample"] = value
    return parameters


def current_setting_value(base_hyperparameters: dict, backend: str, setting_name: str):
    lookup = {
        "number_of_trees": "n_estimators",
        "learning_rate": "learning_rate",
        "max_depth": "max_depth",
        "min_leaf_rows": "min_child_samples" if backend == "lightgbm" else "min_child_weight",
        "l2_regularization": "reg_lambda",
        "column_fraction": "colsample_bytree",
        "row_fraction": "subsample",
    }
    return base_hyperparameters.get(lookup[setting_name])


def feature_group(feature_name: str) -> str:
    if feature_name == "ridge_prediction":
        return "ridge_prediction"
    if feature_name.startswith("liq_"):
        return "liquidity"
    if feature_name.startswith(("act_", "tick_per_vol", "rv_share", "rv_top3", "rv_max", "rv_tick")):
        return "activity"
    if feature_name.startswith("range_"):
        return "range"
    if feature_name in ("target_dow",) or feature_name.startswith("dow_"):
        return "calendar"
    return "volatility"


def rolling_linear_recalibration(session_dates, ridge_prediction: np.ndarray, ridge_error: np.ndarray, window_rows: int, include_weekday: bool) -> np.ndarray:
    """Predict the ridge error with a rolling OLS: error ~ 1 + ridge_prediction (+ weekday dummies of the target session)."""
    number_of_rows = len(ridge_error)
    design_columns = [np.ones(number_of_rows), ridge_prediction]
    if include_weekday:
        target_weekday_code = ((pd.DatetimeIndex(session_dates).weekday + 1) % 5) + 1        # 1 = Monday .. 5 = Friday, of the session after the origin
        design_columns += [(target_weekday_code == code).astype(float) for code in (1, 2, 3, 4)]
    design = np.column_stack(design_columns)
    predicted = np.full(number_of_rows, np.nan)
    for row in range(window_rows, number_of_rows):
        train_design, train_error = design[row - window_rows:row], ridge_error[row - window_rows:row]
        coefficients = np.linalg.solve(train_design.T @ train_design + 1e-8 * np.eye(design.shape[1]), train_design.T @ train_error)
        predicted[row] = design[row] @ coefficients
    return predicted


# =============================================================================
# PART B: experiments
# =============================================================================
def part_b(predictions: pd.DataFrame, config: dict, results_a: dict, out_dir: Path, run_hyperparameters: bool) -> Dict[str, object]:
    banner("PART B: re-running the tree (leakage battery, benchmarks, windows, features, hyper-parameters)")
    started_at = time.time()
    results: Dict[str, object] = {}
    prep_module = _import_sibling(PREPROCESSING_MODULE_NAME)
    model_module = _import_sibling(TREE_MODEL_MODULE_NAME)
    metadata = config["dataset_metadata"]
    backend = config["backend"]
    hyperparameters = config["hyperparameters"]
    geometry = config["window_geometry"]
    production_window = geometry.get("train_window_rows")
    min_train_rows = geometry.get("min_train_rows", 500)
    base_window = production_window if production_window is not None else min_train_rows
    step = SWEEP_STEP_ROWS if not QUICK else max(SWEEP_STEP_ROWS, 10)
    random_generator = np.random.default_rng(RANDOM_SEED)

    ridge_path, features_directory = Path(metadata["ridge_predictions_path"]), Path(metadata["features_directory"])
    if not ridge_path.exists() or not features_directory.exists():
        flag("Part B inputs", "SKIP", f"ridge file or feature folder not found ({ridge_path}, {features_directory}): Part B skipped")
        return results
    dataset = prep_module.build_tree_dataset(
        ridge_predictions_path=ridge_path,
        features_directory=features_directory,
        feature_names=config["feature_names"],
        allow_null_features=metadata.get("allow_null_features", True),
        verbose=False,
    )
    table_all = dataset.aligned_table
    number_of_rows = len(table_all)
    print(f"dataset rebuilt: {number_of_rows:,} aligned rows | backend {backend} | production window {production_window} | sweep refit step {step}")
    first_sweep_date = table_all["session_date"].iloc[base_window]

    def run(variant, label, window=production_window, purge=0, parameters=hyperparameters, importance=False, min_train=min_train_rows):
        return execute_tree_run(model_module, variant, backend, parameters, window, min_train, step, purge, keep_importance=importance)

    # baseline for all comparisons (same window, refit every `step` rows)
    baseline_table, baseline_importance = run(dataset, "baseline", importance=True)
    baseline_summary = summarize_run(baseline_table, "baseline (production setting, sweep step)")
    results["baseline"] = baseline_summary
    print(
        f"baseline at refit step {step}: RMSE ridge {baseline_summary['RMSE_ridge']:.4f} -> hybrid {baseline_summary['RMSE_hybrid']:.4f} "
        f"({baseline_summary['change_pct']:+.2f}%), residual R2 {baseline_summary['residual_R2']:+.4f}"
    )

    # ---- B1 reproducibility ----------------------------------------------------------------------------------------------
    print("\nB1. Does the re-run reproduce the saved predictions?")
    subset_rows = base_window + REPRODUCIBILITY_ROWS + geometry.get("purge_rows", 0)
    if subset_rows < number_of_rows:
        subset = make_dataset_variant(prep_module, dataset, aligned_table=table_all.iloc[-subset_rows:].reset_index(drop=True))
        with contextlib.redirect_stdout(io.StringIO()):
            rerun = model_module.run_tree_walk_forward(
                subset,
                out_dir=None,
                backend=backend,
                hyperparameters=dict(hyperparameters),
                train_window_rows=production_window,
                min_train_rows=min_train_rows,
                test_window_rows=geometry.get("test_window_rows", 5),
                step_rows=geometry.get("step_rows", 5),
                purge_rows=geometry.get("purge_rows", 0),
                save_outputs=False,
            )
        saved = predictions.set_index("session_date")["predicted_residual"]
        common_dates = saved.index.intersection(rerun["session_date"])
        difference = (
            float(np.abs(saved.loc[common_dates].to_numpy() - rerun.set_index("session_date").loc[common_dates, "predicted_residual"].to_numpy()).max())
            if len(common_dates)
            else np.nan
        )
        flag(
            "re-run reproduces the saved predictions",
            "PASS" if len(common_dates) > 0 and difference < 1e-9 else "WARN",
            f"max abs diff {difference:.2e} on {len(common_dates)} sessions (a different value means non-deterministic fits or changed code / data)",
        )
    else:
        flag("re-run reproduces the saved predictions", "SKIP", "dataset shorter than the reproducibility subset")

    # ---- B2 leakage battery --------------------------------------------------------------------------------------------------
    leakage_rows: List[Dict[str, object]] = []
    if RUN_LEAKAGE_BATTERY:
        print("\nB2. Leakage battery for the stacked model")
        # (a) the first stage is out of sample by construction
        ridge_file = pd.read_csv(ridge_path, parse_dates=["session_date"] + [c for c in ("train_end",) if c in pd.read_csv(ridge_path, nrows=1).columns])
        if "train_end" in ridge_file.columns:
            ridge_ok = bool((ridge_file["train_end"] < ridge_file["session_date"]).all())
            flag(
                "ridge stage is out of sample (train_end < origin)",
                "PASS" if ridge_ok else "FAIL",
                "every ridge forecast was fitted on earlier rows only" if ridge_ok else "a ridge forecast used training rows at or after its origin",
            )

        # (b) look-ahead perturbation: alter everything after the midpoint, earlier tree predictions must not move
        midpoint = number_of_rows // 2
        altered_table = table_all.copy()
        altered_table.loc[midpoint + 1:, dataset.feature_names] = altered_table.loc[midpoint + 1:, dataset.feature_names] * 3 + 7
        altered_table.loc[midpoint + 1:, "residual_target"] = altered_table.loc[midpoint + 1:, "residual_target"] * 5 + 2
        altered_run, _ = run(make_dataset_variant(prep_module, dataset, aligned_table=altered_table), "perturbed")
        midpoint_date = table_all["session_date"].iloc[midpoint]
        base_before = baseline_table[baseline_table["session_date"] <= midpoint_date].set_index("session_date")["predicted_residual"]
        altered_before = altered_run[altered_run["session_date"] <= midpoint_date].set_index("session_date")["predicted_residual"]
        perturbation_gap = float(np.abs(base_before - altered_before.loc[base_before.index]).max())
        flag("look-ahead perturbation (future rows altered)", "PASS" if perturbation_gap < 1e-9 else "FAIL", f"predictions before the altered point change by at most {perturbation_gap:.1e}")
        leakage_rows.append({"test": "look_ahead_perturbation_max_diff", "value": perturbation_gap})

        # (c) shuffled-label placebo
        shuffled_table = table_all.copy()
        shuffled_table["residual_target"] = random_generator.permutation(shuffled_table["residual_target"].to_numpy())
        shuffled_run, _ = run(make_dataset_variant(prep_module, dataset, aligned_table=shuffled_table), "shuffled")
        shuffled_summary = summarize_run(shuffled_run, "shuffled label")
        flag(
            "shuffled-label placebo",
            "PASS" if (shuffled_summary["residual_R2"] < 0.01 and abs(shuffled_summary["change_pct"]) < 1.5) else "FAIL",
            f"residual R2 {shuffled_summary['residual_R2']:+.4f}, RMSE change {shuffled_summary['change_pct']:+.2f}% (a model fitted to noise should gain nothing)",
        )
        leakage_rows.append({"test": "shuffled_label_residual_R2", "value": shuffled_summary["residual_R2"]})

        # (d) next-row label placebo: predict the residual of the session AFTER the usual target
        next_label_table = table_all.copy()
        next_label_table["residual_target"] = next_label_table["residual_target"].shift(-1)
        next_label_table = next_label_table.iloc[:-1].reset_index(drop=True)
        next_label_run, _ = run(make_dataset_variant(prep_module, dataset, aligned_table=next_label_table), "next label")
        next_actual = next_label_table.set_index("session_date").loc[next_label_run["session_date"], "residual_target"].to_numpy()
        next_r2 = residual_r_squared(next_actual, next_label_run["predicted_residual"].to_numpy())
        flag(
            "next-row label placebo",
            "PASS" if next_r2 <= baseline_summary["residual_R2"] + 0.02 else "WARN",
            f"residual R2 {next_r2:+.4f} when predicting one session further ahead vs {baseline_summary['residual_R2']:+.4f} for the real target (farther should not be easier)",
        )
        leakage_rows.append({"test": "next_label_residual_R2", "value": next_r2})

        # (e) positive control: a feature that IS the current label must be found immediately
        control_table = table_all.copy()
        control_table["control_leak"] = control_table["residual_target"]
        control_run, control_importance = run(
            make_dataset_variant(prep_module, dataset, aligned_table=control_table, feature_names=dataset.feature_names + ["control_leak"]),
            "control",
            importance=True,
        )
        control_summary = summarize_run(control_run, "positive control")
        leak_share = float(control_importance.loc["control_leak", "mean_gain_share"])
        flag(
            "positive control (a leaky feature is detected)",
            "PASS" if (control_summary["residual_R2"] > 0.5 and leak_share > 0.5) else "WARN",
            f"with a deliberately leaky feature residual R2 {control_summary['residual_R2']:+.3f}, gain share {leak_share:.2f}: the tests have power"
            if control_summary["residual_R2"] > 0.5
            else f"residual R2 only {control_summary['residual_R2']:+.3f}: the pipeline did not exploit a perfect leak, check the fit settings",
        )
        leakage_rows.append({"test": "positive_control_residual_R2", "value": control_summary["residual_R2"]})

        # (f) purge sensitivity
        purge_rows = [{"purge": 0, **baseline_summary}]
        for purge in PURGES_TO_TEST:
            purge_table, _ = run(dataset, f"purge {purge}", purge=purge)
            purge_rows.append({"purge": purge, **summarize_run(purge_table, f"purge {purge}")})
        purge_frame = pd.DataFrame(purge_rows)[["purge", "n", "RMSE_ridge", "RMSE_hybrid", "change_pct", "residual_R2"]]
        print("\nPurge sensitivity (gain over the ridge measured on each run's own sessions):")
        print(purge_frame.round(4).to_string(index=False))
        purge_frame.to_csv(out_dir / "purge_sensitivity.csv", index=False)
        results["purge"] = purge_frame
        drop_in_gain = float(
            purge_frame.loc[purge_frame["purge"] == PURGES_TO_TEST[0], "change_pct"].iloc[0]
            - purge_frame.loc[purge_frame["purge"] == 0, "change_pct"].iloc[0]
        )
        flag(
            "purge sensitivity (0 -> %d)" % PURGES_TO_TEST[0],
            "PASS" if drop_in_gain < 1.0 else ("WARN" if drop_in_gain < 3.0 else "FAIL"),
            f"the gain over the ridge changes by {drop_in_gain:+.2f} percentage points; a one-session label needs no purge, a cliff would indicate overlap or leakage",
        )

        # (g) single-feature dominance (drop-one on the most important features)
        top_features = baseline_importance.sort_values("mean_gain_share", ascending=False).head(TOP_K_DROP_ONE).index.tolist()
        dominance_rows = []
        for feature_name in top_features:
            reduced_names = [name for name in dataset.feature_names if name != feature_name]
            reduced_table, _ = run(make_dataset_variant(prep_module, dataset, feature_names=reduced_names), f"- {feature_name}")
            summary = summarize_run(reduced_table, f"- {feature_name}")
            dominance_rows.append({
                "dropped_feature": feature_name,
                "gain_share": float(baseline_importance.loc[feature_name, "mean_gain_share"]),
                "change_pct_without": summary["change_pct"],
                "loss_of_gain_pp": summary["change_pct"] - baseline_summary["change_pct"],
            })
        dominance_frame = pd.DataFrame(dominance_rows)
        print("\nDrop-one on the most important features (loss_of_gain_pp > 0: the feature helps):")
        print(dominance_frame.round(4).to_string(index=False))
        dominance_frame.to_csv(out_dir / "top_feature_drop_one.csv", index=False)
        results["drop_one"] = dominance_frame
        worst_loss = float(dominance_frame["loss_of_gain_pp"].max())
        flag(
            "single-feature dominance (drop-one)",
            "PASS" if worst_loss < 5 else ("WARN" if worst_loss < 15 else "FAIL"),
            f"removing the single most useful feature costs {worst_loss:.1f} percentage points of gain" + ("" if worst_loss < 5 else ": audit that feature for look-ahead"),
        )

        # (h) noise features: importance floor and cost of irrelevant columns
        noise_table = table_all.copy()
        noise_names = []
        for index in range(NUMBER_OF_NOISE_FEATURES):
            noise_names.append(f"noise_feature_{index + 1}")
            noise_table[noise_names[-1]] = random_generator.normal(size=number_of_rows)
        noise_run, noise_importance = run(
            make_dataset_variant(prep_module, dataset, aligned_table=noise_table, feature_names=dataset.feature_names + noise_names),
            "noise",
            importance=True,
        )
        noise_floor = float(noise_importance.loc[noise_names, "mean_gain_share"].mean())
        real_importance = noise_importance.drop(index=noise_names)["mean_gain_share"]
        below_floor = real_importance[real_importance <= noise_floor].index.tolist()
        noise_summary = summarize_run(noise_run, "with noise features")
        print(
            f"\nNoise-feature control: mean gain share of pure-noise columns {noise_floor:.4f} (1/{len(noise_importance)} = {1 / len(noise_importance):.4f}) | "
            f"RMSE change with noise columns {noise_summary['change_pct']:+.2f}% vs {baseline_summary['change_pct']:+.2f}% without"
        )
        print(f"real features NOT above the noise floor: {below_floor}")
        flag(
            "noise floor of the importances",
            "WARN" if len(below_floor) > 0.5 * len(real_importance) else "PASS",
            f"{len(below_floor)} of {len(real_importance)} real features are not above pure noise in gain share",
        )
        if below_floor:
            FINDINGS.append(f"Features no more important than random noise columns (candidates to remove): {below_floor}.")
        pd.DataFrame({
            "mean_gain_share": noise_importance["mean_gain_share"],
            "is_noise_column": [n in noise_names for n in noise_importance.index],
        }).to_csv(out_dir / "noise_floor_importance.csv")
        pd.DataFrame(leakage_rows).to_csv(out_dir / "leakage_tests.csv", index=False)

    # ---- B3 linear benchmarks -----------------------------------------------------------------------------------------------
    if RUN_LINEAR_BENCHMARKS:
        print("\nB3. Is the tree adding anything beyond simple linear fixes of the ridge?")
        session_dates = table_all["session_date"].to_numpy()
        ridge_forecast = table_all["ridge_prediction"].to_numpy()
        ridge_error_all = table_all["residual_target"].to_numpy()
        recalibrated = rolling_linear_recalibration(session_dates, ridge_forecast, ridge_error_all, base_window, include_weekday=False)
        recalibrated_weekday = rolling_linear_recalibration(session_dates, ridge_forecast, ridge_error_all, base_window, include_weekday=True)
        position_of_date = {date: position for position, date in enumerate(pd.to_datetime(table_all["session_date"]))}
        positions = np.array([position_of_date[date] for date in baseline_table["session_date"]])
        true_target_rows = baseline_table["true_target"].to_numpy()
        candidates = {
            "ridge": ridge_forecast[positions],
            "ridge + linear recalibration": ridge_forecast[positions] + recalibrated[positions],
            "ridge + recalibration + weekday dummies": ridge_forecast[positions] + recalibrated_weekday[positions],
            "HYBRID (ridge + tree)": baseline_table["hybrid_prediction"].to_numpy(),
        }
        benchmark_table = pd.DataFrame({name: error_metrics(true_target_rows - forecast, true_target_rows) for name, forecast in candidates.items()}).T
        benchmark_table["RMSE_change_vs_ridge_%"] = 100 * (benchmark_table["RMSE"] / benchmark_table.loc["ridge", "RMSE"] - 1)
        print(benchmark_table[["n", "RMSE", "QLIKE", "R2", "bias", "RMSE_change_vs_ridge_%"]].round(4).to_string())
        benchmark_table.to_csv(out_dir / "benchmarks_linear_fixes.csv")
        results["linear_benchmarks"] = benchmark_table
        hybrid_error_rows = true_target_rows - candidates["HYBRID (ridge + tree)"]
        for name in ("ridge + linear recalibration", "ridge + recalibration + weekday dummies"):
            test = diebold_mariano(hybrid_error_rows ** 2, (true_target_rows - candidates[name]) ** 2)
            print(f"  hybrid vs '{name}': mean squared-error difference {test['mean_diff']:+.5f}, DM p={test['p']:.4f}")
            if name == "ridge + recalibration + weekday dummies":
                if test["mean_diff"] < 0 and test["p"] < 0.05:
                    flag("tree beats linear recalibration + weekday", "PASS", f"DM p={test['p']:.4f}: the tree finds something beyond calibration and weekday effects")
                else:
                    flag("tree beats linear recalibration + weekday", "WARN", f"DM p={test['p']:.3f}: simple linear fixes explain what the tree adds")
                    FINDINGS.append(
                        "The tree does not beat ridge + linear recalibration + weekday dummies: add calibration and weekday terms to the linear stage first; "
                        "the tree needs genuinely nonlinear structure to earn its place."
                    )

    # ---- B4 window sweep ---------------------------------------------------------------------------------------------------------
    if RUN_WINDOW_SWEEP:
        print("\nB4. Training-window sweep (identical test sessions for every window)")
        fixed_windows = [w for w in WINDOWS_TO_TEST if w is not None and w + 5 < number_of_rows]
        if QUICK:
            fixed_windows = fixed_windows[:3]
        largest = max(fixed_windows)
        common_start = table_all["session_date"].iloc[largest]
        window_runs: Dict[str, pd.DataFrame] = {}
        for window in fixed_windows + ([None] if (None in WINDOWS_TO_TEST and not QUICK) else []):
            window_table, _ = run(dataset, f"window {window}", window=window, min_train=largest)
            window_runs["expanding" if window is None else str(window)] = restrict_to_period(window_table, first_date=common_start)
        window_rows = []
        for name, window_table in window_runs.items():
            window_rows.append(summarize_run(window_table, name))
        window_frame = pd.DataFrame(window_rows).rename(columns={"setting": "window"})
        print(window_frame[["window", "n", "RMSE_ridge", "RMSE_hybrid", "change_pct", "residual_R2", "DM_p_vs_ridge"]].round(4).to_string(index=False))
        window_frame.to_csv(out_dir / "window_sweep.csv", index=False)
        results["window_sweep"] = window_frame
        split_date = pd.Timestamp(EARLY_LATE_SPLIT_DATE)
        early_gain = {
            name: summarize_run(restrict_to_period(t, last_date=split_date), name)["change_pct"]
            for name, t in window_runs.items()
            if (t["session_date"] < split_date).sum() > 50
        }
        late_gain = {
            name: summarize_run(restrict_to_period(t, first_date=split_date), name)["change_pct"]
            for name, t in window_runs.items()
            if (t["session_date"] >= split_date).sum() > 50
        }
        if early_gain and late_gain:
            chosen = min(early_gain, key=early_gain.get)
            oracle = min(late_gain, key=late_gain.get)
            production_key = str(production_window) if production_window is not None and str(production_window) in late_gain else None
            print(
                f"\nHonest selection: window chosen on sessions before {split_date:%Y-%m-%d}: {chosen} | late-period gain vs ridge: chosen {late_gain[chosen]:+.2f}%"
                + (f", production ({production_key}) {late_gain[production_key]:+.2f}%" if production_key else "")
                + f" | late oracle {oracle} {late_gain[oracle]:+.2f}%"
            )
            results["window_selection"] = {"chosen": chosen, "late_gain_chosen": late_gain[chosen], "late_oracle": oracle}
            if production_key and late_gain[production_key] - late_gain[chosen] > 0.5:
                FINDINGS.append(
                    f"Selecting the window on the early period (window {chosen}) gives a late-period gain of {late_gain[chosen]:+.2f}% vs "
                    f"{late_gain[production_key]:+.2f}% for the production window {production_key}: consider changing it."
                )
        best_window = window_frame.loc[window_frame["change_pct"].idxmin(), "window"]
        flag(
            "window sweep",
            "PASS" if str(best_window) == str(production_window) else "WARN",
            f"best whole-period gain at window {best_window} (production {production_window}); see the table before changing anything",
        )

    # ---- B5 feature-group ablation -------------------------------------------------------------------------------------------------
    if RUN_FEATURE_GROUP_ABLATION:
        print("\nB5. Feature-group ablation (each run drops one group; gain measured on identical sessions)")
        groups: Dict[str, List[str]] = {}
        for name in dataset.feature_names:
            groups.setdefault(feature_group(name), []).append(name)
        ablation_rows = []
        for group_name, members in groups.items():
            remaining = [name for name in dataset.feature_names if name not in members]
            if len(remaining) < 1:
                continue
            ablation_table, _ = run(make_dataset_variant(prep_module, dataset, feature_names=remaining), f"- {group_name}")
            summary = summarize_run(ablation_table, f"- {group_name} ({len(members)} features)")
            test = diebold_mariano(
                (ablation_table["true_target"] - ablation_table["hybrid_prediction"]).to_numpy() ** 2,
                (baseline_table.set_index("session_date").loc[ablation_table["session_date"], "true_target"].to_numpy()
                 - baseline_table.set_index("session_date").loc[ablation_table["session_date"], "hybrid_prediction"].to_numpy()) ** 2,
            )
            ablation_rows.append({**summary, "gain_lost_pp": summary["change_pct"] - baseline_summary["change_pct"], "DM_p_vs_full_hybrid": test["p"]})
        ablation_frame = pd.DataFrame(ablation_rows)
        print(ablation_frame[["setting", "RMSE_hybrid", "change_pct", "gain_lost_pp", "DM_p_vs_full_hybrid"]].round(4).to_string(index=False))
        ablation_frame.to_csv(out_dir / "feature_group_ablation.csv", index=False)
        results["group_ablation"] = ablation_frame
        harmful = ablation_frame[ablation_frame["gain_lost_pp"] < -0.1]["setting"].tolist()
        if harmful:
            FINDINGS.append(f"Removing these groups IMPROVES the hybrid (they add noise): {harmful}.")

    # ---- B6 hyper-parameter sensitivity -------------------------------------------------------------------------------------------------
    if run_hyperparameters and RUN_HYPERPARAMETER_SENSITIVITY:
        print("\nB6. Hyper-parameter sensitivity (one parameter at a time around the production setting)")
        grid = {name: (values if not QUICK else values[:: max(1, len(values) // 3)]) for name, values in HYPERPARAMETER_GRID.items()}
        sensitivity_rows = []
        baseline_by_date = baseline_table.set_index("session_date")
        for setting_name, values in grid.items():
            default_value = current_setting_value(hyperparameters, backend, setting_name)
            for value in values:
                is_default = default_value is not None and abs(float(value) - float(default_value)) < 1e-12
                if is_default:
                    sensitivity_table = baseline_table
                else:
                    sensitivity_table, _ = run(
                        dataset,
                        f"{setting_name}={value}",
                        parameters=apply_setting(hyperparameters, backend, setting_name, value),
                    )
                summary = summarize_run(sensitivity_table, f"{setting_name}={value}")
                this_by_date = sensitivity_table.set_index("session_date")
                comparison = diebold_mariano(
                    (this_by_date["true_target"] - this_by_date["hybrid_prediction"]).to_numpy() ** 2,
                    (baseline_by_date.loc[this_by_date.index, "true_target"] - baseline_by_date.loc[this_by_date.index, "hybrid_prediction"]).to_numpy() ** 2,
                )
                early_part = restrict_to_period(sensitivity_table, last_date=pd.Timestamp(EARLY_LATE_SPLIT_DATE))
                late_part = restrict_to_period(sensitivity_table, first_date=pd.Timestamp(EARLY_LATE_SPLIT_DATE))
                sensitivity_rows.append({
                    "parameter": setting_name,
                    "value": value,
                    "is_production": is_default,
                    "change_pct_vs_ridge": summary["change_pct"],
                    "residual_R2": summary["residual_R2"],
                    "DM_p_vs_production": comparison["p"],
                    "early_change_pct": summarize_run(early_part, "e")["change_pct"] if len(early_part) > 50 else np.nan,
                    "late_change_pct": summarize_run(late_part, "l")["change_pct"] if len(late_part) > 50 else np.nan,
                })
        sensitivity_frame = pd.DataFrame(sensitivity_rows)
        print(sensitivity_frame.round(4).to_string(index=False))
        sensitivity_frame.to_csv(out_dir / "hyperparameter_sensitivity.csv", index=False)
        results["sensitivity"] = sensitivity_frame
        candidates_early = sensitivity_frame.dropna(subset=["early_change_pct", "late_change_pct"])
        if len(candidates_early):
            best_by_early = candidates_early.loc[candidates_early["early_change_pct"].idxmin()]
            production_late = float(candidates_early[candidates_early["is_production"]]["late_change_pct"].iloc[0]) if candidates_early["is_production"].any() else np.nan
            print(
                f"\nHonest pick: best setting on the early period is {best_by_early['parameter']}={best_by_early['value']} "
                f"(late-period gain {best_by_early['late_change_pct']:+.2f}% vs production {production_late:+.2f}%)"
            )
            if not best_by_early["is_production"] and best_by_early["late_change_pct"] < production_late - 0.3:
                FINDINGS.append(
                    f"One-at-a-time search: {best_by_early['parameter']}={best_by_early['value']} chosen on the early period improves the late period by "
                    f"{production_late - best_by_early['late_change_pct']:.2f} points. One-at-a-time ignores interactions: verify the combination."
                )
        spread = sensitivity_frame.groupby("parameter")["change_pct_vs_ridge"].agg(lambda s: s.max() - s.min())
        print("\nSpread of the gain over the ridge across each parameter's values (percentage points):")
        print(spread.round(3).to_string())
        results["parameter_spread"] = spread

    # ---- B7 residual screen -------------------------------------------------------------------------------------------------------------
    if RUN_RESIDUAL_SCREEN:
        print("\nB7. Residual screen: which columns of the feature table still relate to the HYBRID error (rank-based)?")
        feature_frame = prep_module.load_feature_table(features_directory).to_pandas()
        feature_frame["session_date"] = pd.to_datetime(feature_frame["session_date"])
        merged = predictions[["session_date", "hybrid_error"]].merge(feature_frame, on="session_date", how="left")
        skip_columns = {"session_date", "hybrid_error", "target_log_vol_next", "valid_row", "start_time", "end_time"}
        screen_rows = []
        for column in merged.columns:
            if column in skip_columns or not pd.api.types.is_numeric_dtype(merged[column]):
                continue
            pair = merged[[column, "hybrid_error"]].dropna()
            if len(pair) < 500 or pair[column].nunique() < 2 or pair[column].value_counts(normalize=True).iloc[0] > 0.98:
                continue
            ranks = pair[column].rank().to_numpy()
            standardized = (ranks - ranks.mean()) / ranks.std()
            coefficients, standard_errors, _ = ols_with_hac(np.column_stack([np.ones(len(pair)), standardized]), pair["hybrid_error"].to_numpy(), 5)
            screen_rows.append({
                "column": column,
                "rank_corr": float(stats.spearmanr(pair[column], pair["hybrid_error"])[0]),
                "t_HAC": float(coefficients[1] / standard_errors[1]),
                "n": len(pair),
                "in_model": column in dataset.feature_names,
            })
        screen = pd.DataFrame(screen_rows).assign(abs_t=lambda frame: frame["t_HAC"].abs()).sort_values("abs_t", ascending=False)
        print(f"{len(screen)} columns tested; threshold |t| > {RESIDUAL_SCREEN_T_THRESHOLD}. Top 12:")
        print(screen.head(12).drop(columns="abs_t").round(4).to_string(index=False))
        screen.to_csv(out_dir / "residual_screen_hybrid.csv", index=False)
        hits = screen[(screen["abs_t"] > RESIDUAL_SCREEN_T_THRESHOLD) & (~screen["in_model"])]
        flag(
            "residual screen (hybrid error)",
            "WARN" if len(hits) else "PASS",
            f"{len(hits)} out-of-model columns with |t| > {RESIDUAL_SCREEN_T_THRESHOLD}: {hits['column'].head(8).tolist()}"
            if len(hits)
            else "nothing left that the feature table explains",
        )
        if len(hits):
            FINDINGS.append(
                f"The hybrid error still relates to out-of-model columns: {hits['column'].head(8).tolist()} "
                f"(calendar columns here mean weekday / event structure the models still miss)."
            )
        results["screen"] = screen
    print(f"\n[Part B finished in {time.time() - started_at:.0f}s]")
    return results


# =============================================================================
# PLOTS
# =============================================================================
def make_plots(results_a: dict, results_b: Optional[dict], predictions: pd.DataFrame, out_dir: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plot_dir = out_dir / "plots"
    plot_dir.mkdir(exist_ok=True)
    ridge_error = (predictions["true_target"] - predictions["ridge_prediction"]).to_numpy()
    hybrid_error = (predictions["true_target"] - predictions["hybrid_prediction"]).to_numpy()
    rolling = results_a["rolling"]

    figure, axes = plt.subplots(2, 2, figsize=(15, 9))
    axes[0, 0].plot(rolling["date"], rolling["cumulative_se_advantage"])
    axes[0, 0].axhline(0, c="k", lw=.7)
    axes[0, 0].set_title("Cumulative squared-error advantage of the hybrid over the ridge (rising = hybrid better)")
    axes[0, 1].plot(rolling["date"], rolling["gain_pct"])
    axes[0, 1].axhline(0, c="k", lw=.7)
    axes[0, 1].set_title(f"Rolling {ROLLING_WINDOW_SESSIONS}-session RMSE change vs ridge (%, negative = better)")
    deciles = results_a["deciles"]
    axes[1, 0].plot(deciles["mean_predicted_correction"], deciles["mean_actual_ridge_error"], "o-")
    low, high = deciles["mean_predicted_correction"].min(), deciles["mean_predicted_correction"].max()
    axes[1, 0].plot([low, high], [low, high], "k--", lw=.8)
    axes[1, 0].set_title("Tree correction: predicted vs actual ridge error (deciles)")
    axes[1, 1].hist(ridge_error, bins=60, alpha=.5, label="ridge", density=True)
    axes[1, 1].hist(hybrid_error, bins=60, alpha=.5, label="hybrid", density=True)
    axes[1, 1].legend()
    axes[1, 1].set_title("Error distributions")
    figure.tight_layout()
    figure.savefig(plot_dir / "01_overview.png", dpi=130)
    plt.close(figure)

    summary = results_a["importance_summary"].head(20)[::-1]
    figure, axes = plt.subplots(1, 2, figsize=(15, 6))
    axes[0].barh(summary.index, summary["mean_gain_share"], xerr=summary["std_gain_share"])
    axes[0].set_title("Mean gain share (top 20)")
    yearly = results_a["yearly"]
    axes[1].bar(yearly["year"].astype(str), yearly["change_pct"])
    axes[1].axhline(0, c="k", lw=.7)
    axes[1].set_title("RMSE change vs ridge by year (%, negative = better)")
    figure.tight_layout()
    figure.savefig(plot_dir / "02_importance_and_years.png", dpi=130)
    plt.close(figure)

    if results_b:
        figure, axes = plt.subplots(1, 3, figsize=(17, 5))
        if "window_sweep" in results_b:
            sweep = results_b["window_sweep"]
            axes[0].bar(sweep["window"].astype(str), sweep["change_pct"])
            axes[0].axhline(0, c="k", lw=.7)
            axes[0].set_title("Training window: RMSE change vs ridge (%)")
        if "purge" in results_b:
            purge = results_b["purge"]
            axes[1].plot(purge["purge"], purge["change_pct"], "o-")
            axes[1].set_title("Purge: RMSE change vs ridge (%)")
        if "parameter_spread" in results_b:
            spread = results_b["parameter_spread"].sort_values()
            axes[2].barh(spread.index, spread.values)
            axes[2].set_title("Hyper-parameter sensitivity (spread in pp)")
        figure.tight_layout()
        figure.savefig(plot_dir / "03_window_purge_hyperparameters.png", dpi=130)
        plt.close(figure)
    print(f"Plots saved in {plot_dir}")


# =============================================================================
# SCORECARD AND ENTRY POINTS
# =============================================================================
def print_scorecard(out_dir: Path) -> None:
    banner("SCORECARD (tree stage)")
    scorecard = pd.DataFrame(SCORE)
    print(scorecard.to_string(index=False))
    scorecard.to_csv(out_dir / "scorecard.csv", index=False)
    counts = scorecard["status"].value_counts()
    print(f"\n{counts.get('PASS', 0)} PASS | {counts.get('WARN', 0)} WARN | {counts.get('FAIL', 0)} FAIL | {counts.get('SKIP', 0)} SKIP")
    if counts.get("FAIL", 0):
        print("FAIL on an integrity / leakage / plausibility check: do not trust the performance numbers until it is explained.")
    banner("FINDINGS (rule-based, to guide the next experiments)")
    for number, finding in enumerate(FINDINGS, 1):
        print(f"{number}. {finding}")
    (out_dir / "findings.txt").write_text("\n".join(FINDINGS))


def run_evaluation(run_dir: Optional[str] = None, quick: bool = False, make_plots_flag: bool = True, run_part_b: bool = True, run_hyperparameters: bool = True) -> None:
    """Programmatic entry point (used by the orchestrator)."""
    global QUICK
    QUICK = quick or QUICK
    SCORE.clear()
    FINDINGS.clear()
    run_directory = Path(run_dir) if run_dir else RUN_DIRECTORY
    out_dir = run_directory / "eval_deep"
    out_dir.mkdir(parents=True, exist_ok=True)
    predictions, importance_table, diagnostics, config = load_run_outputs(run_directory)
    results_a = part_a(predictions, importance_table, diagnostics, config, out_dir)
    results_b = part_b(predictions, config, results_a, out_dir, run_hyperparameters) if (run_part_b and RUN_PART_B) else None
    if make_plots_flag and MAKE_PLOTS:
        make_plots(results_a, results_b, predictions, out_dir)
    print_scorecard(out_dir)
    print(f"\nAll tables, plots and the scorecard are in {out_dir.resolve()}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", default=str(RUN_DIRECTORY))
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--no-plots", action="store_true")
    parser.add_argument("--skip-part-b", action="store_true")
    parser.add_argument("--skip-hyperparameters", action="store_true")
    arguments = parser.parse_args()
    run_evaluation(
        run_dir=arguments.run_dir,
        quick=arguments.quick,
        make_plots_flag=not arguments.no_plots,
        run_part_b=not arguments.skip_part_b,
        run_hyperparameters=not arguments.skip_hyperparameters,
    )


if __name__ == "__main__":
    main()