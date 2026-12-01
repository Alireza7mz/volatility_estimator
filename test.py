

import lightgbm as lgb
import numpy as np
import pandas as pd
import json



X = ""
y = ""




# ======================================================================================== 1. CONFIGURATION ====




OUTPUT_PATH       = "oos_predictions.csv"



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



# ======================================================================================== 2. PARAMETER BLOCK ====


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




# ======================================================================================== 3. PRE-FLIGHT CHECKS ====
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




# ======================================================================================== 4. WALK-FORWARD ROLLING LOOP ====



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






# ======================================================================================== 5. EXPORT ====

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









from __future__ import annotations

import json
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import pandas as pd

from config import model_ridge as mr
from config import prep_linear as rp
from config import MODEL_DATA_DIR





"""
Temporary end-to-end runner for the volatility pipeline, with a switch per stage.

    [1] ridge preprocessing + ridge model   (REAL, runs and saves)
    [2] tree preprocessing                  (placeholder hook: runs tree_preprocessing.py if it exists)
    [3] tree model                          (placeholder hook: runs model_lgbm.py if it exists)
    [4] evaluation                          (short built-in ridge evaluation + hooks for the specialized files)

Stages that depend on earlier ones read what they need from the output folder, so you can switch the early
stages off and re-run only the later ones.

Run:  python main_pipeline.py
"""




# ============================================================================= SWITCHES


RUN_RIDGE = True            # ridge preprocessing + ridge model (in RAM, then saved)
SAVE_RIDGE_OUTPUTS = True   # write ridge_predictions.csv / ridge_coefficients.csv
RUN_TREE_PREPROCESSING = False
RUN_TREE_MODEL = False
RUN_EVALUATION = True


# ============================================================================= SETTINGS


OUTPUT_ROOT = Path(MODEL_DATA_DIR)
RUN_TAG = "ridge"                   # outputs go to OUTPUT_ROOT / RUN_TAG
TIMESTAMP_RUN_DIR = False           # True: OUTPUT_ROOT / f"{RUN_TAG}_YYYYmmdd_HHMMSS" (never overwrites)

FEATURES_DIR: Optional[Path] = None # None -> ridge_preprocessing.FEATURES_DIR
EXTRA_FEATURES: list[str] = []      # added to the ridge whitelist for this run
DROP_FEATURES: list[str] = []       # removed from the ridge whitelist for this run

# Optional per-run overrides. Empty = use the defaults defined in ridge_preprocessing / model_ridge.
GEOMETRY_OVERRIDES: Dict[str, Any] = {}   # e.g. {"train_window": 500, "test_window": 1, "step": 1, "purge": 0}
RIDGE_OVERRIDES: Dict[str, Any] = {}      # e.g. {"alpha": 10.0}



# ============================================================================= Helpers


def _banner(title: str) -> None:
    print(f"\n{'=' * 78}\n{title}\n{'=' * 78}")


def _make_output_dir() -> Path:
    tag = f"{RUN_TAG}_{datetime.now():%Y%m%d_%H%M%S}" if TIMESTAMP_RUN_DIR else RUN_TAG
    out = OUTPUT_ROOT / tag
    out.mkdir(parents=True, exist_ok=True)
    return out


def _load_ridge_predictions(out_dir: Path) -> pd.DataFrame:
    path = out_dir / "ridge_predictions.csv"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found: run the ridge stage first (RUN_RIDGE = True)")
    return pd.read_csv(path, parse_dates=[mr.DATE_COLUMN, "train_start", "train_end"])


def _write_run_config(out_dir: Path, features: list[str] | None) -> None:
    geometry = {
        "train_window": rp.TRAIN_WINDOW, "min_train": rp.MIN_TRAIN, "test_window": rp.TEST_WINDOW,
        "step": rp.STEP, "purge": rp.PURGE, "z_clip": rp.Z_CLIP, "no_scale_cols": rp.NO_SCALE_COLS,
        **GEOMETRY_OVERRIDES,
    }
    cfg = {
        "created": datetime.now().isoformat(timespec="seconds"),
        "switches": {"RUN_RIDGE": RUN_RIDGE, "SAVE_RIDGE_OUTPUTS": SAVE_RIDGE_OUTPUTS,
                     "RUN_TREE_PREPROCESSING": RUN_TREE_PREPROCESSING, "RUN_TREE_MODEL": RUN_TREE_MODEL,
                     "RUN_EVALUATION": RUN_EVALUATION},
        "features_dir": str(FEATURES_DIR or rp.FEATURES_DIR),
        "ridge_features": features,
        "window_geometry": geometry,
        "ridge": {"alpha": mr.RIDGE_ALPHA, "fit_intercept": mr.FIT_INTERCEPT, "target_horizon": mr.TARGET_HORIZON,
                  **RIDGE_OVERRIDES},
    }
    (out_dir / "run_config.json").write_text(json.dumps(cfg, indent=2, default=str))




# ============================================================================= Stage 1: ridge preprocessing + ridge model



def stage_ridge(out_dir: Path, ctx: Dict[str, Any]) -> None:
    _banner("[1] RIDGE: preprocessing + walk-forward model")
    t0 = time.time()

    data, features = rp.load_ridge_dataset(
        features_dir=FEATURES_DIR or rp.FEATURES_DIR, extra=EXTRA_FEATURES, drop=DROP_FEATURES,
    )
    _write_run_config(out_dir, features)

    folds = rp.iter_ridge_folds(data, features, **GEOMETRY_OVERRIDES)         # standardized folds, stay in RAM
    predictions_df, coefficients_df = mr.run_ridge_walk_forward(folds, **RIDGE_OVERRIDES)
    mr.quick_summary(predictions_df)

    if SAVE_RIDGE_OUTPUTS:
        mr.save_results(predictions_df, coefficients_df,
                        (out_dir / "ridge_predictions.csv").as_posix(),
                        (out_dir / "ridge_coefficients.csv").as_posix())

    ctx["ridge_predictions"] = predictions_df
    ctx["ridge_coefficients"] = coefficients_df
    ctx["features"] = features
    print(f"[1] done in {time.time() - t0:.1f}s")




# ============================================================================= Stage 2: tree preprocessing (placeholder hook)


def stage_tree_preprocessing(out_dir: Path, ctx: Dict[str, Any]) -> bool:
    """
    Expected contract for the future file tree_preprocessing.py:
        build_tree_input(ridge_predictions_path: str, out_dir: str) -> Any
    Reads the saved ridge predictions (base margin / residual target) and the tree feature whitelist, and returns
    whatever model_lgbm.py needs (folds, a DataFrame, ...).
    """
    _banner("[2] TREE PREPROCESSING (placeholder)")
    try:
        import prep_tree as tp
    except ImportError:
        print("prep_tree.py not found -> skipped. Write it, then re-run with RUN_TREE_PREPROCESSING = True.")
        return False
    ctx["tree_input"] = tp.build_tree_input(
        ridge_predictions_path=(out_dir / "ridge_predictions.csv").as_posix(), out_dir=out_dir.as_posix(),
    )
    print("[2] done")
    return True



# ============================================================================= Stage 3: tree model (placeholder hook)


def stage_tree_model(out_dir: Path, ctx: Dict[str, Any]) -> bool:
    """
    Expected contract for the future file model_lgbm.py:
        run_tree_walk_forward(tree_input: Any, out_dir: str) -> pd.DataFrame   # also saves tree_predictions.csv
    """
    _banner("[3] TREE MODEL (placeholder)")
    if "tree_input" not in ctx:
        print("No tree input in this run (stage [2] did not run or was skipped) -> skipped.")
        return False
    try:
        import model_lgbm as mt
    except ImportError:
        print("model_lgbm.py not found -> skipped. Write it, then re-run with RUN_TREE_MODEL = True.")
        return False
    ctx["tree_predictions"] = mt.run_tree_walk_forward(ctx["tree_input"], out_dir=out_dir.as_posix())
    print("[3] done")
    return True




# ============================================================================= Stage 4: evaluation (short built-in ridge evaluation + hooks)


def _error_metrics(err: pd.Series) -> Dict[str, float]:
    d = err.to_numpy(dtype="float64")
    # QLIKE on variance with target and forecast in log-vol: ratio = exp(2 * err)  ->  r - log(r) - 1
    qlike = np.mean(np.exp(2 * d) - 2 * d - 1)
    return {"RMSE": float(np.sqrt(np.mean(d ** 2))), "MAE": float(np.mean(np.abs(d))),
            "bias": float(np.mean(d)), "QLIKE": float(qlike)}




def quick_ridge_evaluation(pred: pd.DataFrame) -> pd.DataFrame:
    d = pred.dropna(subset=["y_last_known"])
    table = pd.DataFrame({
        "ridge": _error_metrics(d["y_true"] - d["y_pred_ridge"]),
        "persistence": _error_metrics(d["y_true"] - d["y_last_known"]),
    }).T
    mse_ridge, mse_persist = table.loc["ridge", "RMSE"] ** 2, table.loc["persistence", "RMSE"] ** 2
    print(f"\nOut-of-sample sessions: {len(d):,} ({d[mr.DATE_COLUMN].min():%Y-%m-%d} -> {d[mr.DATE_COLUMN].max():%Y-%m-%d})")
    print(table.round(4).to_string())
    print(f"MSE skill vs persistence: {1 - mse_ridge / mse_persist:+.1%}")

    by_year = d.assign(year=d[mr.DATE_COLUMN].dt.year).groupby("year").apply(
        lambda g: pd.Series({
            "n": len(g),
            "RMSE_ridge": np.sqrt(np.mean((g["y_true"] - g["y_pred_ridge"]) ** 2)),
            "RMSE_persist": np.sqrt(np.mean((g["y_true"] - g["y_last_known"]) ** 2)),
        }), include_groups=False,
    )
    print("\nBy year:")
    print(by_year.round(4).to_string())
    return table



def stage_evaluation(out_dir: Path, ctx: Dict[str, Any]) -> None:
    _banner("[4] EVALUATION")
    pred = ctx.get("ridge_predictions")
    if pred is None:
        pred = _load_ridge_predictions(out_dir)
    table = quick_ridge_evaluation(pred)
    table.to_csv(out_dir / "eval_ridge_quick.csv")

    # Hooks for the specialized files (to be written): evaluation_ridge.py and evaluation_hybrid.py
    for module_name, label in (("evaluation_ridge", "ridge"), ("evaluation_hybrid", "ridge + tree")):
        try:
            module = __import__(module_name)
        except ImportError:
            print(f"\n{module_name}.py not found -> {label} specialized evaluation skipped (placeholder).")
            continue
        module.run_evaluation(out_dir=out_dir.as_posix())




# ============================================================================= Main


def main() -> None:
    t_start = time.time()
    out_dir = _make_output_dir()
    print(f"Output folder: {out_dir.resolve()}")
    ctx: Dict[str, Any] = {}
    ran: list[str] = []

    if RUN_RIDGE:
        stage_ridge(out_dir, ctx); ran.append("ridge")
    if RUN_TREE_PREPROCESSING:
        ran.append("tree_preprocessing" if stage_tree_preprocessing(out_dir, ctx) else "tree_preprocessing (skipped)")
    if RUN_TREE_MODEL:
        ran.append("tree_model" if stage_tree_model(out_dir, ctx) else "tree_model (skipped)")
    if RUN_EVALUATION:
        stage_evaluation(out_dir, ctx); ran.append("evaluation")

    _banner("SUMMARY")
    print(f"Stages run: {', '.join(ran) if ran else 'none (all switches off)'} | total {time.time() - t_start:.1f}s")
    print(f"Files in {out_dir}: {sorted(p.name for p in out_dir.iterdir())}")


if __name__ == "__main__":
    main()

