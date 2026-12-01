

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


from __future__ import annotations

import json
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import pandas as pd

from . import model_ridge as mr
from . import prep_linear as rp
from config import MODEL_DATA_DIR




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

