

from __future__ import annotations

import importlib
import json
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

from config import MODEL_DATA_DIR






"""
End-to-end runner for the hybrid volatility pipeline, with a switch per stage.

    [1] ridge preprocessing + ridge model       prep_linear + model_ridge       -> <root>/<RUN_TAG>/ridge_*.csv
    [2] tree preprocessing                      prep_tree                        (in RAM: aligns the ridge residual label)
    [3] tree model                              model_lgbm                       -> <root>/<TREE_RUN_TAG>/tree_*.csv
    [4] evaluation, ALWAYS LAST                 evaluate_linear, evaluate_tree   (one switch each)

Stages that depend on earlier ones read what they need from the output folders, so you can switch the early stages off
and re-run only the later ones (use EXISTING_RIDGE_DIR / EXISTING_TREE_DIR when the folders are timestamped).

The tree stage reads the SAVED ridge predictions (a CSV), so SAVE_RIDGE_OUTPUTS must stay True (or the file must already
exist). The preprocessing result is passed to the tree model in RAM, so switching only the tree model on also runs the
tree preprocessing automatically.

Run:  PYTHONPATH=model python3 -m model.main      (or:  python main_pipeline.py  from the folder that holds the files)
"""




def _import_sibling(module_name: str):
    """Import a sibling file whether this one runs inside a package (python -m model.main) or as a flat script."""
    if __package__:
        return importlib.import_module(f".{module_name}", package=__package__)
    return importlib.import_module(module_name)


def _import_optional_stage_module(module_name: str):
    """
    Return the module, or None when the FILE does not exist. An ImportError raised from INSIDE the module
    (for example a missing lightgbm package) is re-raised, so it is never mistaken for a missing file.
    """
    try:
        return _import_sibling(module_name)
    except ModuleNotFoundError as error:
        if error.name is not None and error.name.split(".")[-1] == module_name:
            return None
        raise


model_ridge = _import_sibling("model_ridge")
prep_linear = _import_sibling("prep_linear")


# ============================================================================= SWITCHES

RUN_RIDGE = True                    # ridge preprocessing + ridge model (in RAM, then saved)
SAVE_RIDGE_OUTPUTS = True           # write ridge_predictions.csv / ridge_coefficients.csv (the tree stage needs them)
RUN_TREE_PREPROCESSING = True       # align the ridge residual label with the tree features (in RAM)
RUN_TREE_MODEL = False               # rolling walk-forward of the tree on the ridge residual
SAVE_TREE_OUTPUTS = False            # write tree_*.csv / tree_run_config.json (the tree evaluation needs them)
RUN_LINEAR_EVALUATION = False        # evaluate_linear: runs at the very end
RUN_TREE_EVALUATION = False          # evaluate_tree: runs at the very end


# ============================================================================= SETTINGS

OUTPUT_ROOT = Path(MODEL_DATA_DIR)
RUN_TAG = "ridge"                   # ridge outputs go to OUTPUT_ROOT / RUN_TAG
TREE_RUN_TAG = "tree"               # tree outputs go to OUTPUT_ROOT / TREE_RUN_TAG
TIMESTAMP_RUN_DIR = False           # True: folders get _YYYYmmdd_HHMMSS (never overwrites; same stamp for ridge and tree)

EXISTING_RIDGE_DIR: Optional[Path] = None   # reuse a previous ridge run folder (when RUN_RIDGE is False)
EXISTING_TREE_DIR: Optional[Path] = None    # reuse a previous tree run folder (for evaluation-only runs)

FEATURES_DIR: Optional[Path] = None         # None -> prep_linear.FEATURES_DIR (and the same folder for the tree)
EXTRA_FEATURES: List[str] = []              # added to the ridge whitelist for this run
DROP_FEATURES: List[str] = []               # removed from the ridge whitelist for this run

# Optional per-run overrides. Empty = use the defaults defined inside each file.
GEOMETRY_OVERRIDES: Dict[str, Any] = {}     # ridge window, e.g. {"train_window": 500, "test_window": 1, "step": 1, "purge": 0}
RIDGE_OVERRIDES: Dict[str, Any] = {}        # e.g. {"alpha": 100.0}
RIDGE_PREDICTIONS_PATH_OVERRIDE: Optional[Path] = None   # tree stage: use this ridge CSV instead of <ridge folder>/ridge_predictions.csv
TREE_FEATURE_NAMES_OVERRIDE: Optional[List[str]] = None  # tree whitelist for this run (None = prep_tree default)
TREE_OVERRIDES: Dict[str, Any] = {}         # e.g. {"backend": "xgboost", "train_window_rows": 750, "step_rows": 5}

# Evaluation options. Extra command-line style arguments for evaluate_linear (for example ["--quick", "--no-plots"]).
LINEAR_EVALUATION_ARGUMENTS: List[str] = []
TREE_EVALUATION_OPTIONS: Dict[str, Any] = {      # arguments of evaluate_tree.run_evaluation
    "quick": False,
    "make_plots_flag": True,
    "run_part_b": True,                          # re-runs the tree many times: a few minutes to ~15 minutes
    "run_hyperparameters": True,                 # the slowest block of part B
}


# ============================================================================= Helpers

def _banner(title: str) -> None:
    print(f"\n{'=' * 78}\n{title}\n{'=' * 78}")


def _make_output_dirs() -> tuple[Path, Path]:
    stamp = f"_{datetime.now():%Y%m%d_%H%M%S}" if TIMESTAMP_RUN_DIR else ""
    ridge_dir = Path(EXISTING_RIDGE_DIR) if EXISTING_RIDGE_DIR else OUTPUT_ROOT / f"{RUN_TAG}{stamp}"
    tree_dir = Path(EXISTING_TREE_DIR) if EXISTING_TREE_DIR else OUTPUT_ROOT / f"{TREE_RUN_TAG}{stamp}"
    ridge_dir.mkdir(parents=True, exist_ok=True)
    if RUN_TREE_PREPROCESSING or RUN_TREE_MODEL or RUN_TREE_EVALUATION:
        tree_dir.mkdir(parents=True, exist_ok=True)
    return ridge_dir, tree_dir


def _ridge_predictions_path(ridge_dir: Path) -> Path:
    path = Path(RIDGE_PREDICTIONS_PATH_OVERRIDE) if RIDGE_PREDICTIONS_PATH_OVERRIDE else ridge_dir / "ridge_predictions.csv"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found: run the ridge stage first (RUN_RIDGE = True, SAVE_RIDGE_OUTPUTS = True) "
                                f"or point EXISTING_RIDGE_DIR / RIDGE_PREDICTIONS_PATH_OVERRIDE at a saved run")
    return path


def _write_run_config(ridge_dir: Path, features: list[str] | None) -> None:
    geometry = {
        "train_window": prep_linear.TRAIN_WINDOW, "min_train": prep_linear.MIN_TRAIN, "test_window": prep_linear.TEST_WINDOW,
        "step": prep_linear.STEP, "purge": prep_linear.PURGE, "z_clip": prep_linear.Z_CLIP, "no_scale_cols": prep_linear.NO_SCALE_COLS,
        **GEOMETRY_OVERRIDES,
    }
    config = {
        "created": datetime.now().isoformat(timespec="seconds"),
        "switches": {"RUN_RIDGE": RUN_RIDGE, "SAVE_RIDGE_OUTPUTS": SAVE_RIDGE_OUTPUTS,
                     "RUN_TREE_PREPROCESSING": RUN_TREE_PREPROCESSING, "RUN_TREE_MODEL": RUN_TREE_MODEL, "SAVE_TREE_OUTPUTS": SAVE_TREE_OUTPUTS,
                     "RUN_LINEAR_EVALUATION": RUN_LINEAR_EVALUATION, "RUN_TREE_EVALUATION": RUN_TREE_EVALUATION},
        "features_dir": str(FEATURES_DIR or prep_linear.FEATURES_DIR),
        "ridge_features": features,
        "window_geometry": geometry,
        "ridge": {"alpha": model_ridge.RIDGE_ALPHA, "fit_intercept": model_ridge.FIT_INTERCEPT, "target_horizon": model_ridge.TARGET_HORIZON, **RIDGE_OVERRIDES},
    }
    (ridge_dir / "run_config.json").write_text(json.dumps(config, indent=2, default=str))


# ============================================================================= Stage 1: ridge preprocessing + ridge model

def stage_ridge(ridge_dir: Path, ctx: Dict[str, Any]) -> bool:
    _banner("[1] RIDGE: preprocessing + walk-forward model")
    started_at = time.time()

    data, features = prep_linear.load_ridge_dataset(
        features_dir=FEATURES_DIR or prep_linear.FEATURES_DIR, extra=EXTRA_FEATURES, drop=DROP_FEATURES,
    )
    _write_run_config(ridge_dir, features)

    folds = prep_linear.iter_ridge_folds(data, features, **GEOMETRY_OVERRIDES)          # standardized folds, stay in RAM
    predictions_df, coefficients_df = model_ridge.run_ridge_walk_forward(folds, **RIDGE_OVERRIDES)
    model_ridge.quick_summary(predictions_df)

    if SAVE_RIDGE_OUTPUTS:
        model_ridge.save_results(predictions_df, coefficients_df,
                                 (ridge_dir / "ridge_predictions.csv").as_posix(),
                                 (ridge_dir / "ridge_coefficients.csv").as_posix())
    elif RUN_TREE_PREPROCESSING or RUN_TREE_MODEL:
        print("WARNING: SAVE_RIDGE_OUTPUTS is False; the tree stage reads ridge_predictions.csv from disk, so it must already exist.")

    ctx["ridge_predictions"] = predictions_df
    ctx["ridge_coefficients"] = coefficients_df
    ctx["features"] = features
    print(f"[1] done in {time.time() - started_at:.1f}s")
    return True


# ============================================================================= Stage 2: tree preprocessing

def stage_tree_preprocessing(ridge_dir: Path, tree_dir: Path, ctx: Dict[str, Any]) -> bool:
    """prep_tree.build_tree_input(ridge_predictions_path, out_dir, feature_names, features_directory) -> TreeDataset (in RAM)."""
    _banner("[2] TREE PREPROCESSING: align the ridge residual label with the tree features")
    prep_tree = _import_optional_stage_module("prep_tree")
    if prep_tree is None:
        print("prep_tree.py not found -> skipped.")
        return False
    started_at = time.time()
    keyword_arguments: Dict[str, Any] = {}
    if TREE_FEATURE_NAMES_OVERRIDE is not None:
        keyword_arguments["feature_names"] = TREE_FEATURE_NAMES_OVERRIDE
    if FEATURES_DIR is not None:
        keyword_arguments["features_directory"] = Path(FEATURES_DIR)
    ctx["tree_input"] = prep_tree.build_tree_input(
        ridge_predictions_path=_ridge_predictions_path(ridge_dir).as_posix(), out_dir=tree_dir.as_posix(), **keyword_arguments,
    )
    print(f"[2] done in {time.time() - started_at:.1f}s")
    return True


# ============================================================================= Stage 3: tree model

def stage_tree_model(ridge_dir: Path, tree_dir: Path, ctx: Dict[str, Any]) -> bool:
    """model_lgbm.run_tree_walk_forward(tree_input, out_dir, ...) -> predictions table (and saves the tree_*.csv files)."""
    _banner("[3] TREE MODEL: rolling walk-forward on the ridge residual")
    model_lgbm = _import_optional_stage_module("model_lgbm")
    if model_lgbm is None:
        print("model_lgbm.py not found -> skipped.")
        return False
    if "tree_input" not in ctx:
        print("Tree preprocessing did not run in this session: running it now (its result lives in RAM).")
        if not stage_tree_preprocessing(ridge_dir, tree_dir, ctx):
            return False
    started_at = time.time()
    ctx["tree_predictions"] = model_lgbm.run_tree_walk_forward(
        ctx["tree_input"], out_dir=tree_dir.as_posix(), save_outputs=SAVE_TREE_OUTPUTS, **TREE_OVERRIDES,
    )
    if not SAVE_TREE_OUTPUTS and RUN_TREE_EVALUATION:
        print("WARNING: SAVE_TREE_OUTPUTS is False; the tree evaluation reads the saved tree_*.csv files.")
    print(f"[3] done in {time.time() - started_at:.1f}s")
    return True


# ============================================================================= Stage 4: evaluation (always last)

def _call_with_command_line_arguments(module, arguments: List[str]) -> None:
    """Run a script-style main() that parses sys.argv, without touching the file."""
    previous_arguments = sys.argv
    try:
        sys.argv = [module.__name__, *arguments]
        module.main()
    finally:
        sys.argv = previous_arguments


def stage_linear_evaluation(ridge_dir: Path) -> bool:
    _banner("[4a] EVALUATION: linear model (evaluate_linear)")
    evaluate_linear = _import_optional_stage_module("evaluate_linear")
    if evaluate_linear is None:
        print("evaluate_linear.py not found -> skipped.")
        return False
    _ridge_predictions_path(ridge_dir)                               # clear error if the ridge files are missing
    arguments = ["--run-dir", ridge_dir.as_posix(), *LINEAR_EVALUATION_ARGUMENTS]
    if hasattr(evaluate_linear, "run_evaluation"):
        evaluate_linear.run_evaluation(out_dir=ridge_dir.as_posix())
    else:
        _call_with_command_line_arguments(evaluate_linear, arguments)
    return True


def stage_tree_evaluation(tree_dir: Path) -> bool:
    _banner("[4b] EVALUATION: tree model (evaluate_tree)")
    evaluate_tree = _import_optional_stage_module("evaluate_tree")
    if evaluate_tree is None:
        print("evaluate_tree.py not found -> skipped.")
        return False
    if not (tree_dir / "tree_predictions.csv").exists():
        raise FileNotFoundError(f"{tree_dir / 'tree_predictions.csv'} not found: run the tree model first (RUN_TREE_MODEL = True, SAVE_TREE_OUTPUTS = True)")
    evaluate_tree.run_evaluation(run_dir=tree_dir.as_posix(), **TREE_EVALUATION_OPTIONS)
    return True


def _run_stage_safely(stage_name: str, function, *arguments) -> str:
    """Evaluations run last and must not stop each other: report the failure and continue."""
    try:
        return stage_name if function(*arguments) else f"{stage_name} (skipped)"
    except Exception:
        print(f"\n!!! {stage_name} FAILED:")
        traceback.print_exc()
        return f"{stage_name} (FAILED)"


# ============================================================================= Main

def main() -> None:
    started_at = time.time()
    ridge_dir, tree_dir = _make_output_dirs()
    print(f"Ridge folder: {ridge_dir.resolve()}\nTree folder:  {tree_dir.resolve()}")
    ctx: Dict[str, Any] = {}
    stages_run: List[str] = []

    if RUN_RIDGE:
        stage_ridge(ridge_dir, ctx)
        stages_run.append("ridge")
    if RUN_TREE_PREPROCESSING:
        stages_run.append("tree_preprocessing" if stage_tree_preprocessing(ridge_dir, tree_dir, ctx) else "tree_preprocessing (skipped)")
    if RUN_TREE_MODEL:
        stages_run.append("tree_model" if stage_tree_model(ridge_dir, tree_dir, ctx) else "tree_model (skipped)")

    # evaluation: only at the very end, one switch per file
    if RUN_LINEAR_EVALUATION:
        stages_run.append(_run_stage_safely("linear_evaluation", stage_linear_evaluation, ridge_dir))
    if RUN_TREE_EVALUATION:
        stages_run.append(_run_stage_safely("tree_evaluation", stage_tree_evaluation, tree_dir))

    _banner("SUMMARY")
    print(f"Stages: {', '.join(stages_run) if stages_run else 'none (all switches off)'} | total {time.time() - started_at:.1f}s")
    for label, folder in (("ridge", ridge_dir), ("tree", tree_dir)):
        if folder.exists():
            print(f"Files in {label} folder: {sorted(path.name for path in folder.iterdir() if not path.name.startswith('.'))}")


if __name__ == "__main__":
    main()


