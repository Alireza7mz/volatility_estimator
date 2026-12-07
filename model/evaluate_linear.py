

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from scipy import stats

from . import prep_linear as rp
from config import MODEL_DATA_DIR




"""
Deep evaluation of the ridge walk-forward.

PART A  uses only the saved outputs (ridge_predictions.csv, ridge_coefficients.csv, run_config.json):
        data-quality checks, metrics vs benchmarks, Mincer-Zarnowitz calibration, Diebold-Mariano tests,
        yearly / regime / weekday breakdowns, residual diagnostics, tail concentration, coefficient stability.

PART B  re-runs the model with a fast numpy engine on the SAME data (it first proves the engine reproduces the
        saved predictions) to answer questions the outputs alone cannot:
          - leakage battery (alignment, positive/negative controls, horizon placebo, purge sensitivity,
            look-ahead perturbation, global-vs-fold scaler)
          - benchmarks (persistence, 5/22/66-session means, HAR-OLS)
          - feature analysis (drop-one, add-one, blocks, permutation importance, variance share, VIF, collinearity)
          - window length x alpha sweep with honest early-select / late-report
          - residual screen against every column of the feature table

Everything ends with a PASS / WARN / FAIL scorecard and rule-based findings. Tables go to CSV, figures to PNG.

What the leakage battery can and cannot do: it detects a misaligned label, a feature that carries the label
(it dominates the model, shows a lead profile, or makes R2 / the gain over HAR implausible), contaminated scaling and
future-dependent forecasts. It cannot prove that no leak exists: a subtle look-ahead inside one feature's construction is
best caught by the truncation test of the feature builders (rebuild from data cut at date t and compare row t).

Run:  python evaluate_linear_deep.py [--run-dir outputs/ridge_test] [--quick] [--no-plots]
"""





# ============================================================================= SETTINGS =============================================================================



RUN_DIR                    = Path(MODEL_DATA_DIR / "ridge")

FEATURES_DIR:Optional[Path] = None             # None -> ridge_preprocessing.FEATURES_DIR


RUN_PART_B                 = True
MAKE_PLOTS                 = True
QUICK                      = False              # True: fewer windows / alphas / permutations


CANDIDATE_EXTRAS           = [
    "jshare_d", "har_ewma", "act_std_22d_log", "liq_spread_rel_5d", "liq_depth_rel_5d",
    "dow_mon", "dow_tue", "dow_wed", "dow_thu",
]


WINDOWS                    = [120, 250, 500, 750, 1000, None]   # None = expanding
ALPHAS                     = [0.01, 0.1, 1.0, 10.0, 100.0, 1000.0]
PURGES                     = [0, 1, 2, 5, 10, 22]
SPLIT_DATE                 = "2019-01-01"       # early period selects the parameters, late period reports
N_PERM                     = 30
SEED                       = 0
ROLL                       = 250                # rolling-diagnostics window (sessions)
SCREEN_T                   = 3.5                # |t| threshold for the residual screen (about 130 columns tested)

SCORE:    List[Dict[str, str]] = []             # scorecard rows
FINDINGS: List[str]            = []


def flag(name: str, status: str, detail: str) -> None:
    SCORE.append({"check": name, "status": status, "detail": detail})
    print(f"  [{status:4s}] {name}: {detail}")


def banner(t: str) -> None:
    print(f"\n{'=' * 90}\n{t}\n{'=' * 90}")



# ============================================================================= STATS UTILITIES =============================================================================



def qlike(e: np.ndarray) -> np.ndarray:
    """QLIKE on variance for log-vol errors e = y - pred: r - log r - 1 with r = exp(2e)."""
    return np.exp(2 * e) - 2 * e - 1




def metrics(y: np.ndarray, p: np.ndarray) -> Dict[str, float]:
    e   = y - p
    sst = np.sum((y - y.mean()) ** 2)
    return {
        "n":     len(y),
        "RMSE":  float(np.sqrt(np.mean(e ** 2))),
        "MAE":   float(np.mean(np.abs(e))),
        "bias":  float(e.mean()),
        "QLIKE": float(np.mean(qlike(e))),
        "R2":    float(1 - np.sum(e ** 2) / sst),
        "corr":  float(np.corrcoef(y, p)[0, 1]),
    }




def nw_var_mean(u: np.ndarray, lags: int) -> float:
    u = u - u.mean()
    n = len(u)
    s = u @ u / n
    for l in range(1, lags + 1):
        s += 2 * (1 - l / (lags + 1)) * (u[l:] @ u[:-l]) / n
    return s / n




def dm_test(loss_model: np.ndarray, loss_bench: np.ndarray) -> Dict[str, float]:
    """Diebold-Mariano with Newey-West variance. mean_diff < 0 means the model has the lower loss."""
    d    = loss_model - loss_bench
    n    = len(d)
    lags = max(1, int(round(n ** (1 / 3))))
    se   = math.sqrt(max(nw_var_mean(d, lags), 1e-18))
    stat = d.mean() / se
    return {
        "mean_diff": float(d.mean()),
        "stat":      float(stat),
        "p":         float(2 * (1 - stats.norm.cdf(abs(stat)))),
    }




def ols_hac(X: np.ndarray, y: np.ndarray, lags: int):
    b     = np.linalg.lstsq(X, y, rcond=None)[0]
    u     = y - X @ b
    Xu    = X * u[:, None]
    omega = Xu.T @ Xu
    for l in range(1, lags + 1):
        g     = Xu[l:].T @ Xu[:-l]
        omega += (1 - l / (lags + 1)) * (g + g.T)
    xtxi = np.linalg.inv(X.T @ X)
    cov  = xtxi @ omega @ xtxi
    return b, np.sqrt(np.diag(cov)), cov




def mincer_zarnowitz(y: np.ndarray, p: np.ndarray) -> Dict[str, float]:
    X          = np.column_stack([np.ones(len(p)), p])
    b, se, cov = ols_hac(X, y, lags=5)
    diff       = b - np.array([0.0, 1.0])
    wald       = float(diff @ np.linalg.inv(cov) @ diff)
    return {
        "intercept":       float(b[0]),
        "slope":           float(b[1]),
        "se_intercept":    float(se[0]),
        "se_slope":        float(se[1]),
        "wald_p(a=0,b=1)": float(stats.chi2.sf(wald, 2)),
    }




def acf(x: np.ndarray, nlags: int) -> np.ndarray:
    x = x - x.mean()
    d = x @ x
    return np.array([x[l:] @ x[:-l] / d for l in range(1, nlags + 1)])




def ljung_box(x: np.ndarray, k: int) -> float:
    r = acf(x, k)
    n = len(x)
    q = n * (n + 2) * np.sum(r ** 2 / (n - np.arange(1, k + 1)))
    return float(stats.chi2.sf(q, k))





# ======================================================= FAST RIDGE ENGINE (same math as sklearn Ridge + per-fold standardization) =======================================================



def ridge_walk_forward(
    X: np.ndarray,
    y: np.ndarray,
    window: Optional[int],
    alpha: float,
    purge: int = 0,
    min_train: int = 250,
    scaler: str = "fold",
    details: bool = False,
) -> Dict[str, np.ndarray]:
    """One-step rolling (window) or expanding (window=None) walk-forward. Row i is predicted from rows < i - purge."""
    n, p  = X.shape
    size  = window if window is not None else min_train
    start = size + purge
    pred  = np.full(n, np.nan)

    if details:
        Z_te, W, B, S, COND = (
            np.full((n, p), np.nan),
            np.full((n, p), np.nan),
            np.full(n, np.nan),
            np.full((n, p), np.nan),
            np.full(n, np.nan),
        )

    if scaler == "global":
        gm, gs = X.mean(0), X.std(0)
        gs     = np.where(gs < 1e-12, 1.0, gs)

    eye = np.eye(p)

    for i in range(start, n):
        tr_e = i - purge
        tr_s = tr_e - window if window is not None else 0
        assert tr_e <= i - purge and tr_s >= 0
        Xtr, ytr = X[tr_s:tr_e], y[tr_s:tr_e]

        if scaler == "fold":
            m = Xtr.mean(0)
            s = Xtr.std(0)
            s = np.where(s < 1e-12, 1.0, s)
        else:
            m, s = gm, gs

        Z    = (Xtr - m) / s
        zm   = Z.mean(0)
        zc   = Z - zm
        ym   = ytr.mean()
        gram = zc.T @ zc
        w    = np.linalg.solve(gram + alpha * eye, zc.T @ (ytr - ym))
        b    = ym - zm @ w
        z_te = (X[i] - m) / s

        pred[i] = z_te @ w + b

        if details:
            Z_te[i], W[i], B[i], S[i] = z_te, w, b, s
            COND[i]                   = np.linalg.cond(gram)

    out = {"pred": pred, "start": start}
    if details:
        out.update(Z_te=Z_te, W=W, B=B, S=S, COND=COND)
    return out







# ============================================================================= PART A: output diagnostics =============================================================================



def part_a(pred: pd.DataFrame, coef: pd.DataFrame, cfg: dict, out: Path) -> Dict[str, object]:
    banner("PART A: diagnostics from the saved outputs")

    d     = pred.sort_values("session_date").reset_index(drop=True)
    dates = d["session_date"]
    y, p  = d["y_true"].to_numpy(), d["y_pred_ridge"].to_numpy()
    e     = y - p
    res: Dict[str, object] = {}

    # ---- A1 data quality ----------------------------------------------------------------
    print("\nA1. Output integrity")
    flag("dates sorted and unique",
         "PASS" if dates.is_monotonic_increasing and dates.is_unique else "FAIL",
         f"{len(d):,} rows")
    flag("no NaN in y / forecast",
         "PASS" if np.isfinite(y).all() and np.isfinite(p).all() else "FAIL",
         "")
    ntr = d["n_train_rows"].unique()
    flag("training size constant (rolling window)",
         "PASS" if len(ntr) == 1 else "WARN",
         f"n_train_rows values: {ntr[:5]}")
    if {"train_end"} <= set(d.columns):
        flag("train_end < forecast origin",
             "PASS" if (d["train_end"] < dates).all() else "FAIL",
             "")
    gaps = dates.diff().dt.days.dropna()
    flag("calendar gaps between OOS rows > 7 days",
         "PASS" if (gaps > 7).sum() == 0 else "WARN",
         f"{int((gaps > 7).sum())} gaps, largest {int(gaps.max())} days")

    # ---- A2 metrics vs benchmarks from the file -----------------------------------------
    print("\nA2. Metrics and benchmarks (benchmarks built only from labels already realised at forecast time)")
    yl    = d["y_last_known"].to_numpy()
    ys    = pd.Series(y)
    bench = {
        "ridge":       p,
        "persistence": yl,
        "mean5":       ys.shift(1).rolling(5).mean().to_numpy(),
        "mean22":      ys.shift(1).rolling(22).mean().to_numpy(),
    }
    ok    = np.all([np.isfinite(v) for v in bench.values()], axis=0)
    table = pd.DataFrame({k: metrics(y[ok], v[ok]) for k, v in bench.items()}).T
    print(table.round(4).to_string())
    res["metrics"] = table
    table.to_csv(out / "metrics_vs_benchmarks.csv")

    sk_p  = 1 - table.loc["ridge", "RMSE"] ** 2 / table.loc["persistence", "RMSE"] ** 2
    sk_22 = 1 - table.loc["ridge", "RMSE"] ** 2 / table.loc["mean22", "RMSE"] ** 2
    print(f"MSE skill: vs persistence {sk_p:+.1%} | vs 22-session mean {sk_22:+.1%}")

    r2_r = float(table.loc["ridge", "R2"])
    flag("R2 plausibility", "WARN" if r2_r > 0.80 else "PASS",
         f"OOS R2 {r2_r:.3f}. Daily log-vol forecasts from 5-minute RV typically reach about 0.5-0.7 on EURUSD; "
         f"above 0.8 verify label alignment and look for look-ahead in the features")

    dm_rows = []
    for name in ("persistence", "mean5", "mean22"):
        for lname, lf in (("squared", lambda x: x ** 2), ("qlike", qlike)):
            r = dm_test(lf(y[ok] - p[ok]), lf(y[ok] - bench[name][ok]))
            dm_rows.append({"benchmark": name, "loss": lname, **r})
    dm = pd.DataFrame(dm_rows)
    print("\nDiebold-Mariano (negative mean_diff = ridge better):")
    print(dm.round(5).to_string(index=False))
    dm.to_csv(out / "dm_tests_vs_simple_benchmarks.csv", index=False)

    # ---- A3 calibration -------------------------------------------------------------------------
    print("\nA3. Calibration (Mincer-Zarnowitz, HAC standard errors)")
    mz        = mincer_zarnowitz(y, p)
    res["mz"] = mz
    print({k: round(float(v), 4) for k, v in mz.items()})

    s_lo, s_hi = mz["slope"] - 2 * mz["se_slope"], mz["slope"] + 2 * mz["se_slope"]
    if s_hi < 1:
        flag("MZ slope", "WARN",
             f"{mz['slope']:.3f} (95% band {s_lo:.3f}..{s_hi:.3f}) < 1: forecasts over-react (more shrinkage / longer window)")
        FINDINGS.append(f"Forecasts over-react: MZ slope {mz['slope']:.2f} < 1. Try larger alpha or a longer window.")
    elif s_lo > 1:
        flag("MZ slope", "WARN", f"{mz['slope']:.3f} > 1: forecasts under-react (less shrinkage)")
    else:
        flag("MZ slope", "PASS", f"{mz['slope']:.3f} (95% band {s_lo:.3f}..{s_hi:.3f}) includes 1")

    dec = (
        pd.DataFrame({"pred": p, "y": y})
        .assign(bin=pd.qcut(p, 10, labels=False, duplicates="drop"))
        .groupby("bin")
        .agg(n=("y", "size"), mean_pred=("pred", "mean"), mean_actual=("y", "mean"))
    )
    dec["gap"] = dec["mean_actual"] - dec["mean_pred"]
    print("\nForecast deciles (actual - forecast should be ~0 in every decile):")
    print(dec.round(3).to_string())
    dec.to_csv(out / "calibration_deciles.csv")
    res["deciles"] = dec

    # QLIKE-optimal constant shift (in-sample estimate, for information)
    c_star     = 0.5 * math.log(np.mean(np.exp(2 * e)))
    q0, q1     = qlike(e).mean(), qlike(e - c_star).mean()
    res["c_star"] = c_star
    print(f"\nQLIKE-optimal constant shift of the log-vol forecast: {c_star:+.4f} (~{math.exp(c_star) - 1:+.1%} on vol): "
          f"QLIKE {q0:.4f} -> {q1:.4f}. Estimate it causally before using it.")

    # ---- A4 yearly ------------------------------------------------------------------------------
    print("\nA4. Performance by year")
    yy = []
    for yr, g in d.assign(year=dates.dt.year).groupby("year"):
        gy, gp, gl = g["y_true"].to_numpy(), g["y_pred_ridge"].to_numpy(), g["y_last_known"].to_numpy()
        m_r, m_p   = metrics(gy, gp), metrics(gy, gl)
        slope      = np.polyfit(gp, gy, 1)[0] if len(g) > 10 else np.nan
        yy.append({
            "year":             yr,
            "n":                len(g),
            "RMSE":             m_r["RMSE"],
            "RMSE_persist":     m_p["RMSE"],
            "skill_vs_persist": 1 - m_r["RMSE"] ** 2 / m_p["RMSE"] ** 2,
            "R2":               m_r["R2"],
            "bias":             m_r["bias"],
            "QLIKE":            m_r["QLIKE"],
            "MZ_slope":         slope,
        })
    yearly        = pd.DataFrame(yy)
    res["yearly"] = yearly
    print(yearly.round(4).to_string(index=False))
    yearly.to_csv(out / "yearly.csv", index=False)

    worse = yearly[yearly["skill_vs_persist"] < 0]
    flag("ridge beats persistence in every year",
         "PASS" if worse.empty else "WARN",
         "all years" if worse.empty else f"years with negative skill: {worse['year'].tolist()}")

    # ---- A5 regimes -----------------------------------------------------------------------------
    print("\nA5. Regime breakdowns (buckets use ex-ante information: forecast level, weekday of the origin)")
    reg  = []
    terc = pd.qcut(p, 3, labels=["low-vol forecast", "mid", "high-vol forecast"])
    for lab, g in pd.DataFrame({"y": y, "p": p, "bucket": terc}).groupby("bucket", observed=True):
        m = metrics(g["y"].to_numpy(), g["p"].to_numpy())
        reg.append({"split": "forecast tercile", "bucket": lab, **m})

    wd    = dates.dt.weekday
    names = ["Mon", "Tue", "Wed", "Thu", "Fri"]
    for k in range(5):
        msk = (wd == k).to_numpy()
        if msk.sum() > 20:
            reg.append({"split": "origin weekday", "bucket": f"{names[k]}->next", **metrics(y[msk], p[msk])})

    half = len(d) // 2
    reg.append({"split": "half", "bucket": "first half",  **metrics(y[:half],  p[:half])})
    reg.append({"split": "half", "bucket": "second half", **metrics(y[half:], p[half:])})

    regimes        = pd.DataFrame(reg)
    res["regimes"] = regimes
    print(regimes[["split", "bucket", "n", "RMSE", "bias", "QLIKE", "R2"]].round(4).to_string(index=False))
    regimes.to_csv(out / "regimes.csv", index=False)

    hi = regimes[regimes["bucket"] == "high-vol forecast"]["bias"].iloc[0]
    lo = regimes[regimes["bucket"] == "low-vol forecast"]["bias"].iloc[0]
    if hi > 0.05:
        FINDINGS.append(f"Under-forecast when volatility is forecast high (bias {hi:+.3f}): spikes are under-predicted.")
    if lo < -0.05:
        FINDINGS.append(f"Over-forecast when volatility is forecast low (bias {lo:+.3f}).")

    # ---- A6 residuals ---------------------------------------------------------------------------
    print("\nA6. Residual diagnostics")
    r    = acf(e, 22)
    band = 1.96 / math.sqrt(len(e))
    print(f"mean {e.mean():+.4f} | sd {e.std():.4f} | skew {stats.skew(e):+.3f} | excess kurtosis {stats.kurtosis(e):+.3f} | "
          f"quantiles 1/5/50/95/99%: {np.round(np.quantile(e, [.01, .05, .5, .95, .99]), 3).tolist()}")
    print("ACF lags 1-10:", np.round(r[:10], 3).tolist(), f"| lag 22: {r[21]:+.3f} | 95% band +/-{band:.3f}")

    lb10, lb22, arch10 = ljung_box(e, 10), ljung_box(e, 22), ljung_box(e ** 2, 10)
    print(f"Ljung-Box p (10 lags) {lb10:.4f} | (22 lags) {lb22:.4f} | squared residuals (ARCH, 10 lags) {arch10:.4f}")
    res["acf"] = r

    flag("residual autocorrelation (Ljung-Box 10)",
         "PASS" if lb10 > 0.05 else "WARN",
         f"p={lb10:.4f}, lag1 {r[0]:+.3f}, lag5 {r[4]:+.3f}")
    if lb10 <= 0.05:
        FINDINGS.append("Residuals are autocorrelated: slow-moving information is left in the errors (level adaptation, weekday, events).")
    if r[4] > r[0] + 0.03 and r[4] > band:
        FINDINGS.append(f"ACF at lag 5 ({r[4]:+.3f}) exceeds lag 1 ({r[0]:+.3f}): a weekday pattern is likely. Test the weekday dummies.")
    flag("heavy-tailed residuals",
         "WARN" if stats.kurtosis(e) > 2 else "PASS",
         f"excess kurtosis {stats.kurtosis(e):+.2f}, skew {stats.skew(e):+.2f}")
    flag("squared-residual autocorrelation (ARCH)",
         "WARN" if arch10 < 0.05 else "PASS",
         f"p={arch10:.4f}")
    if arch10 < 0.05:
        FINDINGS.append("Forecast uncertainty clusters (ARCH effect in residuals): quantile outputs / scaled intervals will help.")

    # weekday of residual (target weekday)
    wmean       = pd.DataFrame({"wd": wd, "e": e}).groupby("wd")["e"].agg(["mean", "std", "size"])
    wmean["t"]  = wmean["mean"] / (wmean["std"] / np.sqrt(wmean["size"]))
    wmean.index = [names[i] for i in wmean.index]
    print("\nMean residual by origin weekday (target = next session):")
    print(wmean.round(4).to_string())
    res["weekday_resid"] = wmean

    # ---- A7 tails -------------------------------------------------------------------------------
    print("\nA7. Tail concentration")
    se    = e ** 2
    order = np.argsort(-se)
    top1  = se[order[: max(1, len(se) // 100)]].sum() / se.sum()
    top5  = se[order[: max(1, len(se) // 20)]].sum() / se.sum()
    print(f"share of total squared error from the worst 1% of days: {top1:.1%} | worst 5%: {top5:.1%}")

    worst = d.iloc[order[:15]][["session_date", "y_true", "y_pred_ridge", "residual"]]
    print(worst.round({"y_true": 3, "y_pred_ridge": 3, "residual": 3}).to_string(index=False))
    worst.to_csv(out / "worst_days.csv", index=False)
    flag("error concentration",
         "WARN" if top5 > 0.35 else "PASS",
         f"worst 5% of days = {top5:.1%} of squared error")

    # ---- A8 rolling performance -----------------------------------------------------------------
    print("\nA8. Rolling stability")
    roll           = pd.DataFrame({"date": dates, "se_r": se, "se_p": (y - yl) ** 2, "e": e})
    roll["rmse_r"] = np.sqrt(roll["se_r"].rolling(ROLL).mean())
    roll["rmse_p"] = np.sqrt(roll["se_p"].rolling(ROLL).mean())
    roll["skill"]  = 1 - roll["rmse_r"] ** 2 / roll["rmse_p"] ** 2
    roll["bias"]   = roll["e"].rolling(ROLL).mean()
    frac           = (roll["skill"].dropna() > 0).mean()
    print(f"rolling {ROLL}-session MSE skill vs persistence: min {roll['skill'].min():+.1%}, median {roll['skill'].median():+.1%}, "
          f"max {roll['skill'].max():+.1%} | positive in {frac:.0%} of windows | rolling bias range "
          f"{roll['bias'].min():+.3f}..{roll['bias'].max():+.3f}")
    flag("rolling skill positive", "PASS" if frac > 0.95 else "WARN", f"{frac:.0%} of rolling windows")
    res["roll"] = roll

    # ---- A9 coefficients ------------------------------------------------------------------------
    print("\nA9. Coefficient stability (standardized units)")
    cols  = [c for c in coef.columns if c not in ("session_date", "fold_id", "intercept")]
    C     = coef.sort_values("session_date")[cols]
    steps = C.diff().abs().dropna()
    cs    = pd.DataFrame({
        "mean":          C.mean(),
        "std":           C.std(),
        "min":           C.min(),
        "max":           C.max(),
        "pct_positive":  (C > 0).mean(),
        "mean/std":      C.mean() / C.std(),
        "mean_abs_step": steps.mean(),
        "sign_flips":    (np.sign(C).diff().abs() > 0).sum(),
    })
    print(cs.round(4).to_string())
    cs.to_csv(out / "coef_stats.csv")
    res["coef_stats"] = cs

    unstable = cs[(cs["mean/std"].abs() < 0.5)].index.tolist()
    FINDINGS.append(f"Coefficients with |mean/std| < 0.5 (sign-unstable, not identifiable at this window/alpha): {unstable}.")
    zero_steps = int((steps.sum(axis=1) == 0).sum())
    flag("refit is real (coefficients change between folds)",
         "PASS" if zero_steps < 0.01 * len(C) else "FAIL",
         f"{zero_steps} zero-change steps of {len(C) - 1}")
    return res








# ============================================================================= PART B: experiments with the engine =============================================================================




def part_b(pred: pd.DataFrame, cfg: dict, resA: dict, out: Path) -> Dict[str, object]:
    banner("PART B: engine experiments (leakage battery, benchmarks, features, window / alpha)")

    t0        = time.time()
    rng       = np.random.default_rng(SEED)
    geom      = cfg.get("window_geometry", {})
    window    = geom.get("train_window", 250)
    alpha     = cfg.get("ridge", {}).get("alpha", 1.0)
    purge_cfg = geom.get("purge", 0)
    core      = cfg.get("ridge_features") or rp.get_ridge_features()
    fdir      = FEATURES_DIR or rp.FEATURES_DIR

    raw       = rp.load_features(fdir)
    extras    = [c for c in CANDIDATE_EXTRAS if c in raw.columns and c not in core]
    union     = core + extras
    data_c    = rp.prepare_dataset(raw, core)
    data_u    = rp.prepare_dataset(raw, union)
    same_rows = len(data_c) == len(data_u)
    print(f"core features {len(core)} | candidate extras found {len(extras)} | rows core {len(data_c)} / union {len(data_u)}")

    D     = data_u if same_rows else data_u
    X_all = D.select(union).to_numpy().astype(float)
    y     = D[rp.TARGET_COL].to_numpy().astype(float)
    dates = pd.to_datetime(D[rp.DATE_COL].to_numpy())
    n     = len(y)
    cix   = [union.index(c) for c in core]
    Xc    = X_all[:, cix]
    res: Dict[str, object] = {}




    # ---- B0 engine reproduces the production predictions --------------------------------
    print("\nB0. Does the evaluation engine reproduce the saved predictions?")
    yc     = data_c[rp.TARGET_COL].to_numpy().astype(float)
    eng    = ridge_walk_forward(data_c.select(core).to_numpy().astype(float), yc, window, alpha, purge_cfg)
    dc     = pd.to_datetime(data_c[rp.DATE_COL].to_numpy())
    mine   = pd.Series(eng["pred"], index=dc)
    saved  = pred.set_index("session_date")["y_pred_ridge"]
    common = saved.index.intersection(mine.dropna().index)
    diff   = float(np.abs(saved.loc[common].to_numpy() - mine.loc[common].to_numpy()).max()) if len(common) else np.nan
    flag("engine == saved predictions (same data / window / alpha / purge)",
         "PASS" if len(common) == len(saved) and diff < 1e-7 else "WARN",
         f"max abs diff {diff:.2e} on {len(common)}/{len(saved)} rows (window {window}, alpha {alpha}, purge {purge_cfg})")






    # ---- B1 leakage battery -------------------------------------------------------------
    print("\nB1. Leakage battery (purge in the run: %d)" % purge_cfg)
    lk: List[Dict[str, object]] = []

    # (a) label alignment on the raw table: target[d] must equal har_d[d+1] when both sessions are adjacent
    if "har_d" in raw.columns and rp.TARGET_COL in raw.columns:
        rr  = raw.select(rp.DATE_COL, "har_d", rp.TARGET_COL).to_pandas().sort_values(rp.DATE_COL).reset_index(drop=True)
        nxt = rr["har_d"].shift(-1)
        gap = (rr[rp.DATE_COL].shift(-1) - rr[rp.DATE_COL]).dt.days
        m   = rr[rp.TARGET_COL].notna() & nxt.notna() & (gap <= 7)
        err = (rr.loc[m, rp.TARGET_COL] - nxt[m]).abs()
        mx  = float(err.max())
        flag("label alignment: target[d] == har_d[d+1]", "PASS" if mx < 1e-6 else "FAIL",
             f"max abs diff {mx:.2e} on {int(m.sum())} pairs" + ("" if mx < 1e-6 else " (misaligned label or different price series for target and features)"))
        lk.append({"test": "alignment", "value": mx})
    else:
        flag("label alignment", "SKIP", "har_d or target column missing")

    def r2_of(Xa, ya, w=window, a=alpha, pg=purge_cfg):
        o = ridge_walk_forward(Xa, ya, w, a, pg)
        ok = np.isfinite(o["pred"])
        return metrics(ya[ok], o["pred"][ok])["R2"], o

    r2_base, base_out = r2_of(Xc, y)
    print(f"baseline OOS R2 (engine, core features): {r2_base:.4f}")

    # (b) horizon placebo and positive control
    pl_rows = {}
    for k in (-1, 1, 2, 5):
        if k > 0:
            Xk, yk = Xc[:-k], y[k:]
        else:
            Xk, yk = Xc[-k:], y[:k]
        pl_rows[k], _ = r2_of(Xk, yk)
    print("R2 by target shift k (k=0 baseline; k>0 predicts further ahead; k=-1 predicts a session already known):",
          {k: round(v, 4) for k, v in pl_rows.items()})
    if "har_d" in core:
        flag("positive control (target already in features)", "PASS" if pl_rows[-1] > 0.9 else "WARN",
             f"R2 {pl_rows[-1]:.3f} (expected ~1): the test has power" if pl_rows[-1] > 0.9 else
             f"R2 {pl_rows[-1]:.3f}: engine/feature alignment may be off or rows were dropped around gaps")
    ratio1 = pl_rows[1] / r2_base
    st = "PASS" if 0.85 <= ratio1 <= 1.02 else ("WARN" if 0.70 <= ratio1 < 0.85 else "FAIL")
    flag("horizon placebo: R2(k=+1)/R2(k=0)", st,
         f"{ratio1:.3f} (clean volatility models decay slowly, ~0.9-1.0). A collapse (<0.7) means the skill depends on information "
         f"that is exactly aligned with the label: a leakage signature. >1.02 would mean farther is easier: also suspicious")
    lk += [{"test": f"R2_shift_{k}", "value": v} for k, v in pl_rows.items()]

    # (c) shuffled target
    ysh      = rng.permutation(y)
    r2_sh, _ = r2_of(Xc, ysh)
    exp_r2   = -Xc.shape[1] / (window if window else 250)
    flag("shuffled-target placebo", "PASS" if (3 * exp_r2 <= r2_sh <= 0.03) else "FAIL",
         f"R2 {r2_sh:+.4f} (expected about {exp_r2:+.3f}: a model fitted to noise)")
    lk.append({"test": "shuffled_target_R2", "value": r2_sh})

    # (d) purge sensitivity
    start_c = window + max(PURGES)
    pr      = []
    for pg in PURGES:
        o  = ridge_walk_forward(Xc, y, window, alpha, pg)
        ok = np.arange(n) >= start_c
        pr.append({"purge": pg, **metrics(y[ok], o["pred"][ok])})
    prt                   = pd.DataFrame(pr)
    prt["rmse_vs_purge0"] = prt["RMSE"] / prt["RMSE"].iloc[0] - 1
    print("\nPurge sensitivity (identical OOS rows for all purges):")
    print(prt[["purge", "RMSE", "QLIKE", "R2", "rmse_vs_purge0"]].round(5).to_string(index=False))
    jump = float(prt.loc[prt["purge"] == 1, "rmse_vs_purge0"].iloc[0]) if (prt["purge"] == 1).any() else 0.0
    st = "PASS" if jump < 0.01 else ("WARN" if jump < 0.03 else "FAIL")
    flag("purge sensitivity (purge 0 -> 1)", st,
         f"RMSE changes {jump:+.2%}. Horizon-1 labels need no purge; staler data costs only a little. A jump >3% would indicate overlap/leakage")
    prt.to_csv(out / "purge_sensitivity.csv", index=False)
    res["purge"] = prt

    # (e) look-ahead perturbation
    mid          = n // 2
    X2           = Xc.copy()
    X2[mid + 1:] = X2[mid + 1:] * 3 + 7
    o2           = ridge_walk_forward(X2, y, window, alpha, purge_cfg)
    a_, b_       = base_out["pred"][: mid + 1], o2["pred"][: mid + 1]
    fin          = np.isfinite(a_) & np.isfinite(b_)
    mxd          = float(np.abs(a_[fin] - b_[fin]).max())
    same         = bool(np.array_equal(np.isfinite(a_), np.isfinite(b_)) and mxd < 1e-9)
    flag("look-ahead perturbation (future rows altered)", "PASS" if same else "FAIL",
         f"forecasts up to the altered point are unchanged (max abs diff {mxd:.1e})" if same
         else f"past forecasts changed when only the future was altered (max abs diff {mxd:.1e})")

    # (f) global vs fold scaler
    og     = ridge_walk_forward(Xc, y, window, alpha, purge_cfg, scaler="global")
    ok     = np.isfinite(og["pred"]) & np.isfinite(base_out["pred"])
    rg, rf = metrics(y[ok], og["pred"][ok])["RMSE"], metrics(y[ok], base_out["pred"][ok])["RMSE"]
    print(f"\nglobal (leaky) scaler RMSE {rg:.5f} vs per-fold scaler {rf:.5f} ({rg / rf - 1:+.2%}): "
          f"shows how much a scaling leak would flatter the result")
    lk.append({"test": "global_vs_fold_scaler_rmse_ratio", "value": rg / rf})
    # (g) lead-lag profile: a feature known at the end of session t should correlate with that session's own volatility
    #     (label of row t-1) at least as much as with the next session's (label of row t)
    prof = []
    for j, nm in enumerate(union):
        f       = X_all[:, j]
        c_now   = np.corrcoef(f[1:], y[:-1])[0, 1]   # feature at t vs volatility of session t
        c_next  = np.corrcoef(f, y)[0, 1]            # feature at t vs volatility of session t+1 (the label)
        c_next2 = np.corrcoef(f[:-1], y[1:])[0, 1]   # feature at t vs volatility of session t+2
        prof.append({
            "feature":        nm,
            "corr_session_t": c_now,
            "corr_label_t+1": c_next,
            "corr_t+2":       c_next2,
            "lead_excess":    c_next - c_now,
        })
    proft = pd.DataFrame(prof).set_index("feature")
    proft.to_csv(out / "lead_lag_profile.csv")
    bad_lead = proft[proft["lead_excess"] > 0.10]
    print("\nLead-lag profile (lead_excess = corr with next session's vol minus corr with the feature's own session; expected <= ~0.02):")
    print(proft.sort_values("lead_excess", ascending=False).head(6).round(4).to_string())
    flag("lead-lag profile of features", "FAIL" if (proft["lead_excess"] > 0.20).any() else ("WARN" if len(bad_lead) else "PASS"),
         f"features that relate more to the FUTURE session than to their own: {bad_lead.index.tolist()}" if len(bad_lead) else "no feature leads its own session")
    pd.DataFrame(lk).to_csv(out / "leakage_tests.csv", index=False)
    res["r2_shift"] = pl_rows






    # ---- B2 benchmarks (same rows as the production run) --------------------------------
    print("\nB2. Benchmarks on identical rows")
    start = window + purge_cfg
    rows  = np.arange(start, n)
    preds: Dict[str, np.ndarray] = {"ridge (production)": base_out["pred"]}
    for nm in ("har_d", "har_w", "har_m", "har_q"):
        if nm in core:
            preds[f"direct {nm}"] = X_all[:, union.index(nm)]
    har3 = [c for c in ("har_d", "har_w", "har_m") if c in union]
    if len(har3) == 3:
        preds["HAR-OLS (d,w,m)"] = ridge_walk_forward(X_all[:, [union.index(c) for c in har3]], y, window, 1e-8, purge_cfg)["pred"]
        preds["HAR3 ridge"] = ridge_walk_forward(X_all[:, [union.index(c) for c in har3]], y, window, alpha, purge_cfg)["pred"]
    har_core = [c for c in core if c.startswith("har_")]
    preds["HAR block only (ridge)"] = ridge_walk_forward(X_all[:, [union.index(c) for c in har_core]], y, window, alpha, purge_cfg)["pred"]
    bt = pd.DataFrame({k: metrics(y[rows], v[rows]) for k, v in preds.items()}).T
    bt["skill_vs_ridge_MSE"] = 1 - bt.loc["ridge (production)", "RMSE"] ** 2 / bt["RMSE"] ** 2
    print(bt[["RMSE", "MAE", "QLIKE", "R2", "bias", "skill_vs_ridge_MSE"]].round(4).to_string())
    bt.to_csv(out / "benchmarks_same_rows.csv")
    dmr = []
    for k, v in preds.items():
        if k == "ridge (production)":
            continue
        for lname, lf in (("squared", lambda z: z ** 2), ("qlike", qlike)):
            dmr.append({"benchmark": k, "loss": lname, **dm_test(lf(y[rows] - preds["ridge (production)"][rows]), lf(y[rows] - v[rows]))})
    dmt = pd.DataFrame(dmr)
    print("\nDiebold-Mariano: production ridge vs each (negative mean_diff = ridge better):")
    print(dmt.round(5).to_string(index=False))
    dmt.to_csv(out / "dm_tests_benchmarks.csv", index=False)
    res["bench"] = bt
    if "HAR-OLS (d,w,m)" in bt.index:
        gain  = bt.loc["HAR-OLS (d,w,m)", "RMSE"] / bt.loc["ridge (production)", "RMSE"] - 1
        p_row = dmt[(dmt["benchmark"] == "HAR-OLS (d,w,m)") & (dmt["loss"] == "squared")].iloc[0]
        if gain > 0.15:
            flag("gain over HAR-OLS plausibility", "FAIL" if gain > 0.40 else "WARN",
                 f"RMSE {gain:+.1%} vs HAR-OLS. Published extensions of HAR gain single digits; audit the feature that dominates (see drop-one / permutation tables)")
        better = gain > 0.01 and p_row["p"] < 0.05
        worse  = gain < -0.005 and p_row["p"] < 0.05
        flag("ridge (production) vs HAR-OLS", "PASS" if better else "WARN",
             f"RMSE improvement {gain:+.2%}, DM p={p_row['p']:.3f}" + (" (significantly WORSE than HAR-OLS)" if worse else ""))
        if worse:
            FINDINGS.append(f"Ridge is significantly WORSE than plain HAR-OLS (RMSE {gain:+.2%}, DM p={p_row['p']:.3f}): the extra features / shrinkage cost accuracy at this window.")
        elif not better:
            FINDINGS.append(f"Ridge is not clearly better than plain HAR-OLS (RMSE {gain:+.2%}, DM p={p_row['p']:.2f}): extra features have not paid off yet.")





    # ---- B3 feature analysis ------------------------------------------------------------
    print("\nB3. Feature analysis (all runs on identical rows)")
    prod = preds["ridge (production)"]
    fa   = []

    def run_feats(fl, label, kind):
        o    = ridge_walk_forward(X_all[:, [union.index(c) for c in fl]], y, window, alpha, purge_cfg)["pred"]
        m    = metrics(y[rows], o[rows])
        t_sq = dm_test((y[rows] - prod[rows]) ** 2, (y[rows] - o[rows]) ** 2)   # negative: production better
        t_ql = dm_test(qlike(y[rows] - prod[rows]), qlike(y[rows] - o[rows]))
        fa.append({
            "kind":             kind,
            "variant":          label,
            "RMSE":             m["RMSE"],
            "d_RMSE_vs_prod_%": 100 * (m["RMSE"] / metrics(y[rows], prod[rows])["RMSE"] - 1),
            "d_QLIKE_vs_prod":  m["QLIKE"] - metrics(y[rows], prod[rows])["QLIKE"],
            "DM_p_sq":          t_sq["p"],
            "DM_p_qlike":       t_ql["p"],
        })

    for c in core:                                                       # drop-one
        run_feats([f for f in core if f != c], f"- {c}", "drop-one")
    blocks = {
        "- activity block":                      [c for c in core if c.startswith("act_")],
        "- liquidity block":                     [c for c in core if c.startswith("liq_")],
        "- semivariance/BPV (har_neg_d, har_c_d)": [c for c in core if c in ("har_neg_d", "har_c_d")],
        "- har_q":                               ["har_q"] if "har_q" in core else [],
    }
    for lab, rm in blocks.items():
        if rm and len(core) - len(rm) >= 1:
            run_feats([f for f in core if f not in rm], lab, "block")
    for c in extras:                                                     # add-one
        run_feats(core + [c], f"+ {c}", "add-one")
    fat = pd.DataFrame(fa)
    print("d_RMSE_vs_prod_% > 0 for a drop means the feature helps; < 0 for an add means the extra helps (DM p vs production):")
    print(fat.round(4).to_string(index=False))
    fat.to_csv(out / "feature_ablation.csv", index=False)
    res["ablation"] = fat
    dom = fat[(fat["kind"] == "drop-one") & (fat["d_RMSE_vs_prod_%"] > 10)]
    if len(dom):
        worst_pct = float(dom["d_RMSE_vs_prod_%"].max())
        flag("single-feature dominance (drop-one)", "FAIL" if worst_pct > 25 else "WARN",
             f"dropping {dom['variant'].str.replace('- ', '').tolist()} raises RMSE by up to {worst_pct:.0f}%. "
             f"Real HAR-core features cost a few percent: audit these columns for look-ahead")
        FINDINGS.append(f"Feature(s) {dom['variant'].str.replace('- ', '').tolist()} carry a disproportionate share of the skill (drop-one RMSE +{worst_pct:.0f}%): audit their construction.")
    else:
        flag("single-feature dominance (drop-one)", "PASS", "no single feature raises RMSE by more than 10% when removed")
    useless = fat[(fat["kind"] == "drop-one") & (fat["d_RMSE_vs_prod_%"] <= 0)]["variant"].str.replace("- ", "").tolist()
    if useless:
        FINDINGS.append(f"Dropping these does not hurt (RMSE equal or better without them): {useless}.")
    helpful_add = fat[(fat["kind"] == "add-one") & (fat["d_RMSE_vs_prod_%"] < -0.1)]["variant"].tolist()
    if helpful_add:
        FINDINGS.append(f"Candidates that improve RMSE when added: {helpful_add}.")



    # permutation importance and variance share (production features, details run)
    det       = ridge_walk_forward(Xc, y, window, alpha, purge_cfg, details=True)
    ok        = np.isfinite(det["pred"])
    Z, W, B   = det["Z_te"][ok], det["W"][ok], det["B"][ok]
    yy, pp    = y[ok], det["pred"][ok]
    base_rmse = math.sqrt(np.mean((yy - pp) ** 2))
    contrib   = Z * W
    share     = np.array([np.cov(contrib[:, j], pp)[0, 1] for j in range(len(core))]) / np.var(pp, ddof=1)
    nperm     = 8 if QUICK else N_PERM
    perm      = np.zeros((nperm, len(core)))
    for b_ in range(nperm):
        for j in range(len(core)):
            Zp        = Z.copy()
            Zp[:, j]  = rng.permutation(Zp[:, j])
            perm[b_, j] = math.sqrt(np.mean((yy - (B + (Zp * W).sum(1))) ** 2)) - base_rmse
    imp = pd.DataFrame({
        "feature":               core,
        "perm_dRMSE":            perm.mean(0),
        "perm_sd":               perm.std(0),
        "var_share_of_forecast": share,
        "mean_abs_contrib":      np.abs(contrib).mean(0),
    }).set_index("feature")
    corr       = np.corrcoef(Xc.T)
    imp["VIF"] = np.diag(np.linalg.inv(corr))
    print("\nPermutation importance (OOS dRMSE when the feature's test values are shuffled), share of forecast variance, VIF:")
    print(imp.sort_values("perm_dRMSE", ascending=False).round(4).to_string())
    imp.to_csv(out / "feature_importance.csv")
    res["importance"] = imp
    pd.DataFrame(corr, index=core, columns=core).to_csv(out / "feature_correlation.csv")
    hi_vif = imp[imp["VIF"] > 10].index.tolist()
    if hi_vif:
        FINDINGS.append(f"VIF > 10 (collinear inputs): {hi_vif}. Individual coefficients are not interpretable; consider the difference basis or larger alpha.")
    cond = det["COND"][ok]
    print(f"\nTraining-window condition number of the Gram matrix: median {np.median(cond):.0f}, 95th pct {np.quantile(cond, .95):.0f}, max {cond.max():.0f}")
    flag("conditioning", "WARN" if np.median(cond) > 1e3 else "PASS", f"median condition number {np.median(cond):.0f}")
    har_ix = [j for j, c in enumerate(core) if c.startswith("har_")]
    persistence = (det["W"][ok] / det["S"][ok])[:, har_ix].sum(1)
    print(f"Effective persistence (sum of raw coefficients on har_* features): mean {persistence.mean():.3f}, "
          f"std {persistence.std():.3f}, min {persistence.min():.3f}, max {persistence.max():.3f} (log-vol HAR models typically 0.8-1.0)")
    if persistence.mean() < 0.7:
        FINDINGS.append(f"Effective persistence is low ({persistence.mean():.2f}): the ridge shrinks toward the window mean. Check alpha / window.")
    res["persistence"] = pd.Series(persistence, index=dates[ok])
    res["cond"] = pd.Series(cond, index=dates[ok])




    # ---- B4 window x alpha sweep --------------------------------------------------------
    print("\nB4. Training window x alpha sweep (identical OOS rows for every setting)")
    wins        = [250, 500] if QUICK else WINDOWS
    alps        = [0.1, 1.0, 100.0] if QUICK else ALPHAS
    fixed       = [w for w in wins if w is not None]
    sweep_start = max(fixed)
    srows       = np.arange(sweep_start + purge_cfg, n)
    sp: Dict[tuple, np.ndarray] = {}
    sw          = []
    for w in wins:
        for a in alps:
            o          = ridge_walk_forward(Xc, y, w, a, purge_cfg, min_train=sweep_start)["pred"]
            sp[(w, a)] = o
            m          = metrics(y[srows], o[srows])
            mz         = mincer_zarnowitz(y[srows], o[srows])
            sw.append({
                "window":   "expanding" if w is None else w,
                "alpha":    a,
                "RMSE":     m["RMSE"],
                "QLIKE":    m["QLIKE"],
                "R2":       m["R2"],
                "bias":     m["bias"],
                "MZ_slope": mz["slope"],
            })
    swt = pd.DataFrame(sw)
    print(swt.pivot(index="window", columns="alpha", values="RMSE").round(4).to_string())
    print("\nMZ slope (closer to 1 = better calibrated):")
    print(swt.pivot(index="window", columns="alpha", values="MZ_slope").round(3).to_string())
    swt.to_csv(out / "window_alpha_sweep.csv", index=False)
    res["sweep"] = swt
    best = swt.loc[swt["RMSE"].idxmin()]
    print(f"\nBest in-sample (whole OOS) RMSE: window {best['window']}, alpha {best['alpha']}: {best['RMSE']:.4f} "
          f"(production setting {window}/{alpha}: {swt[(swt['window'] == window) & (swt['alpha'] == alpha)]['RMSE'].min():.4f})")

    split = np.searchsorted(dates.values, np.datetime64(SPLIT_DATE))
    early = srows[srows < split]
    late  = srows[srows >= split]
    if len(early) > 100 and len(late) > 100:
        er       = {k: math.sqrt(np.mean((y[early] - v[early]) ** 2)) for k, v in sp.items()}
        lr       = {k: math.sqrt(np.mean((y[late]  - v[late])  ** 2)) for k, v in sp.items()}
        chosen   = min(er, key=er.get)
        oracle   = min(lr, key=lr.get)
        prod_key = (window, alpha) if (window, alpha) in lr else None
        print(f"\nHonest selection: parameters chosen on {dates[early[0]]:%Y-%m-%d}..{dates[early[-1]]:%Y-%m-%d} -> window {chosen[0]}, alpha {chosen[1]} "
              f"| late-period RMSE ({dates[late[0]]:%Y-%m-%d}..): chosen {lr[chosen]:.4f}"
              + (f" | production {lr[prod_key]:.4f}" if prod_key else "") + f" | late oracle {lr[oracle]:.4f} (window {oracle[0]}, alpha {oracle[1]})")
        if prod_key and lr[prod_key] / lr[chosen] - 1 > 0.01:
            FINDINGS.append(f"Selecting on the early period (window {chosen[0]}, alpha {chosen[1]}) beats the production setting by "
                            f"{lr[prod_key] / lr[chosen] - 1:.1%} on the late period: tune window/alpha.")
        res["selection"] = {"chosen": chosen, "late_chosen": lr[chosen], "late_prod": lr.get(prod_key), "late_oracle": lr[oracle]}
    wy = {}
    for w in wins:
        o = sp[(w, alpha)] if (w, alpha) in sp else None
        if o is not None:
            s_ = pd.DataFrame({"year": dates[srows].year, "se": (y[srows] - o[srows]) ** 2}).groupby("year")["se"].mean() ** 0.5
            wy["expanding" if w is None else w] = s_
    wyt = pd.DataFrame(wy)
    print(f"\nRMSE by year and window (alpha {alpha}):")
    print(wyt.round(4).to_string())
    wyt.to_csv(out / "window_by_year.csv")
    res["window_year"] = wyt




    # ---- B5 residual screen ----------------------------------------------------------------------------------------
    print("\nB5. Residual screen: which columns of the feature table still correlate with the production residuals?")
    rs = pd.DataFrame({"session_date": pd.to_datetime(pred["session_date"]), "res": pred["y_true"] - pred["y_pred_ridge"]})
    rp_df = raw.to_pandas()
    rp_df[rp.DATE_COL] = pd.to_datetime(rp_df[rp.DATE_COL])
    m = rs.merge(rp_df, left_on="session_date", right_on=rp.DATE_COL, how="left")
    skip = {"session_date", "res", rp.DATE_COL, rp.TARGET_COL, rp.VALID_COL, "start_time", "end_time"}
    scr = []
    for c in m.columns:
        if c in skip or not pd.api.types.is_numeric_dtype(m[c]):
            continue
        v = m[[c, "res"]].dropna()
        if len(v) < 500 or v[c].std() == 0:
            continue
        Xr = np.column_stack([np.ones(len(v)), (v[c] - v[c].mean()) / v[c].std()])
        b, se_, _ = ols_hac(Xr, v["res"].to_numpy(), lags=5)
        scr.append({"column": c, "corr": float(np.corrcoef(v[c], v["res"])[0, 1]), "t_HAC": float(b[1] / se_[1]), "n": len(v),
                    "in_model": c in core})
    sct = pd.DataFrame(scr).assign(abs_t=lambda x: x["t_HAC"].abs()).sort_values("abs_t", ascending=False)
    print(f"{len(sct)} columns tested; threshold |t| > {SCREEN_T} (multiple-testing aware). Top 15:")
    print(sct.head(15).drop(columns="abs_t").round(4).to_string(index=False))
    sct.to_csv(out / "residual_screen.csv", index=False)
    hits = sct[(sct["abs_t"] > SCREEN_T) & (~sct["in_model"])]
    flag("residual screen", "WARN" if len(hits) else "PASS",
         f"{len(hits)} out-of-model columns with |t| > {SCREEN_T}: {hits['column'].head(8).tolist()}" if len(hits) else "no column explains the residual")
    if len(hits):
        FINDINGS.append(f"Columns still related to the residual (candidates for the tree stage or the ridge): {hits['column'].head(8).tolist()}.")
    res["screen"] = sct
    print(f"\n[Part B finished in {time.time() - t0:.0f}s]")
    return res






# ============================================================================= PLOTS =============================================================================



def make_plots(resA: dict, resB: Optional[dict], pred: pd.DataFrame, coef: pd.DataFrame, out: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    pdir = out / "plots"
    pdir.mkdir(exist_ok=True)
    d = pred.sort_values("session_date")
    dates = d["session_date"]
    y, p, yl = d["y_true"].to_numpy(), d["y_pred_ridge"].to_numpy(), d["y_last_known"].to_numpy()
    e = y - p

    fig, ax = plt.subplots(2, 2, figsize=(15, 9))
    ax[0, 0].plot(dates.iloc[-750:], y[-750:], lw=.8, label="y_true"); ax[0, 0].plot(dates.iloc[-750:], p[-750:], lw=.8, label="ridge")
    ax[0, 0].set_title("Last 750 sessions"); ax[0, 0].legend()
    cum = pd.DataFrame({"d": dates, "ridge": np.cumsum(e ** 2), "persistence": np.cumsum((y - yl) ** 2),
                        "mean22": np.cumsum(((y - pd.Series(y).shift(1).rolling(22).mean().to_numpy()) ** 2))})
    for c in ("ridge", "persistence", "mean22"):
        ax[0, 1].plot(cum["d"], cum[c], label=c)
    ax[0, 1].set_title("Cumulative squared error"); ax[0, 1].legend()
    dec = resA["deciles"]
    ax[1, 0].plot(dec["mean_pred"], dec["mean_actual"], "o-"); lo, hi = dec["mean_pred"].min(), dec["mean_pred"].max()
    ax[1, 0].plot([lo, hi], [lo, hi], "k--", lw=.8); ax[1, 0].set_title("Calibration by forecast decile")
    ax[1, 1].hist(e, bins=60, density=True, alpha=.7); xs = np.linspace(e.min(), e.max(), 200)
    ax[1, 1].plot(xs, stats.norm.pdf(xs, e.mean(), e.std()), "k--"); ax[1, 1].set_title("Residuals vs normal")
    fig.tight_layout(); fig.savefig(pdir / "01_overview.png", dpi=130); plt.close(fig)

    roll = resA["roll"]
    fig, ax = plt.subplots(2, 2, figsize=(15, 8))
    ax[0, 0].plot(roll["date"], roll["rmse_r"], label="ridge"); ax[0, 0].plot(roll["date"], roll["rmse_p"], label="persistence")
    ax[0, 0].set_title(f"Rolling {ROLL}-session RMSE"); ax[0, 0].legend()
    ax[0, 1].plot(roll["date"], roll["skill"]); ax[0, 1].axhline(0, c="k", lw=.8); ax[0, 1].set_title("Rolling MSE skill vs persistence")
    ax[1, 0].bar(range(1, 23), resA["acf"]); ax[1, 0].axhline(1.96 / math.sqrt(len(e)), ls="--", c="r"); ax[1, 0].axhline(-1.96 / math.sqrt(len(e)), ls="--", c="r")
    ax[1, 0].set_title("Residual ACF (lags 1-22)")
    ax[1, 1].plot(roll["date"], roll["bias"]); ax[1, 1].axhline(0, c="k", lw=.8); ax[1, 1].set_title("Rolling mean residual (bias drift)")
    fig.tight_layout(); fig.savefig(pdir / "02_stability.png", dpi=130); plt.close(fig)

    cols = [c for c in coef.columns if c not in ("session_date", "fold_id", "intercept")]
    cf = coef.sort_values("session_date")
    k = int(math.ceil(len(cols) / 3))
    fig, ax = plt.subplots(k, 3, figsize=(15, 2.6 * k), sharex=True)
    for a_, c in zip(ax.ravel(), cols):
        a_.plot(cf["session_date"], cf[c], lw=.7); a_.axhline(0, c="k", lw=.5); a_.set_title(c, fontsize=9)
    fig.tight_layout(); fig.savefig(pdir / "03_coefficients.png", dpi=130); plt.close(fig)

    if resB:
        imp = resB["importance"].sort_values("perm_dRMSE")
        fig, ax = plt.subplots(1, 3, figsize=(16, 5))
        ax[0].barh(imp.index, imp["perm_dRMSE"], xerr=imp["perm_sd"]); ax[0].set_title("Permutation importance (dRMSE)")
        ax[1].barh(imp.index, imp["var_share_of_forecast"]); ax[1].set_title("Share of forecast variance")
        ax[2].barh(imp.index, imp["VIF"]); ax[2].axvline(10, c="r", ls="--"); ax[2].set_title("VIF")
        fig.tight_layout(); fig.savefig(pdir / "04_importance.png", dpi=130); plt.close(fig)

        sw = resB["sweep"].pivot(index="window", columns="alpha", values="RMSE")
        fig, ax = plt.subplots(1, 2, figsize=(15, 5))
        im = ax[0].imshow(sw.values, aspect="auto", cmap="viridis_r"); ax[0].set_xticks(range(sw.shape[1])); ax[0].set_xticklabels(sw.columns)
        ax[0].set_yticks(range(sw.shape[0])); ax[0].set_yticklabels(sw.index); ax[0].set_title("RMSE: window x alpha"); fig.colorbar(im, ax=ax[0])
        for c in resB["window_year"].columns:
            ax[1].plot(resB["window_year"].index, resB["window_year"][c], "o-", label=str(c))
        ax[1].legend(title="window"); ax[1].set_title("RMSE by year")
        fig.tight_layout(); fig.savefig(pdir / "05_window_alpha.png", dpi=130); plt.close(fig)

        fig, ax = plt.subplots(1, 3, figsize=(16, 4.5))
        ks = sorted(resB["r2_shift"]); ax[0].bar([str(x) for x in ks], [resB["r2_shift"][x] for x in ks]); ax[0].set_title("R2 by target shift k (placebo)")
        ax[1].plot(resB["purge"]["purge"], resB["purge"]["RMSE"], "o-"); ax[1].set_title("RMSE vs purge")
        ax[2].plot(resB["persistence"].index, resB["persistence"].values, lw=.7); ax[2].set_title("Effective persistence (sum of har_* raw coefficients)")
        fig.tight_layout(); fig.savefig(pdir / "06_leakage_and_persistence.png", dpi=130); plt.close(fig)
    print(f"Plots saved in {pdir}")





# ============================================================================= MAIN =============================================================================



def scorecard(out: Path) -> None:
    banner("SCORECARD")
    sc = pd.DataFrame(SCORE)
    print(sc.to_string(index=False))
    sc.to_csv(out / "scorecard.csv", index=False)
    n_fail, n_warn = (sc["status"] == "FAIL").sum(), (sc["status"] == "WARN").sum()
    print(f"\n{(sc['status'] == 'PASS').sum()} PASS | {n_warn} WARN | {n_fail} FAIL")
    if n_fail:
        print("FAIL on a leakage/integrity check: do not trust the performance numbers until it is explained.")
    banner("FINDINGS (rule-based, to guide the next experiments)")
    for i, f in enumerate(FINDINGS, 1):
        print(f"{i}. {f}")
    (out / "findings.txt").write_text("\n".join(FINDINGS))


def main() -> None:
    global QUICK, MAKE_PLOTS, RUN_PART_B
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", default=str(RUN_DIR))
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--no-plots", action="store_true")
    ap.add_argument("--skip-part-b", action="store_true")
    a = ap.parse_args()
    QUICK, MAKE_PLOTS, RUN_PART_B = a.quick or QUICK, MAKE_PLOTS and not a.no_plots, RUN_PART_B and not a.skip_part_b

    run = Path(a.run_dir)
    out = run / "eval_deep"
    out.mkdir(parents=True, exist_ok=True)
    pred = pd.read_csv(run / "ridge_predictions.csv", parse_dates=["session_date"] + [c for c in ("train_start", "train_end")])
    coef = pd.read_csv(run / "ridge_coefficients.csv", parse_dates=["session_date"])
    cfg = json.loads((run / "run_config.json").read_text()) if (run / "run_config.json").exists() else {}

    resA = part_a(pred, coef, cfg, out)
    resB = part_b(pred, cfg, resA, out) if RUN_PART_B else None
    if MAKE_PLOTS:
        make_plots(resA, resB, pred, coef, out)
    scorecard(out)
    print(f"\nAll tables, plots and the scorecard are in {out.resolve()}")


if __name__ == "__main__":
    main()