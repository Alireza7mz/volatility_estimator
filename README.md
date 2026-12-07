# Volatility Forecasting Module

## 1. Header & Executive Summary

This document presents a core research and engineering module within a broader systematic trading architecture I am developing: next-session realized volatility forecasting for EUR/USD. In systematic execution and risk control, volatility is not an abstract metric—it governs position sizing, risk budgets, stop placement, and regime awareness. Rather than fitting an opaque model to past market noise, this module is built to be measurable, reproducible, and strictly evaluated out-of-sample.

Evaluated across 3,191 out-of-sample sessions (2014–2026) under a rolling walk-forward protocol, a regularized linear backbone (Ridge) achieves ~12–14% lower squared error than a trailing 5-day average (Mean 5), improves QLIKE, maintains strong calibration, and runs in roughly 1.2 seconds across the full walk-forward. At the same time, error analysis shows where the model shines and where it falls short: it is reliable and well-calibrated across normal regimes, while roughly 48% of total squared error is concentrated in 313 flagged shock/regime-shift sessions (~9.8%), especially scheduled macro events and rapid regime transitions such as February–March 2020.

| Metric (Out-of-Sample, 2014–2026) | Ridge Backbone | 5-Day Mean (Mean 5) | Practical Takeaway |
| :--- | :---: | :---: | :--- |
| **RMSE (log scale)** | `0.236` | `0.251–0.254` | Lower typical log-scale miss |
| **Out-of-Sample $R^2$ (log scale)** | `0.60–0.61` | `0.55` | Explains substantially more variance than trailing averages |
| **QLIKE** | `0.107` (alt. `0.143` spec.) | `0.130` (alt. `0.159` spec.) | Better loss on variance ratios; penalizes under-prediction |
| **Median / Mean Abs. Error (%)** | `14.1%` / `17.6%` | `16.1%` / `19.8%` | Tighter typical percentage miss in real volatility units |
| **Diebold-Mariano $p$-value** | $p \approx 10^{-13}$ (MSE) | Baseline | Statistically strong outperformance over naive trailing mean |

## 2. System Role & Practical Value

In the broader trading system, this module sits between feature generation and downstream risk, sizing, and execution decisions—producing a volatility estimate that can both drive risk/sizing rules directly and serve as a state input for higher-level decision or regime logic. Here, the module has a focused role: turning historical market activity and volatility structure into a clean, calibrated next-session volatility estimate for downstream risk, sizing, and decision logic.

- **Position sizing:** Scales exposure inversely with forecast volatility (`target risk / vol_pred`) so daily risk stays aligned across changing market conditions.
- **Risk limits and stops:** Frames stop distances and daily loss bounds in volatility units, while highlighting why unbuffered stops are vulnerable on high-impact event days where spike under-forecasting occurs (~36–37% on flagged spikes).
- **Regime awareness:** Comparing forecast volatility against recent realized levels helps track post-shock normalization—during sharp volatility contractions ($\le -30\%$ daily drop, 292 sessions), Ridge cuts RMSE by 15.0% (MAE by 8.7%) relative to Mean 5 by adapting faster than a trailing window, whereas sudden upward spikes ($\ge +30\%$, 500 sessions) still lag ($-2.5\%$ RMSE).
- **Engineering portability:** Designed as a switchable, modular stage with clean inputs and outputs so it can be inspected, bypassed, or extended to other instruments once validated beyond EUR/USD.

Downstream decision testing and cost-adjusted evaluation remain separate layers beyond this estimation module.

## 3. Target Formulation

The model predicts next-session realized volatility in logarithmic form, with $\text{vol}_{t+1} = \text{RV}_{t+1}$ denoting realized volatility on the linear scale:

$$y_{t+1} = \log(\text{RV}_{t+1}), \qquad \widehat{\text{vol}}_{t+1} = \exp(\hat{y}_{t+1})$$

Percentage forecast deviation is evaluated on the linear volatility scale as:

$$\text{diff\_pct}_{t+1} = \frac{\widehat{\text{vol}}_{t+1} - \text{vol}_{t+1}}{\text{vol}_{t+1}} \times 100$$

### Why realized volatility rather than single-bar range

- **Distributional scale over single-bar extremes:** Realized volatility (RV) captures aggregated return dispersion across the session rather than a single High–Low span, providing a cleaner basis for volatility bands and risk sizing.
- **Lower sensitivity to single-tick wicks:** A wide price range can be driven by a brief spike or outlier wick, whereas realized volatility reflects sustained movement across intervals.

### Why train on $\log(\text{RV})$ and evaluate `diff_pct` on the linear scale

- **Reduced skewness and more symmetric distribution:** Raw volatility is heavily right-skewed with a long high-volatility tail; taking the log makes the distribution more symmetric and balanced for linear fitting.
- **Outlier compression in linear training:** Compressing large spikes in log space keeps the underlying ordering of data intact while preventing a few extreme shock sessions from pulling linear model weights too far away from normal market behavior.
- **Variance stabilization across regimes:** Log-scale differences behave in relative terms rather than expanding with raw volatility levels, keeping training and error behavior steadier across quiet and active days.
- **Guaranteed positivity:** Exponentiating predictions ($\exp(\hat{y}_{t+1}) > 0$) ensures strictly positive volatility forecasts without ad-hoc floor clipping.
- **Realistic error reporting on the linear scale:** Log differences compress large deviations, whereas downstream risk sizing and volatility bands operate on actual volatility levels. Mapping log errors $e = \hat{y} - y$ to $(\exp(e) - 1) \times 100$ and computing `diff_pct` against $\text{vol}_{t+1}$ keeps error metrics grounded in real-world impact (where dispersion/skewness can also make mean percentage error slightly positive even when log-space bias is near zero).

## 4. Architecture & Walk-Forward Validation

The codebase follows a modular, decoupled architecture separating configuration, data preparation, model training, orchestration, and evaluation across linear and tree-based workflows. Stage switches, deterministic seeds, and pre-fit integrity checks enforce strict guardrails on every fold—verifying finite feature values, consistent feature sets, and training timestamps strictly preceding each forecast origin.

### Why Ridge Is the Backbone (and Why Tree Tuning Was Deprioritized)

- **Signal-to-noise and collinearity:** Multi-horizon volatility and activity indicators are correlated, and each training fit uses a 500-session window. Regularized Ridge ($\alpha = 100$ on standardized features) provides stability, fast execution (~1.2s full walk-forward), and clean interpretability.
- **Diminishing returns from trees on current features:** A residual tree stage (LightGBM / XGBoost) trained on top of Ridge added only ~1.7% in squared error with weak statistical support (in-sample $R^2 \sim 0.17$ vs. out-of-sample `0.016`). This indicates a feature/information bottleneck (especially missing scheduled events), not a lack of nonlinear model capacity.

### Rolling Walk-Forward Protocol

- **Sample & window:** 3,191 out-of-sample forecasts spanning `2014-06-26` to `2026-10-29` (after the initial 500-session training warm-up), using a 500-session rolling window refit daily with 0-row purge (as session $d$ features predict session $d+1$, whose label is already realized when forecasting $d+1$).
- **Leakage controls:** Scaling/standardization is fit strictly inside each training window; residual models train only on out-of-sample Ridge residuals; leakage checks include future-row perturbation tests, shuffled-label placebos, positive leak controls, and exact reproducibility (~`1e-16`), with one open next-row placebo WARN flagged for full-sample re-verification.

## 5. Feature Engineering

All predictor features are constructed on an ex-ante basis from information available at the end of session $d$ to forecast session $d+1$ (with target weekday known from the calendar). Any label-derived column is blocked from feature inputs.

| Feature Family | Core Concepts Covered | Observed Role & Engineering Notes |
| :--- | :--- | :--- |
| **Horizon Volatility & Multi-Scale** | Daily, weekly, monthly, quarterly horizons (`har_d`, `har_w`, `har_m`, `har_q`), EWMA, jump share, downside share, vol-of-vol | Primary driver of baseline persistence and multi-scale memory over simple trailing averages |
| **Activity** | Multi-horizon log activity (`1d`, `5d`, `22d`), ticks per unit volatility, session/intraday share | Captures market participation behind a given volatility level; meaningful contributor in ablations |
| **Liquidity** | Relative spread, depth, quote churn, short/medium gap measures | Mixed/noisy so far in preliminary checks; candidate for pruning or refinement |
| **Calendar & Week Dynamics** | Target weekday and week-boundary dynamics (`is_first_friday_of_month`, prior-week/Friday context) | Captures structural start/end-of-week behavior (e.g., Monday/Friday vs. Mean 5) |

All features are strictly ex-ante as of the session $d$ close, with lower-performing or noisy groups kept modular for iterative pruning and feature expansion.

![Permutation importance, share of forecast variance, and VIF across features](04_importance.png)

## 6. Benchmarks & Quantitative Evaluation

Ridge is evaluated out-of-sample against standard trailing benchmarks—Persistence (yesterday's volatility), Mean 5 (prior 5 sessions, 3,186 valid rows), and Mean 22 (prior 22 sessions, 3,169 valid rows)—on shared forecast data.

| Model / Benchmark | Log $R^2$ | Log RMSE | MAE% | Median Abs. Error% | Squared-Error Gain vs. Ridge |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Persistence** | `~0.385` | `~0.294` | `22.6%` | `16.8%` | Ridge reduces MSE by ~35% ($p < 10^{-12}$) |
| **Mean 22** | `~0.483` | `~0.269` | `21.3%` | `17.5%` | Ridge reduces MSE by ~24% ($p < 10^{-12}$) |
| **Mean 5** | `~0.550` | `0.251–0.254` | `19.8%` | `16.1%` | Ridge reduces MSE by ~12–14% ($p \approx 10^{-13}$) |
| **Ridge Backbone** | `0.60–0.61` | `0.236` | `17.6%` | `14.1%` | Best overall accuracy, calibration, and loss |

- **Calibration & non-redundancy:** Mincer–Zarnowitz slope is ~`1.009` with near-zero bias across forecast quintiles and rank correlation `~0.78`. Blending Ridge `75/25` with Mean 5 barely moves RMSE (`0.2353` vs. `0.2360`), showing Ridge already subsumes Mean 5's information.
- **Consistency over time:** Ridge beats Mean 5 in 12 of 13 calendar years and roughly 90% of rolling 250-session windows (median gain ~14%, range `-12%` to `+27%`), with lower absolute percentage error on ~56.1% of all sessions and ~71.9% of flagged shift sessions.

![Last 750 sessions, cumulative squared error, calibration by forecast decile, and residuals vs normal](01_overview.png)

## 7. Error Anatomy & Limitations

Being explicit about where the model fails is essential both for safe engineering and for credible collaboration. While Ridge performs reliably in normal conditions (~`15.1%` MAE% on non-shift sessions, with ~`65.3%` of all sessions inside `±20%` and ~`69.4%` inside `±22%`), errors are heavily concentrated in specific regimes.

![Share of sessions in each absolute-deviation error band](error_histogram_bands.png)

| Error / Regime Slice | Share / Count | Key Empirical Finding |
| :--- | :---: | :--- |
| **Flagged shock/shift sessions** (`>±40%` vs. prior 5d mean) | `313` sessions (`9.8%`) | Account for ~48% of total squared error (`40.5%` MAE% vs. `46.4%` for Mean 5) |
| **Worst 5% of sessions** | `~160` sessions (`5.0%`) | Account for ~40% of total squared error |
| **Spike vs. drop asymmetry** | `265` spikes / `48` drops | Left-skewed errors (`skew ~ -0.90`); spikes under-forecast by `~36–37%` on average |
| **Feb–Mar 2020 regime shift** | Crisis transition | Ridge trailed Mean 5 (e.g., March 2020 RMSE `0.385` vs. `0.300`) due to slow 500-day adaptation |
| **First-Friday-of-month targets** | `146` sessions | Higher RMSE (`0.307` vs. `0.244` on other Fridays) and negative bias (`-0.12`), consistent with NFP |

- **Unannounced / scheduled shocks:** Extreme misses—such as major elections, referendums, central-bank announcements, macro releases, or holiday-eve liquidity shifts—hit both Ridge and trailing averages hard when no event calendar is present.
- **Residual autocorrelation:** Mild positive autocorrelation remains at lags 2 (`-0.089`) and 3 (`-0.061`), indicating small untapped serial dynamics in errors.

## 8. Roadmap v2 & Repository Guide

Rather than overcomplicating the learner on existing inputs, Version 2 focuses on high-leverage information, stronger baselines, and real decision testing:

1. **Ex-ante event calendar:** Add scheduled macro/event indicators (FOMC, ECB, US employment/NFP, CPI, elections, holiday eves, first-Friday dynamics) and interaction terms with recent volatility; evaluate reduction in spike under-forecasting and shock MSE.
2. **Fairer benchmarks:** Compare directly against HAR, log-HAR, and EWMA on identical samples and windows (DM $p < 0.05$ target).
3. **Regime & window adaptation:** Test expanding or recency-weighted windows (selected strictly pre-2021) to improve rapid regime transitions like 2020 without hurting calm periods.
4. **Residual & pipeline hygiene:** Test shifted lagged forecast errors, prune noise-level/contaminated features, resolve the open placebo warning on full data, and evaluate volatility-targeted sizing and stop rules net of trading costs.

### Repository Navigation (To Complete Before Sharing)

- **Repository URL:** `github.com/Alireza7mz/volatility_estimator`
- **Core modules:** Configuration, linear data prep & Ridge training/evaluation, optional residual tree prep/training/diagnostics, and pipeline runner (`main_pipeline`).
- **Artifacts:** Out-of-sample prediction CSVs, real-scale comparison outputs, coefficients/diagnostics, and evaluation summaries.