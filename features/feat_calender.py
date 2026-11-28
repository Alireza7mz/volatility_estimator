


# Data processing and numerical computations
import numpy as np
import polars as pl
import math
from collections import Counter







# ======================================================================================= weekday_dummies





DOW_NAMES = {
    1: "dow_mon",
    2: "dow_tue",
    3: "dow_wed",
    4: "dow_thu",
}  # Friday = baseline


def add_weekday_dummies(df: pl.DataFrame) -> pl.DataFrame:
    """
    Dummies for the weekday of the TARGET session (the session after row d).
    Computed from the calendar (Mon..Thu -> next weekday, Fri -> Mon), so it needs no
    next-row lookup and is known in advance. Holidays are ignored (tiny error).
    session_date weekdays are 1=Mon .. 5=Fri (Polars ISO numbering).
    """
    # target_dow is the weekday of the next session (Fri -> Mon)
    df = df.with_columns(
        ((pl.col("session_date").dt.weekday() % 5) + 1).alias("target_dow")
    )
    
    # Create one dummy per weekday, Friday is omitted as the baseline
    dummy_columns = [
        (pl.col("target_dow") == k).cast(pl.Float64).alias(name)
        for k, name in DOW_NAMES.items()
    ]
    
    return df.with_columns(*dummy_columns)







def weekday_diagnostic(df: pl.DataFrame, target_col: str, base_cols: list[str]) -> None:
    """
    Does the target weekday explain anything left over after the baseline linear model?
    Fits OLS of the target on base_cols over the full sample (diagnostic only, not the model),
    then prints the mean residual per target weekday with a standard error, and the F-test
    of the four dummies. Same-weekday observations are 5 sessions apart, so the per-group
    standard error is a reasonable approximation.
    """
    cols = [target_col, *base_cols]
    
    # ---- Prepare data ----
    d = (
        add_weekday_dummies(df)
        .drop_nulls(cols)
        .filter(pl.all_horizontal(pl.col(cols).is_finite()))
    )
    
    y = d[target_col].to_numpy()
    X = np.column_stack([np.ones(len(d)), d.select(base_cols).to_numpy()])

    # ---- Baseline OLS ----
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    res = y - X @ beta
    dow = d["target_dow"].to_numpy()
    
    print(f"n = {len(d)} | residual sd = {res.std():.4f} | baseline R2 = {1 - res.var() / y.var():.4f}")

    # ---- Per-weekday residuals ----
    dow_labels = {1: "Mon", 2: "Tue", 3: "Wed", 4: "Thu", 5: "Fri"}
    
    for k, name in dow_labels.items():
        r = res[dow == k]
        se = r.std(ddof=1) / np.sqrt(len(r))
        t_stat = r.mean() / se
        print(f"  {name}: mean residual {r.mean():+.4f} (se {se:.4f}, t = {t_stat:+.1f}, n={len(r)})")

    # ---- F-test for incremental explanatory power of weekday dummies ----
    D = np.column_stack([(dow == k).astype(float) for k in DOW_NAMES])
    X2 = np.column_stack([X, D])
    
    b2, *_ = np.linalg.lstsq(X2, y, rcond=None)
    res2 = y - X2 @ b2
    
    rss1 = (res ** 2).sum()
    rss2 = (res2 ** 2).sum()
    n = len(y)
    k2 = X2.shape[1]
    
    F = ((rss1 - rss2) / 4) / (rss2 / (n - k2))
    incremental_r2 = (rss1 - rss2) / ((y - y.mean()) ** 2).sum()
    
    print(f"  incremental R2 from the 4 dummies = {incremental_r2:.4f} | F(4, {n - k2}) = {F:.2f}  (5% critical value about 2.4)")







# ======================================================================================= Session Shares



def add_session_shares(
    df: pl.DataFrame,
    eps: float = 1e-12,
) -> pl.DataFrame:
    total_rv = (
        pl.col("rv_asia")
        + pl.col("rv_london")
        + pl.col("rv_ny")
    )
    denom = pl.max_horizontal(total_rv, pl.lit(eps))

    return df.with_columns(
        (pl.col("rv_asia") / denom).alias("rv_share_asia"),
        (pl.col("rv_london") / denom).alias("rv_share_london"),
        (pl.col("rv_ny") / denom).alias("rv_share_ny"),
    )



# =======================================================================================