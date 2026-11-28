


# validate_features.py
"""
Health check for the monthly daily-feature files (features_1d).

    python3 validate_features.py                      # uses FEATURES_DIR below
    python3 validate_features.py /path/to/features_1d

Prints a PASS / WARN / FAIL line per check, the full column list, per-column health, target/leakage
checks, collinearity, and sample records. Exit code is 1 if any check FAILs.
"""
import hashlib
import json
import re
import sys
from pathlib import Path

import numpy as np
import polars as pl


# ==== CONFIG ====

FEATURES_DIR = Path("/Users/alireza/Documents/data/eur/processed/02_resampled_bars/features_1d")
FILE_PATTERN = "EURUSD_features_1d_*.parquet"
KEY_COLUMN   = "session_date"

# None = auto-detect (columns whose name starts with "target", plus the "target" group in the groups json).
TARGET_COLUMNS: list[str] | None = None

# None = use the engineered columns from the groups json (all numeric non-key, non-target columns if there is no json).
# Set this to your model's whitelist (feature_cols) to check exactly what the model will see.
FEATURE_COLUMNS: list[str] | None = None

# Hard value rules you know to be true: {"column": (min or None, max or None)}
RANGE_RULES: dict[str, tuple[float | None, float | None]] = {
    # "tick_count": (0, None),
}

# Thresholds
MIN_ROWS_PER_MONTH = 15
MAX_ROWS_PER_MONTH = 25
MAX_GAP_DAYS       = 5        # calendar days between consecutive sessions (a weekend is 3)
STALE_RUN_LENGTH   = 5        # identical consecutive values in a continuous column
OUTLIER_ROBUST_Z   = 10.0
HIGH_CORRELATION   = 0.98
LOW_CARDINALITY    = 12       # columns with <= this many distinct values are listed with their value counts
N_SAMPLE_ROWS_TAIL = 2

NUMERIC_TYPES = (pl.Int8, pl.Int16, pl.Int32, pl.Int64, pl.UInt8, pl.UInt16, pl.UInt32, pl.UInt64,
                 pl.Float32, pl.Float64, pl.Boolean)
FLOAT_TYPES = (pl.Float32, pl.Float64)

RESULTS: list[tuple[str, str, str]] = []


# ==== HELPERS ====

def record(status: str, check: str, detail: str = "") -> None:
    RESULTS.append((status, check, detail))
    print(f"[{status:<4}] {check}" + (f"  |  {detail}" if detail else ""))


def header(title: str) -> None:
    print(f"\n{'=' * 100}\n {title}\n{'=' * 100}")


def short_list(items: list, limit: int = 8) -> str:
    shown = ", ".join(str(item) for item in items[:limit])
    return shown + (f", ... (+{len(items) - limit} more)" if len(items) > limit else "")


def null_pattern(is_null: np.ndarray) -> tuple[int, int, int]:
    """(leading, interior, trailing) null counts. Leading = warm-up, trailing = e.g. the shifted target."""
    valid_positions = np.flatnonzero(~is_null)
    if valid_positions.size == 0:
        return len(is_null), 0, 0
    first, last = int(valid_positions[0]), int(valid_positions[-1])
    return first, int(is_null[first:last + 1].sum()), len(is_null) - 1 - last


def longest_equal_run(values: np.ndarray) -> tuple[int, int]:
    """(length, end index) of the longest run of identical consecutive finite values."""
    best_length, best_end, current = 1, 0, 1
    for i in range(1, len(values)):
        if np.isfinite(values[i]) and np.isfinite(values[i - 1]) and values[i] == values[i - 1]:
            current += 1
            if current > best_length:
                best_length, best_end = current, i
        else:
            current = 1
    return best_length, best_end


def robust_outliers(values: np.ndarray) -> tuple[int, int]:
    """(count of |robust z| > threshold, index of the most extreme value). Robust z uses median and MAD."""
    finite = np.isfinite(values)
    if finite.sum() < 30:
        return 0, -1
    median = np.median(values[finite])
    mad = np.median(np.abs(values[finite] - median))
    if mad == 0:
        return 0, -1
    robust_z = np.where(finite, np.abs(values - median) / (1.4826 * mad), 0.0)
    return int((robust_z > OUTLIER_ROBUST_Z).sum()), int(np.argmax(robust_z))


def pearson(a: np.ndarray, b: np.ndarray) -> float:
    both = np.isfinite(a) & np.isfinite(b)
    if both.sum() < 30 or a[both].std() == 0 or b[both].std() == 0:
        return float("nan")
    return float(np.corrcoef(a[both], b[both])[0, 1])


def format_value(value) -> str:
    if value is None:
        return "null"
    if isinstance(value, float):
        return "NaN" if np.isnan(value) else f"{value:.6g}"
    return str(value)


# ==== 1. FILES AND SCHEMA ====

def load_all(features_dir: Path) -> pl.DataFrame:
    header("1. FILES AND SCHEMA")
    files = sorted(features_dir.glob(FILE_PATTERN))
    if not files:
        record("FAIL", "monthly files found", f"none matching {FILE_PATTERN} in {features_dir}")
        sys.exit(1)
    record("PASS", "monthly files found", f"{len(files)} files in {features_dir}")

    # file name -> (year, month)
    name_pattern = re.compile(r"_(\d{4})-(\d{2})\.parquet$")
    file_months = []
    for file in files:
        match = name_pattern.search(file.name)
        if not match:
            record("FAIL", "file name pattern", f"{file.name} does not end with _YYYY-MM.parquet")
            sys.exit(1)
        file_months.append((int(match.group(1)), int(match.group(2))))

    # continuity of months between the first and the last file
    first_year, first_month = file_months[0]
    last_year, last_month = file_months[-1]
    expected = [(first_year + (first_month - 1 + k) // 12, (first_month - 1 + k) % 12 + 1)
                for k in range((last_year - first_year) * 12 + (last_month - first_month) + 1)]
    missing_months = [f"{y}-{m:02d}" for (y, m) in expected if (y, m) not in set(file_months)]
    if missing_months:
        record("WARN", "no missing months between first and last file", f"missing: {short_list(missing_months)}")
    else:
        record("PASS", "no missing months between first and last file",
               f"{expected[0][0]}-{expected[0][1]:02d} -> {expected[-1][0]}-{expected[-1][1]:02d}")

    frames = [pl.read_parquet(file) for file in files]

    # identical schema (names, order, dtypes) in every file
    reference_schema = list(frames[0].schema.items())
    different = [f.name for f, frame in zip(files, frames) if list(frame.schema.items()) != reference_schema]
    if different:
        record("FAIL", "identical schema in every monthly file", f"differs from the first file: {short_list(different)}")
        df = pl.concat(frames, how="diagonal_relaxed")
    else:
        record("PASS", "identical schema in every monthly file", f"{len(reference_schema)} columns")
        df = pl.concat(frames)

    # every file only holds rows of its own month
    wrong_month_files = []
    for file, frame, (year, month) in zip(files, frames, file_months):
        dates = frame[KEY_COLUMN].to_numpy().astype("datetime64[D]")
        months = dates.astype("datetime64[M]")
        if not (months == np.datetime64(f"{year}-{month:02d}")).all():
            wrong_month_files.append(file.name)
    if wrong_month_files:
        record("FAIL", "each file holds only its own month", short_list(wrong_month_files))
    else:
        record("PASS", "each file holds only its own month")

    return df


# ==== 2. TIME AXIS ====

def check_time_axis(df: pl.DataFrame) -> None:
    header("2. TIME AXIS (session_date)")
    key_dtype = df.schema[KEY_COLUMN]
    record("PASS" if key_dtype in (pl.Date, pl.Datetime) else "FAIL", f"{KEY_COLUMN} dtype", str(key_dtype))
    record("PASS" if df[KEY_COLUMN].null_count() == 0 else "FAIL", f"no nulls in {KEY_COLUMN}")

    dates = df[KEY_COLUMN].to_numpy().astype("datetime64[D]")
    steps = np.diff(dates).astype(int)
    n_duplicates = int((steps == 0).sum())
    n_backwards = int((steps < 0).sum())
    record("PASS" if n_duplicates == 0 else "FAIL", "no duplicate sessions", f"{n_duplicates} duplicates")
    record("PASS" if n_backwards == 0 else "FAIL", "sessions strictly ascending across files", f"{n_backwards} backward steps")
    record("INFO", "date range", f"{dates[0]} -> {dates[-1]}  ({len(dates):,} rows)")

    # gaps between consecutive sessions
    big_gaps = [(int(g), str(dates[i]), str(dates[i + 1])) for i, g in enumerate(steps) if g > MAX_GAP_DAYS]
    if big_gaps:
        worst = sorted(big_gaps, reverse=True)[:5]
        record("WARN", f"no gap larger than {MAX_GAP_DAYS} calendar days",
               f"{len(big_gaps)} gaps; largest: " + "; ".join(f"{g}d {a}->{b}" for g, a, b in worst))
    else:
        record("PASS", f"no gap larger than {MAX_GAP_DAYS} calendar days")

    # weekday distribution (1970-01-01 was a Thursday -> (days + 3) % 7 gives Monday = 0)
    weekdays = (dates.astype("int64") + 3) % 7
    counts = {name: int((weekdays == i).sum()) for i, name in enumerate(["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"])}
    weekend = counts["Sat"] + counts["Sun"]
    record("PASS" if weekend == 0 else "WARN", "no Saturday/Sunday session_date values", str(counts))

    # rows per month and per year
    month_keys = dates.astype("datetime64[M]")
    months, month_counts = np.unique(month_keys, return_counts=True)
    odd_months = [f"{m}: {c}" for m, c in zip(months, month_counts) if not MIN_ROWS_PER_MONTH <= c <= MAX_ROWS_PER_MONTH]
    # the first and last month may legitimately be partial
    odd_months = [x for x in odd_months if not (x.startswith(str(months[0])) or x.startswith(str(months[-1])))]
    record("PASS" if not odd_months else "WARN",
           f"rows per month within {MIN_ROWS_PER_MONTH}-{MAX_ROWS_PER_MONTH}", short_list(odd_months) if odd_months else "")

    years, year_counts = np.unique(dates.astype("datetime64[Y]"), return_counts=True)
    print("       rows per year: " + ", ".join(f"{y}:{c}" for y, c in zip(years, year_counts)))


# ==== 3. COLUMN INVENTORY ====

def load_groups(features_dir: Path) -> dict[str, list[str]]:
    groups_files = sorted(features_dir.glob("*feature_groups.json"))
    return json.loads(groups_files[0].read_text()) if groups_files else {}


def inventory(df: pl.DataFrame, groups: dict[str, list[str]], target_columns: list[str], feature_columns: list[str]) -> None:
    header("3. COLUMN INVENTORY")
    group_of = {column: group for group, columns in groups.items() for column in columns}

    rows = {"#": [], "column": [], "dtype": [], "group": [], "role": []}
    for position, column in enumerate(df.columns):
        if column == KEY_COLUMN:
            role = "key"
        elif column in target_columns:
            role = "TARGET"
        elif column in feature_columns:
            role = "feature"
        else:
            role = "raw/other"
        rows["#"].append(position)
        rows["column"].append(column)
        rows["dtype"].append(str(df.schema[column]))
        rows["group"].append(group_of.get(column, "-"))
        rows["role"].append(role)
    print(pl.DataFrame(rows))

    record("INFO", "total columns", f"{df.width} (key 1, targets {len(target_columns)}, "
                                    f"features {len(feature_columns)}, other {df.width - 1 - len(target_columns) - len(feature_columns)})")

    print("\n  Copy-paste lists (engineered columns by step):")
    for group, columns in groups.items():
        present = [c for c in columns if c in df.columns]
        if present:
            print(f"  {group} = {present}")
    print(f"\n  target_columns  = {target_columns}")
    print(f"  feature_columns = {feature_columns}")


# ==== 4. PER-COLUMN HEALTH ====

def column_health(df: pl.DataFrame, arrays: dict[str, np.ndarray], target_columns: list[str]) -> None:
    header("4. PER-COLUMN HEALTH (nulls / NaN / inf / constants)")
    table = {"column": [], "lead_null": [], "inner_null": [], "trail_null": [], "nan": [], "+inf": [], "-inf": [],
             "n_unique": [], "min": [], "median": [], "max": []}

    interior, nan_cols, inf_cols, all_null, trailing, constant = [], [], [], [], [], []
    leading_nulls = {}

    for column in df.columns:
        if column == KEY_COLUMN:
            continue
        is_null = df[column].is_null().to_numpy()
        lead, inner, trail = null_pattern(is_null)
        leading_nulls[column] = lead

        n_nan = n_pos_inf = n_neg_inf = 0
        n_unique = df[column].n_unique()
        minimum = median = maximum = None
        if column in arrays:
            values = arrays[column]
            if df.schema[column] in FLOAT_TYPES:
                n_nan = int((np.isnan(values) & ~is_null).sum())
                n_pos_inf, n_neg_inf = int(np.isposinf(values).sum()), int(np.isneginf(values).sum())
            finite = values[np.isfinite(values)]
            if finite.size:
                minimum, median, maximum = (float(f"{x:.6g}") for x in (finite.min(), np.median(finite), finite.max()))

        table["column"].append(column)
        table["lead_null"].append(lead)
        table["inner_null"].append(inner)
        table["trail_null"].append(trail)
        table["nan"].append(n_nan)
        table["+inf"].append(n_pos_inf)
        table["-inf"].append(n_neg_inf)
        table["n_unique"].append(n_unique)
        table["min"].append(minimum)
        table["median"].append(median)
        table["max"].append(maximum)

        if lead == len(is_null):
            all_null.append(column)
        if inner:
            interior.append(f"{column}({inner})")
        if n_nan:
            nan_cols.append(f"{column}({n_nan})")
        if n_pos_inf or n_neg_inf:
            inf_cols.append(f"{column}({n_pos_inf + n_neg_inf})")
        if trail and column not in target_columns:
            trailing.append(f"{column}({trail})")
        if n_unique <= 2 and column in arrays and len(set(arrays[column][np.isfinite(arrays[column])])) <= 1:
            constant.append(column)

    print(pl.DataFrame(table))

    record("PASS" if not all_null else "FAIL", "no entirely-null column", short_list(all_null))
    record("PASS" if not interior else "FAIL", "no nulls AFTER the warm-up (interior nulls)", short_list(interior))
    record("PASS" if not nan_cols else "FAIL", "no NaN values (NaN is not null: usually 0/0)", short_list(nan_cols))
    record("PASS" if not inf_cols else "FAIL", "no +/-inf values (usually division by zero)", short_list(inf_cols))
    record("PASS" if not trailing else "WARN", "no trailing nulls except in target columns", short_list(trailing))
    record("PASS" if not constant else "WARN", "no constant column", short_list(constant))

    longest = sorted(leading_nulls.items(), key=lambda kv: kv[1], reverse=True)[:5]
    record("INFO", "longest warm-up (leading nulls)", ", ".join(f"{c}={n}" for c, n in longest))


# ==== 5. VALUE SANITY ====

def value_sanity(df: pl.DataFrame, arrays: dict[str, np.ndarray], analysis_columns: list[str]) -> None:
    header("5. VALUE SANITY")

    # exact duplicate columns
    seen: dict[str, str] = {}
    duplicates = []
    for column, values in arrays.items():
        digest = hashlib.md5(np.ascontiguousarray(values).tobytes()).hexdigest()
        if digest in seen:
            duplicates.append(f"{column} == {seen[digest]}")
        else:
            seen[digest] = column
    record("PASS" if not duplicates else "WARN", "no exact duplicate columns", short_list(duplicates))

    # stale / forward-filled data: long runs of identical values in continuous columns
    stale = []
    for column in analysis_columns:
        values = arrays[column]
        if len(np.unique(values[np.isfinite(values)])) > LOW_CARDINALITY:
            length, end = longest_equal_run(values)
            if length >= STALE_RUN_LENGTH:
                stale.append(f"{column}: {length} days ending {df[KEY_COLUMN][end]}")
    record("PASS" if not stale else "WARN", f"no run of {STALE_RUN_LENGTH}+ identical values in continuous features",
           short_list(stale))

    # extreme outliers (robust z-score): informational, heavy tails are normal for activity features
    outliers = []
    for column in analysis_columns:
        count, index = robust_outliers(arrays[column])
        if count:
            outliers.append((count, f"{column}({count}, max on {df[KEY_COLUMN][index]})"))
    outliers.sort(reverse=True)
    record("INFO", f"values with |robust z| > {OUTLIER_ROBUST_Z:g}",
           short_list([text for _, text in outliers], 8) if outliers else "none")

    # user-defined hard rules
    violations = []
    for column, (low, high) in RANGE_RULES.items():
        if column not in arrays:
            violations.append(f"{column}: column missing")
            continue
        values = arrays[column]
        finite = np.isfinite(values)
        bad = (low is not None and (values[finite] < low).sum()) + (high is not None and (values[finite] > high).sum())
        if bad:
            violations.append(f"{column}: {int(bad)} values outside [{low}, {high}]")
    if RANGE_RULES:
        record("PASS" if not violations else "FAIL", "RANGE_RULES", short_list(violations))

    # OHLC consistency (only if the columns exist)
    if {"open", "high", "low", "close"} <= set(arrays):
        o, h, l, c = (arrays[k] for k in ("open", "high", "low", "close"))
        ok = np.isfinite(o) & np.isfinite(h) & np.isfinite(l) & np.isfinite(c)
        bad = ok & ((h < np.maximum.reduce([o, c, l])) | (l > np.minimum.reduce([o, c, h])) | (np.minimum.reduce([o, h, l, c]) <= 0))
        record("PASS" if not bad.any() else "FAIL", "OHLC consistency (high>=max, low<=min, prices>0)", f"{int(bad.sum())} bad rows")

    # sin/cos pairs must lie on the unit circle
    names = set(arrays)
    for sin_name in sorted(n for n in names if n.endswith("_sin")):
        cos_name = sin_name[:-4] + "_cos"
        if cos_name in names:
            radius = arrays[sin_name] ** 2 + arrays[cos_name] ** 2
            bad = int((np.abs(radius[np.isfinite(radius)] - 1) > 1e-6).sum())
            record("PASS" if bad == 0 else "FAIL", f"{sin_name}^2 + {cos_name}^2 == 1", f"{bad} bad rows")

    # low-cardinality columns (calendar flags, dummies): show their values so they can be eyeballed
    print("\n  Low-cardinality columns (<= %d distinct values):" % LOW_CARDINALITY)
    shown = 0
    for column in df.columns:
        if column == KEY_COLUMN or column not in arrays:
            continue
        values = np.round(arrays[column][np.isfinite(arrays[column])], 9)     # round: sin/cos give 1e-16 noise
        distinct, counts = np.unique(values, return_counts=True)
        if 0 < len(distinct) <= LOW_CARDINALITY:
            print(f"    {column:<32} " + ", ".join(f"{format_value(float(v))}:{int(n)}" for v, n in zip(distinct, counts)))
            shown += 1
    if not shown:
        print("    none")


# ==== 6. TARGET AND LEAKAGE ====

def find_target_source(target: np.ndarray, candidates: dict[str, np.ndarray]) -> list[tuple[str, int, str]]:
    """Columns S (or log(S)) with target[t] == S[t + shift]; expected: shift >= 1 (the next session's value)."""
    n = len(target)
    matches = []
    for name, values in candidates.items():
        for shift in range(-3, 11):
            t_part = target[:n - shift] if shift >= 0 else target[-shift:]
            s_part = values[shift:] if shift >= 0 else values[:n + shift]
            both = np.isfinite(t_part) & np.isfinite(s_part)
            if both.sum() < 50 or np.ptp(t_part[both]) == 0:
                continue
            if np.allclose(t_part[both], s_part[both], rtol=1e-9, atol=1e-12):
                matches.append((name, shift, "identity"))
            positive = both & (s_part > 0)
            if positive.sum() >= 50 and np.allclose(t_part[positive], np.log(s_part[positive]), rtol=1e-9, atol=1e-12):
                matches.append((name, shift, "log"))
    return matches


def check_targets(df: pl.DataFrame, arrays: dict[str, np.ndarray], target_columns: list[str], analysis_columns: list[str]) -> None:
    header("6. TARGET AND LEAKAGE")
    if not target_columns:
        record("WARN", "target columns found", "none detected; set TARGET_COLUMNS in CONFIG")
        return

    for target_name in target_columns:
        target = arrays[target_name]
        is_null = df[target_name].is_null().to_numpy()
        lead, inner, trail = null_pattern(is_null)
        print(f"\n  --- {target_name} ---")
        finite = target[np.isfinite(target)]
        print(f"  rows with a value: {finite.size:,} | mean {finite.mean():.6g} | std {finite.std():.6g} | "
              f"min {finite.min():.6g} | max {finite.max():.6g}")

        record("PASS" if 1 <= trail <= 5 else "WARN", f"{target_name}: trailing nulls (shifted target)",
               f"{trail} trailing nulls; expected about the target horizon (1 for next-session)")
        record("PASS" if inner == 0 else "FAIL", f"{target_name}: no interior nulls", f"{inner}")

        # alignment: which column is this target a forward-shifted copy of, and by how many rows?
        candidates = {c: arrays[c] for c in arrays if c not in target_columns}
        matches = find_target_source(target, candidates)
        same_row = [m for m in matches if m[1] <= 0]
        forward = [m for m in matches if m[1] >= 1]
        if same_row:
            record("FAIL", f"{target_name}: no feature equals the target at the same row or earlier",
                   "LEAK/misalignment: " + short_list([f"{n} (shift {s}, {kind})" for n, s, kind in same_row]))
        else:
            record("PASS", f"{target_name}: no feature equals the target at the same row or earlier")
        if forward:
            record("PASS", f"{target_name}: aligned to a forward-shifted source",
                   short_list([f"{n} shifted -{s} ({kind})" for n, s, kind in forward], 4))
        else:
            record("INFO", f"{target_name}: source column not identified",
                   "not an exact (log of a) forward shift of any column; verify the definition by hand")

        # same-row correlation with the engineered features (very high values deserve a manual look)
        correlations = sorted(((pearson(arrays[c], target), c) for c in analysis_columns), key=lambda x: -abs(x[0]) if np.isfinite(x[0]) else 0)
        print("  top same-row correlations: " + ", ".join(f"{c}={r:+.3f}" for r, c in correlations[:8]))
        suspicious = [f"{c}={r:+.3f}" for r, c in correlations if np.isfinite(r) and abs(r) > 0.95]
        record("PASS" if not suspicious else "WARN", f"{target_name}: no feature with |corr| > 0.95 at the same row", short_list(suspicious))


# ==== 7. COLLINEARITY AND MODELING-READY ROWS ====

def collinearity(df: pl.DataFrame, arrays: dict[str, np.ndarray], analysis_columns: list[str], target_columns: list[str]) -> None:
    header("7. COLLINEARITY AND MODELING-READY ROWS")
    matrix = np.column_stack([arrays[c] for c in analysis_columns])
    complete = np.isfinite(matrix).all(axis=1)

    usable = complete.copy()
    for target_name in target_columns:
        usable &= np.isfinite(arrays[target_name])
    if usable.any():
        positions = np.flatnonzero(usable)
        record("INFO", "rows with every feature and every target present",
               f"{int(usable.sum()):,} of {len(usable):,} | {df[KEY_COLUMN][int(positions[0])]} -> {df[KEY_COLUMN][int(positions[-1])]}")
        gaps_inside = int(positions[-1] - positions[0] + 1 - positions.size)
        record("PASS" if gaps_inside == 0 else "WARN", "usable rows form one contiguous block", f"{gaps_inside} unusable rows inside")
    else:
        record("FAIL", "rows with every feature and every target present", "zero rows")

    sub = matrix[complete]
    keep = sub.std(axis=0) > 0
    kept_names = [c for c, k in zip(analysis_columns, keep) if k]
    if sub.shape[0] < 30 or len(kept_names) < 2:
        record("WARN", "collinearity", "not enough complete rows or columns")
        return
    corr = np.corrcoef(sub[:, keep], rowvar=False)
    upper = np.triu_indices_from(corr, k=1)
    pairs = sorted(((abs(corr[i, j]), kept_names[i], kept_names[j]) for i, j in zip(*upper)), reverse=True)
    n_high = sum(1 for r, _, _ in pairs if r >= HIGH_CORRELATION)
    print("  most correlated pairs: " + "; ".join(f"{a}~{b}={r:.3f}" for r, a, b in pairs[:8]))
    record("PASS" if n_high == 0 else "WARN", f"pairs with |corr| >= {HIGH_CORRELATION}",
           f"{n_high} near-duplicate pairs (Ridge copes with them, but coefficients on them are unstable)" if n_high else "")
    condition_number = float(np.linalg.cond(corr))
    record("INFO", "condition number of the feature correlation matrix", f"{condition_number:,.0f} "
           "(> ~1e3 means strong collinearity: expect noisy Ridge coefficients and a larger useful alpha)")


# ==== 8. SAMPLE RECORDS ====

def sample_records(df: pl.DataFrame, arrays: dict[str, np.ndarray], target_columns: list[str], analysis_columns: list[str]) -> None:
    header("8. SAMPLE RECORDS (rows shown as columns)")
    complete = np.ones(df.height, dtype=bool)
    for column in analysis_columns + target_columns:
        complete &= np.isfinite(arrays[column])
    first_usable = int(np.flatnonzero(complete)[0]) if complete.any() else 0

    positions = [0, first_usable, df.height // 2] + list(range(df.height - N_SAMPLE_ROWS_TAIL, df.height))
    positions = sorted(set(p for p in positions if 0 <= p < df.height))
    labels = {0: "first row (warm-up)", first_usable: "first usable row", df.height // 2: "middle"}

    table = {"column": df.columns}
    for position in positions:
        row = df.row(position)
        label = labels.get(position, "last rows" if position >= df.height - N_SAMPLE_ROWS_TAIL else "")
        table[f"{df[KEY_COLUMN][position]} {label}".strip()] = [format_value(v) for v in row]
    print(pl.DataFrame(table))


# ==== MAIN ====

def main() -> None:
    features_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else FEATURES_DIR
    pl.Config.set_tbl_rows(-1)
    pl.Config.set_tbl_cols(-1)
    pl.Config.set_tbl_width_chars(250)
    pl.Config.set_fmt_str_lengths(60)

    df = load_all(features_dir)
    check_time_axis(df)

    groups = load_groups(features_dir)
    if TARGET_COLUMNS is not None:
        target_columns = list(TARGET_COLUMNS)
    else:
        target_columns = sorted({c for c in df.columns if c.lower().startswith("target")} | set(groups.get("target", [])))
        target_columns = [c for c in target_columns if c in df.columns]

    arrays = {c: df[c].cast(pl.Float64).to_numpy() for c in df.columns
              if c != KEY_COLUMN and df.schema[c] in NUMERIC_TYPES}

    if FEATURE_COLUMNS is not None:
        feature_columns = list(FEATURE_COLUMNS)
    elif groups:
        engineered = [c for g, cols in groups.items() if g != "target" for c in cols]
        feature_columns = [c for c in engineered if c in arrays and c not in target_columns]
    else:
        feature_columns = [c for c in arrays if c not in target_columns]
    missing = [c for c in feature_columns if c not in arrays]
    assert not missing, f"Feature columns missing or non-numeric: {missing}"

    inventory(df, groups, target_columns, feature_columns)
    column_health(df, arrays, target_columns)
    value_sanity(df, arrays, feature_columns)
    check_targets(df, arrays, target_columns, feature_columns)
    collinearity(df, arrays, feature_columns, target_columns)
    sample_records(df, arrays, target_columns, feature_columns)

    header("SUMMARY")
    n_pass = sum(1 for s, _, _ in RESULTS if s == "PASS")
    n_warn = sum(1 for s, _, _ in RESULTS if s == "WARN")
    n_fail = sum(1 for s, _, _ in RESULTS if s == "FAIL")
    print(f"PASS {n_pass} | WARN {n_warn} | FAIL {n_fail}")
    for status, check, detail in RESULTS:
        if status in ("FAIL", "WARN"):
            print(f"  [{status}] {check}" + (f"  |  {detail}" if detail else ""))
    sys.exit(1 if n_fail else 0)


if __name__ == "__main__":
    main()