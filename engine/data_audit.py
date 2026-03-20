import numpy as np
import pandas as pd
from scipy import stats


def compute_column_profile(df, col):
    series = df[col]
    profile = {
        "name": col,
        "dtype": str(series.dtype),
        "missing_count": int(series.isnull().sum()),
        "missing_pct": round(series.isnull().mean() * 100, 2),
        "unique_count": int(series.nunique()),
        "unique_pct": round(series.nunique() / len(df) * 100, 2),
    }

    if pd.api.types.is_numeric_dtype(series):
        clean = series.dropna()
        profile.update({
            "mean": round(float(clean.mean()), 4),
            "median": round(float(clean.median()), 4),
            "std": round(float(clean.std()), 4),
            "min": float(clean.min()),
            "max": float(clean.max()),
            "skewness": round(float(clean.skew()), 4),
            "kurtosis": round(float(clean.kurtosis()), 4),
            "zeros_pct": round((clean == 0).mean() * 100, 2),
        })
    else:
        vc = series.value_counts()
        profile.update({
            "top_value": str(vc.index[0]) if len(vc) > 0 else None,
            "top_freq": int(vc.iloc[0]) if len(vc) > 0 else 0,
            "top_freq_pct": round(vc.iloc[0] / len(df) * 100, 2) if len(vc) > 0 else 0,
        })

    return profile


def classify_ml_role(col_name, series, n_rows):
    col_lower = col_name.lower().replace(" ", "_")
    id_hints = ["id", "index", "key", "uuid", "guid", "code", "number"]

    if any(col_lower.endswith(h) or col_lower.startswith(h) for h in id_hints):
        if series.nunique() > n_rows * 0.9:
            return "ID"

    if series.nunique() == 1:
        return "Drop (zero variance)"

    if series.isnull().mean() > 0.8:
        return "Drop (>80% missing)"

    return "Feature"


def compute_quality_score(profile, n_rows):
    completeness = 100 - profile["missing_pct"]
    uniqueness = min(100, profile["unique_pct"] * 2) if profile["unique_count"] > 1 else 50
    consistency = 100

    if profile["dtype"].startswith("float") or profile["dtype"].startswith("int"):
        if abs(profile.get("skewness", 0)) > 3:
            consistency -= 15
        if profile.get("zeros_pct", 0) > 50:
            consistency -= 10

    accuracy = 100
    if profile["missing_pct"] > 30:
        accuracy -= 20
    if profile["unique_count"] == 1:
        accuracy -= 30

    return {
        "completeness": round(completeness, 1),
        "consistency": round(max(0, consistency), 1),
        "accuracy": round(max(0, accuracy), 1),
        "uniqueness": round(min(100, uniqueness), 1),
        "overall": round(np.mean([completeness, consistency, accuracy, uniqueness]), 1),
    }


def detect_outliers(df, col):
    if not pd.api.types.is_numeric_dtype(df[col]):
        return {"count": 0, "pct": 0, "method": "N/A (categorical)"}

    clean = df[col].dropna()
    if len(clean) < 10:
        return {"count": 0, "pct": 0, "method": "insufficient data"}

    q1 = clean.quantile(0.25)
    q3 = clean.quantile(0.75)
    iqr = q3 - q1
    lower = q1 - 1.5 * iqr
    upper = q3 + 1.5 * iqr
    outlier_mask = (clean < lower) | (clean > upper)

    return {
        "count": int(outlier_mask.sum()),
        "pct": round(outlier_mask.mean() * 100, 2),
        "method": "IQR (1.5x fence)",
        "lower_bound": round(float(lower), 4),
        "upper_bound": round(float(upper), 4),
    }


def check_leakage(df, target_col):
    warnings = []

    for col in df.columns:
        if col == target_col:
            continue

        if df[col].nunique() >= len(df) * 0.95:
            warnings.append({
                "column": col,
                "type": "potential_id",
                "message": f"'{col}' has near-unique values ({df[col].nunique()}/{len(df)}). Likely an ID column.",
                "severity": "medium",
            })

        if pd.api.types.is_numeric_dtype(df[col]) and pd.api.types.is_numeric_dtype(df[target_col]):
            corr = df[[col, target_col]].dropna().corr().iloc[0, 1]
            if abs(corr) > 0.95:
                warnings.append({
                    "column": col,
                    "type": "target_leakage",
                    "message": (
                        f"'{col}' is {corr:.3f} correlated with target '{target_col}'. "
                        f"Possible target leakage."
                    ),
                    "severity": "critical",
                })

    dupes = df.duplicated().sum()
    if dupes > 0:
        warnings.append({
            "column": "ALL",
            "type": "duplicate_rows",
            "message": f"Found {dupes} duplicate rows ({dupes/len(df)*100:.1f}%). May inflate model performance.",
            "severity": "medium",
        })

    return warnings


def assess_signal_strength(df, target_col):
    signals = []
    target = df[target_col]

    for col in df.columns:
        if col == target_col:
            continue

        try:
            if pd.api.types.is_numeric_dtype(df[col]) and pd.api.types.is_numeric_dtype(target):
                corr = abs(df[[col, target_col]].dropna().corr().iloc[0, 1])
                if corr > 0.5:
                    strength = "HIGH"
                elif corr > 0.2:
                    strength = "MEDIUM"
                elif corr > 0.05:
                    strength = "LOW"
                else:
                    strength = "NOISE"
                signals.append({"feature": col, "strength": strength, "score": round(corr, 4)})

            elif df[col].dtype == object and (target.dtype == object or target.nunique() <= 20):
                contingency = pd.crosstab(df[col].fillna("MISSING"), target.fillna("MISSING"))
                if contingency.shape[0] > 1 and contingency.shape[1] > 1:
                    chi2 = stats.chi2_contingency(contingency)[0]
                    n = contingency.sum().sum()
                    cramers_v = np.sqrt(chi2 / (n * (min(contingency.shape) - 1)))
                    if cramers_v > 0.3:
                        strength = "HIGH"
                    elif cramers_v > 0.15:
                        strength = "MEDIUM"
                    elif cramers_v > 0.05:
                        strength = "LOW"
                    else:
                        strength = "NOISE"
                    signals.append({"feature": col, "strength": strength, "score": round(cramers_v, 4)})
        except Exception:
            signals.append({"feature": col, "strength": "UNKNOWN", "score": 0})

    signals.sort(key=lambda x: x["score"], reverse=True)
    return signals


def run_data_audit(df, target_col):
    n_rows, n_cols = df.shape
    memory_mb = round(df.memory_usage(deep=True).sum() / 1024 / 1024, 2)

    column_profiles = []
    column_quality = []
    column_outliers = []
    column_roles = []

    for col in df.columns:
        profile = compute_column_profile(df, col)
        column_profiles.append(profile)

        quality = compute_quality_score(profile, n_rows)
        column_quality.append({"column": col, **quality})

        outliers = detect_outliers(df, col)
        column_outliers.append({"column": col, **outliers})

        role = classify_ml_role(col, df[col], n_rows)
        if col == target_col:
            role = "Target"
        column_roles.append({"column": col, "role": role})

    avg_quality = {
        "completeness": round(np.mean([q["completeness"] for q in column_quality]), 1),
        "consistency": round(np.mean([q["consistency"] for q in column_quality]), 1),
        "accuracy": round(np.mean([q["accuracy"] for q in column_quality]), 1),
        "uniqueness": round(np.mean([q["uniqueness"] for q in column_quality]), 1),
        "overall": round(np.mean([q["overall"] for q in column_quality]), 1),
    }

    leakage_warnings = check_leakage(df, target_col)
    signal_strength = assess_signal_strength(df, target_col)

    return {
        "structure": {
            "rows": n_rows,
            "columns": n_cols,
            "memory_mb": memory_mb,
        },
        "column_profiles": column_profiles,
        "column_quality": column_quality,
        "column_roles": column_roles,
        "column_outliers": column_outliers,
        "data_quality_score": avg_quality,
        "leakage_warnings": leakage_warnings,
        "signal_strength": signal_strength[:10],
        "top_signals": signal_strength[:5],
    }
