import numpy as np
import pandas as pd
from sklearn.preprocessing import (
    LabelEncoder, OneHotEncoder, StandardScaler,
    MinMaxScaler, RobustScaler, OrdinalEncoder,
)
from sklearn.impute import SimpleImputer, KNNImputer


def analyze_missing_pattern(series):
    missing_pct = series.isnull().mean() * 100
    if missing_pct == 0:
        return "none", 0
    elif missing_pct < 5:
        return "low", missing_pct
    elif missing_pct < 30:
        return "moderate", missing_pct
    else:
        return "high", missing_pct


def impute_column(df, col, strategy_log):
    series = df[col]
    pattern, pct = analyze_missing_pattern(series)

    if pattern == "none":
        return df, strategy_log

    if pd.api.types.is_numeric_dtype(series):
        if pct < 5:
            skew = series.dropna().skew()
            if abs(skew) < 1:
                df[col] = series.fillna(series.mean())
                strategy_log.append({
                    "feature": col, "problem": f"{pct:.1f}% missing (numeric, normal)",
                    "strategy": "Mean imputation",
                    "reason": "Low missingness + symmetric distribution",
                })
            else:
                df[col] = series.fillna(series.median())
                strategy_log.append({
                    "feature": col, "problem": f"{pct:.1f}% missing (numeric, skewed)",
                    "strategy": "Median imputation",
                    "reason": "Low missingness + skewed distribution",
                })
        elif pct < 30:
            df[col] = series.fillna(series.median())
            strategy_log.append({
                "feature": col, "problem": f"{pct:.1f}% missing (moderate)",
                "strategy": "Median imputation",
                "reason": "Moderate missingness — median is robust to outliers",
            })
        else:
            df[f"{col}_missing_flag"] = series.isnull().astype(int)
            df[col] = series.fillna(series.median())
            strategy_log.append({
                "feature": col, "problem": f"{pct:.1f}% missing (high — structural)",
                "strategy": "Median + missingness flag",
                "reason": "High missingness may be structurally informative",
            })
    else:
        if pct < 30:
            df[col] = series.fillna(series.mode().iloc[0] if len(series.mode()) > 0 else "UNKNOWN")
            strategy_log.append({
                "feature": col, "problem": f"{pct:.1f}% missing (categorical)",
                "strategy": "Mode imputation",
                "reason": "Low/moderate categorical missingness",
            })
        else:
            df[col] = series.fillna("UNKNOWN")
            strategy_log.append({
                "feature": col, "problem": f"{pct:.1f}% missing (categorical, high)",
                "strategy": "'UNKNOWN' sentinel",
                "reason": "High missingness treated as a distinct category",
            })

    return df, strategy_log


def encode_column(df, col, target_col, strategy_log):
    series = df[col]

    if pd.api.types.is_numeric_dtype(series):
        return df, strategy_log

    if col == target_col:
        if series.dtype == object:
            le = LabelEncoder()
            df[col] = le.fit_transform(series.astype(str))
            strategy_log.append({
                "feature": col, "problem": "Target is categorical",
                "strategy": "Label Encoding",
                "reason": "Target variable needs numeric encoding",
            })
        return df, strategy_log

    nunique = series.nunique()

    if nunique == 2:
        le = LabelEncoder()
        df[col] = le.fit_transform(series.astype(str))
        strategy_log.append({
            "feature": col, "problem": f"Binary categorical ({nunique} values)",
            "strategy": "Binary Encoding (0/1)",
            "reason": "Only 2 categories — simple binary mapping",
        })
    elif nunique <= 8:
        dummies = pd.get_dummies(series, prefix=col, drop_first=True, dtype=int)
        df = pd.concat([df.drop(columns=[col]), dummies], axis=1)
        strategy_log.append({
            "feature": col, "problem": f"Nominal categorical ({nunique} values)",
            "strategy": "One-Hot Encoding",
            "reason": f"Low cardinality ({nunique} ≤ 8) — one-hot is safe",
        })
    elif nunique <= 50:
        freq_map = series.value_counts(normalize=True).to_dict()
        df[col] = series.map(freq_map).fillna(0)
        strategy_log.append({
            "feature": col, "problem": f"Medium cardinality ({nunique} values)",
            "strategy": "Frequency Encoding",
            "reason": f"Cardinality {nunique} (8–50) — frequency encoding avoids dimension explosion",
        })
    else:
        freq_map = series.value_counts(normalize=True).to_dict()
        df[col] = series.map(freq_map).fillna(0)
        strategy_log.append({
            "feature": col, "problem": f"High cardinality ({nunique} values)",
            "strategy": "Frequency Encoding",
            "reason": f"Cardinality {nunique} > 50 — frequency encoding keeps dimensionality low",
        })

    return df, strategy_log


def check_imbalance(df, target_col, problem_type):
    if "classification" not in problem_type:
        return {"is_imbalanced": False, "strategy": "N/A (regression)", "ratio": "N/A"}

    vc = df[target_col].value_counts()
    majority = vc.iloc[0]
    minority = vc.iloc[-1]
    ratio = majority / minority if minority > 0 else float("inf")

    if ratio < 3:
        return {
            "is_imbalanced": False,
            "strategy": "No action needed (ratio < 1:3)",
            "ratio": f"1:{ratio:.1f}",
        }
    elif ratio < 10:
        return {
            "is_imbalanced": True,
            "strategy": "class_weight='balanced' on all models",
            "ratio": f"1:{ratio:.1f}",
        }
    elif ratio < 50:
        return {
            "is_imbalanced": True,
            "strategy": "SMOTE (synthetic oversampling) on training data only",
            "ratio": f"1:{ratio:.1f}",
        }
    else:
        return {
            "is_imbalanced": True,
            "strategy": "SMOTE + Tomek Links + class_weight + anomaly detection consideration",
            "ratio": f"1:{ratio:.1f}",
        }


def run_preprocessing(df, target_col, problem_type, column_roles):
    strategy_log = []
    df = df.copy()

    drop_cols = [r["column"] for r in column_roles if r["role"].startswith("Drop") or r["role"] == "ID"]
    if drop_cols:
        for col in drop_cols:
            if col in df.columns and col != target_col:
                df = df.drop(columns=[col])
                strategy_log.append({
                    "feature": col, "problem": f"Role: {next(r['role'] for r in column_roles if r['column'] == col)}",
                    "strategy": "Dropped",
                    "reason": "Column flagged as ID or zero-variance during audit",
                })

    for col in df.columns:
        df, strategy_log = impute_column(df, col, strategy_log)

    for col in list(df.columns):
        if col in df.columns:
            df, strategy_log = encode_column(df, col, target_col, strategy_log)

    imbalance_info = check_imbalance(df, target_col, problem_type)

    return df, strategy_log, imbalance_info
