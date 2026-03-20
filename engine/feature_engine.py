import numpy as np
import pandas as pd
from sklearn.feature_selection import mutual_info_classif, mutual_info_regression


def create_ratio_features(df, numeric_cols):
    new_features = {}
    created = []

    if len(numeric_cols) < 2:
        return df, created

    for i, col_a in enumerate(numeric_cols[:5]):
        for col_b in numeric_cols[i+1:6]:
            if df[col_b].std() > 0 and (df[col_b] != 0).mean() > 0.9:
                ratio_name = f"{col_a}_per_{col_b}"
                new_features[ratio_name] = df[col_a] / df[col_b].replace(0, np.nan)
                created.append({
                    "feature": ratio_name,
                    "type": "ratio",
                    "hypothesis": f"Ratio of {col_a} to {col_b} may capture efficiency/intensity",
                })

    if new_features:
        ratio_df = pd.DataFrame(new_features)
        ratio_df = ratio_df.replace([np.inf, -np.inf], np.nan).fillna(0)
        df = pd.concat([df, ratio_df], axis=1)

    return df, created


def create_statistical_features(df, numeric_cols):
    created = []

    if len(numeric_cols) < 3:
        return df, created

    cols_to_use = numeric_cols[:10]
    df["feature_mean"] = df[cols_to_use].mean(axis=1)
    df["feature_std"] = df[cols_to_use].std(axis=1)
    df["feature_max"] = df[cols_to_use].max(axis=1)
    df["feature_min"] = df[cols_to_use].min(axis=1)
    df["feature_range"] = df["feature_max"] - df["feature_min"]

    created.extend([
        {"feature": "feature_mean", "type": "aggregate", "hypothesis": "Row-level average may capture overall entity magnitude"},
        {"feature": "feature_std", "type": "aggregate", "hypothesis": "Row-level variance may capture entity volatility/diversity"},
        {"feature": "feature_range", "type": "aggregate", "hypothesis": "Feature range captures spread of entity characteristics"},
    ])

    return df, created


def create_log_features(df, numeric_cols):
    created = []
    for col in numeric_cols[:8]:
        if df[col].min() >= 0 and df[col].skew() > 1.5:
            log_name = f"{col}_log1p"
            df[log_name] = np.log1p(df[col])
            created.append({
                "feature": log_name,
                "type": "log_transform",
                "hypothesis": f"Log of {col} normalizes right-skewed distribution (skew={df[col].skew():.2f})",
            })
    return df, created


def remove_low_variance(df, target_col, threshold=0.95):
    dropped = []
    for col in df.columns:
        if col == target_col:
            continue
        if df[col].nunique() <= 1:
            df = df.drop(columns=[col])
            dropped.append({"feature": col, "reason": "Zero variance (single unique value)"})
        elif pd.api.types.is_numeric_dtype(df[col]):
            most_common_pct = df[col].value_counts(normalize=True).iloc[0]
            if most_common_pct > threshold:
                df = df.drop(columns=[col])
                dropped.append({"feature": col, "reason": f"Quasi-constant ({most_common_pct*100:.1f}% same value)"})
    return df, dropped


def remove_high_correlation(df, target_col, threshold=0.95):
    numeric_df = df.select_dtypes(include=[np.number])
    cols = [c for c in numeric_df.columns if c != target_col]

    if len(cols) < 2:
        return df, []

    corr_matrix = numeric_df[cols].corr().abs()
    upper = corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))

    dropped = []
    to_drop = set()
    for col in upper.columns:
        high_corr = upper.index[upper[col] > threshold].tolist()
        if high_corr and col not in to_drop:
            to_drop.add(col)
            dropped.append({
                "feature": col,
                "reason": f"Multicollinear with {high_corr[0]} (r={corr_matrix.loc[col, high_corr[0]]:.3f})",
            })

    df = df.drop(columns=list(to_drop), errors="ignore")
    return df, dropped


def compute_feature_importance(df, target_col, problem_type):
    features = [c for c in df.columns if c != target_col]
    numeric_features = [c for c in features if pd.api.types.is_numeric_dtype(df[c])]

    if not numeric_features:
        return []

    X = df[numeric_features].fillna(0).replace([np.inf, -np.inf], 0)
    y = df[target_col]

    try:
        if "classification" in problem_type:
            mi_scores = mutual_info_classif(X, y, random_state=42, n_neighbors=5)
        else:
            mi_scores = mutual_info_regression(X, y, random_state=42, n_neighbors=5)
    except Exception:
        mi_scores = np.zeros(len(numeric_features))

    max_mi = mi_scores.max() if mi_scores.max() > 0 else 1
    normalized = mi_scores / max_mi

    scorecard = []
    for feat, mi, norm in zip(numeric_features, mi_scores, normalized):
        if norm > 0.5:
            decision = "KEEP"
        elif norm > 0.1:
            decision = "KEEP"
        else:
            decision = "DROP"

        scorecard.append({
            "feature": feat,
            "mi_score": round(float(mi), 4),
            "normalized": round(float(norm), 4),
            "decision": decision,
        })

    scorecard.sort(key=lambda x: x["mi_score"], reverse=True)
    return scorecard


def run_feature_engineering(df, target_col, problem_type):
    numeric_cols = [c for c in df.select_dtypes(include=[np.number]).columns if c != target_col]
    all_created = []

    df, ratio_created = create_ratio_features(df, numeric_cols)
    all_created.extend(ratio_created)

    df, stat_created = create_statistical_features(df, numeric_cols)
    all_created.extend(stat_created)

    df, log_created = create_log_features(df, numeric_cols)
    all_created.extend(log_created)

    df, low_var_dropped = remove_low_variance(df, target_col)
    df, high_corr_dropped = remove_high_correlation(df, target_col)

    feature_scorecard = compute_feature_importance(df, target_col, problem_type)

    return df, {
        "features_created": all_created,
        "low_variance_dropped": low_var_dropped,
        "multicollinear_dropped": high_corr_dropped,
        "feature_scorecard": feature_scorecard[:20],
        "total_features_after": len([c for c in df.columns if c != target_col]),
    }
