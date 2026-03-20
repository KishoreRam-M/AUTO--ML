import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from scipy import stats


def statistical_anomalies(df, numeric_cols):
    anomalies = {}
    for col in numeric_cols:
        clean = df[col].dropna()
        if len(clean) < 10:
            continue

        z_scores = np.abs(stats.zscore(clean))
        z_flags = z_scores > 3.5

        q1 = clean.quantile(0.25)
        q3 = clean.quantile(0.75)
        iqr = q3 - q1
        iqr_flags = (clean < q1 - 1.5 * iqr) | (clean > q3 + 1.5 * iqr)

        combined = z_flags | iqr_flags.values[:len(z_flags)]

        anomalies[col] = {
            "z_score_count": int(z_flags.sum()),
            "iqr_count": int(iqr_flags.sum()),
            "combined_count": int(combined.sum()),
            "pct": round(combined.mean() * 100, 2),
        }

    return anomalies


def isolation_forest_anomalies(df, numeric_cols):
    if len(numeric_cols) < 2 or len(df) < 20:
        return {"count": 0, "pct": 0, "scores": []}

    X = df[numeric_cols].fillna(0).replace([np.inf, -np.inf], 0)

    iso = IsolationForest(
        contamination="auto", random_state=42, n_estimators=100, n_jobs=-1
    )
    predictions = iso.fit_predict(X)
    scores = iso.decision_function(X)

    anomaly_mask = predictions == -1
    return {
        "count": int(anomaly_mask.sum()),
        "pct": round(anomaly_mask.mean() * 100, 2),
        "anomaly_indices": np.where(anomaly_mask)[0].tolist()[:50],
        "scores": scores.tolist()[:100],
    }


def lof_anomalies(df, numeric_cols):
    if len(numeric_cols) < 2 or len(df) < 20:
        return {"count": 0, "pct": 0}

    X = df[numeric_cols].fillna(0).replace([np.inf, -np.inf], 0)

    sample_size = min(5000, len(X))
    X_sample = X.sample(sample_size, random_state=42) if len(X) > sample_size else X

    lof = LocalOutlierFactor(n_neighbors=min(20, len(X_sample) - 1), contamination="auto")
    predictions = lof.fit_predict(X_sample)
    anomaly_mask = predictions == -1

    return {
        "count": int(anomaly_mask.sum()),
        "pct": round(anomaly_mask.mean() * 100, 2),
        "sample_size": sample_size,
    }


def classify_anomalies(stat_anomalies, iso_result, lof_result, n_rows):
    total_flagged = iso_result.get("count", 0) + lof_result.get("count", 0)
    total_pct = round(total_flagged / (n_rows * 2) * 100, 2) if n_rows > 0 else 0

    high_outlier_cols = [
        col for col, info in stat_anomalies.items()
        if info["pct"] > 5
    ]

    classification = {
        "total_anomalies": total_flagged,
        "total_pct": total_pct,
        "data_quality_issues": len(high_outlier_cols),
        "high_outlier_columns": high_outlier_cols,
    }

    if total_pct > 10:
        classification["risk_level"] = "HIGH"
        classification["recommendation"] = "Significant anomaly rate detected. Investigate data collection process."
    elif total_pct > 3:
        classification["risk_level"] = "MEDIUM"
        classification["recommendation"] = "Moderate anomalies present. Review and decide: remove, cap, or keep."
    else:
        classification["risk_level"] = "LOW"
        classification["recommendation"] = "Anomaly rate within normal range. Standard outlier treatment sufficient."

    return classification


def run_anomaly_detection(df, target_col):
    numeric_cols = [
        c for c in df.select_dtypes(include=[np.number]).columns
        if c != target_col
    ]

    stat_results = statistical_anomalies(df, numeric_cols)
    iso_results = isolation_forest_anomalies(df, numeric_cols)
    lof_results = lof_anomalies(df, numeric_cols)

    classification = classify_anomalies(stat_results, iso_results, lof_results, len(df))

    return {
        "statistical": stat_results,
        "isolation_forest": {k: v for k, v in iso_results.items() if k != "scores"},
        "local_outlier_factor": lof_results,
        "classification": classification,
    }
