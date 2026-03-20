import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, classification_report,
    mean_squared_error, mean_absolute_error, r2_score,
)


def evaluate_classification(model, X, y):
    y_pred = model.predict(X)

    has_proba = hasattr(model, "predict_proba")
    y_proba = model.predict_proba(X)[:, 1] if has_proba and y.nunique() == 2 else None

    metrics = {
        "accuracy": round(accuracy_score(y, y_pred), 4),
        "precision": round(precision_score(y, y_pred, average="weighted", zero_division=0), 4),
        "recall": round(recall_score(y, y_pred, average="weighted", zero_division=0), 4),
        "f1": round(f1_score(y, y_pred, average="weighted", zero_division=0), 4),
    }

    if y_proba is not None:
        metrics["roc_auc"] = round(roc_auc_score(y, y_proba), 4)

    cm = confusion_matrix(y, y_pred)
    metrics["confusion_matrix"] = cm.tolist()

    labels = sorted(y.unique())
    report = classification_report(y, y_pred, output_dict=True, zero_division=0)
    metrics["per_class"] = {str(k): v for k, v in report.items() if k not in ["accuracy", "macro avg", "weighted avg"]}

    translations = {
        "accuracy": f"We get {metrics['accuracy']*100:.1f}% of predictions right overall.",
        "precision": f"Of flagged positives, {metrics['precision']*100:.1f}% are truly positive.",
        "recall": f"We catch {metrics['recall']*100:.1f}% of all actual positives. We miss {(1-metrics['recall'])*100:.1f}%.",
        "f1": f"Balanced measure of precision and recall: {metrics['f1']:.3f}.",
    }
    if "roc_auc" in metrics:
        translations["roc_auc"] = f"Model discriminates positives from negatives {metrics['roc_auc']*100:.1f}% of the time."

    metrics["business_translations"] = translations
    return metrics


def evaluate_regression(model, X, y):
    y_pred = model.predict(X)

    rmse = np.sqrt(mean_squared_error(y, y_pred))
    mae = mean_absolute_error(y, y_pred)
    r2 = r2_score(y, y_pred)
    mape = np.mean(np.abs((y - y_pred) / y.replace(0, np.nan).dropna())) * 100

    metrics = {
        "rmse": round(float(rmse), 4),
        "mae": round(float(mae), 4),
        "r2": round(float(r2), 4),
        "mape": round(float(mape), 2),
    }

    translations = {
        "rmse": f"Average prediction error is ±{rmse:.2f} units. Large errors are penalized more heavily.",
        "mae": f"On average, predictions are off by {mae:.2f} units.",
        "r2": f"Model explains {r2*100:.1f}% of variation in the target variable.",
        "mape": f"On average, we're off by {mape:.1f}%.",
    }

    metrics["business_translations"] = translations
    return metrics


def compute_champion_score(result, problem_type):
    cv_score = result.get("cv_score", 0)
    cv_std = result.get("cv_std", 0)
    overfit_gap = result.get("overfit_gap", 0)
    is_ensemble = "Ensemble" in result.get("model", "")
    is_interpretable = result.get("model", "") in ["Logistic Regression", "Linear Regression", "Decision Tree"]

    performance = abs(cv_score) * 35
    robustness = max(0, (1 - cv_std * 10)) * 20
    explainability = 20 if is_interpretable else 10
    latency = 10
    calibration = max(0, (1 - overfit_gap * 5)) * 10
    maintenance = 5 if not is_ensemble else 3

    total = performance + robustness + explainability + latency + calibration + maintenance
    return round(total, 1)


def run_evaluation(champion_model, X, y, problem_type, leaderboard):
    is_classification = "classification" in problem_type

    if is_classification:
        metrics = evaluate_classification(champion_model, X, y)
    else:
        metrics = evaluate_regression(champion_model, X, y)

    scored_leaderboard = []
    for entry in leaderboard:
        score = compute_champion_score(entry, problem_type)
        entry_copy = entry.copy()
        entry_copy["business_value_score"] = score
        scored_leaderboard.append(entry_copy)

    scored_leaderboard.sort(key=lambda x: x["business_value_score"], reverse=True)

    champion_entry = scored_leaderboard[0] if scored_leaderboard else None

    return {
        "champion_metrics": metrics,
        "scored_leaderboard": scored_leaderboard,
        "champion_selection": {
            "model": champion_entry["model"] if champion_entry else "N/A",
            "business_value_score": champion_entry["business_value_score"] if champion_entry else 0,
            "criteria_weights": {
                "primary_metric": "35%",
                "robustness": "20%",
                "explainability": "20%",
                "latency": "10%",
                "calibration": "10%",
                "maintenance": "5%",
            },
        },
    }
