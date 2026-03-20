import re
import numpy as np
import pandas as pd


INDUSTRY_SIGNALS = {
    "SaaS / Subscription": [
        "churn", "clv", "arr", "mrr", "subscription", "plan", "tenure",
        "renewal", "upsell", "onboarding", "trial", "activation",
    ],
    "Banking / Fintech": [
        "transaction", "fraud", "card", "account", "balance", "transfer",
        "deposit", "withdrawal", "bank", "atm", "merchant",
    ],
    "Healthcare / Pharma": [
        "diagnosis", "icd", "dosage", "patient", "treatment", "hospital",
        "clinical", "symptom", "prescription", "readmission",
    ],
    "Retail / E-commerce": [
        "sku", "inventory", "margin", "product", "cart", "purchase",
        "order", "shipping", "returns", "basket", "store",
    ],
    "Insurance": [
        "claim", "premium", "policy", "deductible", "coverage",
        "underwriting", "actuarial", "loss_ratio",
    ],
    "Marketing / AdTech": [
        "campaign", "ctr", "roas", "impression", "click", "conversion",
        "channel", "ad_spend", "engagement", "bounce",
    ],
    "Manufacturing / IoT": [
        "sensor", "downtime", "rpm", "temperature", "pressure",
        "vibration", "maintenance", "defect", "yield", "batch",
    ],
    "Lending / Credit": [
        "loan", "default", "ltv", "interest_rate", "credit_score",
        "debt", "mortgage", "emi", "approval", "risk_rating",
    ],
}

ML_PROBLEM_MAP = {
    "binary_classification": [
        "churn", "fraud", "default", "attrition", "conversion", "click",
        "purchase", "cancel", "approve", "reject", "positive", "negative",
        "yes", "no", "true", "false", "0", "1",
    ],
    "multiclass_classification": [],
    "regression": [
        "revenue", "price", "cost", "amount", "salary", "sales", "profit",
        "score", "rating", "value", "income", "spend", "age", "weight",
    ],
    "time_series": [
        "date", "timestamp", "time", "year", "month", "day", "quarter",
    ],
}


def infer_industry(df):
    columns_lower = [c.lower().replace(" ", "_") for c in df.columns]
    all_text = " ".join(columns_lower)
    sample_vals = []
    for col in df.columns:
        if df[col].dtype == object:
            sample_vals.extend(df[col].dropna().astype(str).head(20).str.lower().tolist())
    all_text += " " + " ".join(sample_vals)

    scores = {}
    evidence = {}
    for industry, keywords in INDUSTRY_SIGNALS.items():
        matches = [kw for kw in keywords if kw in all_text]
        scores[industry] = len(matches)
        evidence[industry] = matches

    if not any(scores.values()):
        return {
            "industry": "General Business",
            "confidence": 30,
            "evidence": ["No strong domain signals detected"],
        }

    best = max(scores, key=scores.get)
    total_keywords = len(INDUSTRY_SIGNALS[best])
    confidence = min(95, int((scores[best] / max(total_keywords, 1)) * 100) + 20)

    return {
        "industry": best,
        "confidence": confidence,
        "evidence": evidence[best],
    }


def detect_target_column(df):
    columns_lower = {c.lower().replace(" ", "_"): c for c in df.columns}
    target_hints = [
        "target", "label", "class", "churn", "fraud", "default",
        "outcome", "result", "status", "is_", "has_", "flag",
        "y", "response", "conversion",
    ]

    for hint in target_hints:
        for col_lower, col_original in columns_lower.items():
            if hint in col_lower:
                return col_original

    last_col = df.columns[-1]
    if df[last_col].nunique() <= 20:
        return last_col

    return last_col


def classify_ml_problem(df, target_col):
    target = df[target_col]
    nunique = target.nunique()
    dtype = target.dtype

    has_dates = any(
        pd.api.types.is_datetime64_any_dtype(df[c]) or
        any(kw in c.lower() for kw in ["date", "timestamp", "time"])
        for c in df.columns
    )

    if nunique == 2:
        return "binary_classification"
    elif dtype == object or nunique <= 10:
        return "multiclass_classification"
    elif has_dates and nunique > 10:
        return "time_series_regression"
    else:
        return "regression"


def formulate_business_questions(industry, problem_type, target_col, df):
    target_name = target_col.replace("_", " ").title()
    questions = []

    if "classification" in problem_type:
        questions.append(
            f"Which factors most strongly predict {target_name}, "
            f"and how can we proactively intervene?"
        )
        questions.append(
            f"What is the cost of misclassifying {target_name}, "
            f"and what is the optimal decision threshold?"
        )
        questions.append(
            f"Are there underserved segments with high {target_name} "
            f"potential that represent growth opportunities?"
        )
    else:
        questions.append(
            f"What are the top controllable drivers of {target_name}, "
            f"and how much can we move it?"
        )
        questions.append(
            f"Where are we losing value in {target_name}, "
            f"and what interventions reduce that loss?"
        )
        questions.append(
            f"Can we forecast {target_name} accurately enough "
            f"to optimize resource allocation?"
        )

    return questions


def define_success_metrics(problem_type, target_col, df):
    if problem_type == "binary_classification":
        target = df[target_col]
        value_counts = target.value_counts(normalize=True)
        minority_pct = value_counts.min() * 100
        return {
            "primary_metric": "ROC-AUC",
            "secondary_metrics": ["F1", "Precision", "Recall", "PR-AUC"],
            "imbalance_ratio": f"1:{int(1/value_counts.min())}" if value_counts.min() > 0 else "balanced",
            "minority_class_pct": round(minority_pct, 1),
            "optimization_note": (
                f"Minority class is {minority_pct:.1f}%. "
                f"We optimize for Recall ≥ 0.80 while maintaining Precision ≥ 0.65."
            ),
        }
    elif problem_type == "multiclass_classification":
        return {
            "primary_metric": "Macro F1",
            "secondary_metrics": ["Accuracy", "Weighted F1", "Per-class Precision/Recall"],
            "optimization_note": "Multi-class problem. Optimizing macro F1 to ensure all classes are well-predicted.",
        }
    else:
        return {
            "primary_metric": "RMSE",
            "secondary_metrics": ["MAE", "R²", "MAPE"],
            "optimization_note": "Regression problem. Minimizing RMSE with R² as interpretability aid.",
        }


def run_context_inference(df):
    industry_info = infer_industry(df)
    target_col = detect_target_column(df)
    problem_type = classify_ml_problem(df, target_col)
    questions = formulate_business_questions(
        industry_info["industry"], problem_type, target_col, df
    )
    success_metrics = define_success_metrics(problem_type, target_col, df)

    return {
        "industry": industry_info,
        "target_column": target_col,
        "problem_type": problem_type,
        "business_questions": questions,
        "success_metrics": success_metrics,
        "ml_formulation": {
            "problem": problem_type.replace("_", " ").title(),
            "target": target_col,
        },
    }
