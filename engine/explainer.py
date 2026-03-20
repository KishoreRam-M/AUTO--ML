import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import json


def compute_feature_importance_shap(model, X, problem_type):
    try:
        import shap
        if hasattr(model, "named_steps"):
            final_model = model.named_steps.get("model", model)
        else:
            final_model = model

        explainer = shap.TreeExplainer(final_model)
        shap_values = explainer.shap_values(X.head(min(500, len(X))))

        if isinstance(shap_values, list):
            shap_values = shap_values[1] if len(shap_values) > 1 else shap_values[0]

        mean_abs_shap = np.abs(shap_values).mean(axis=0)
        feature_importance = pd.DataFrame({
            "feature": X.columns,
            "importance": mean_abs_shap,
        }).sort_values("importance", ascending=False)

        return feature_importance, shap_values, True
    except Exception:
        pass

    try:
        if hasattr(model, "feature_importances_"):
            importances = model.feature_importances_
        elif hasattr(model, "named_steps") and hasattr(model.named_steps.get("model", None), "coef_"):
            importances = np.abs(model.named_steps["model"].coef_).flatten()
        elif hasattr(model, "coef_"):
            importances = np.abs(model.coef_).flatten()
        else:
            importances = np.ones(X.shape[1]) / X.shape[1]

        feature_importance = pd.DataFrame({
            "feature": X.columns[:len(importances)],
            "importance": importances[:len(X.columns)],
        }).sort_values("importance", ascending=False)

        return feature_importance, None, False
    except Exception:
        feature_importance = pd.DataFrame({
            "feature": X.columns,
            "importance": np.ones(X.shape[1]) / X.shape[1],
        })
        return feature_importance, None, False


def generate_importance_chart(feature_importance):
    top_n = min(15, len(feature_importance))
    top = feature_importance.head(top_n).sort_values("importance", ascending=True)

    fig = px.bar(
        top, x="importance", y="feature",
        orientation="h",
        color="importance",
        color_continuous_scale="Viridis",
    )
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter"),
        showlegend=False,
        coloraxis_showscale=False,
        yaxis_title="",
        xaxis_title="Feature Importance",
    )

    top_3 = feature_importance.head(3)["feature"].tolist()
    total_importance = feature_importance["importance"].sum()
    top_3_share = feature_importance.head(3)["importance"].sum() / total_importance * 100 if total_importance > 0 else 0

    return {
        "chart": json.loads(fig.to_json()),
        "title": "Champion Model — Feature Importance",
        "headline": f"Top 3 factors ({', '.join(top_3)}) explain {top_3_share:.0f}% of model decisions",
        "description": f"Feature importance ranking for the top {top_n} features",
        "why_it_matters": "These are the levers the business can pull to influence outcomes",
        "action": f"Focus interventions on {top_3[0]} for maximum impact",
    }


def generate_board_explanation(feature_importance, problem_type, target_col):
    top_3 = feature_importance.head(3)
    total_imp = feature_importance["importance"].sum()

    explanations = []
    for _, row in top_3.iterrows():
        pct = row["importance"] / total_imp * 100 if total_imp > 0 else 0
        explanations.append({
            "factor": row["feature"],
            "impact_pct": round(pct, 1),
            "meaning": f"This factor accounts for {pct:.0f}% of what drives {target_col}",
        })

    return {
        "executive_summary": (
            f"The model uses {len(feature_importance)} factors to predict {target_col}. "
            f"The top 3 factors — {', '.join(top_3['feature'].tolist())} — "
            f"collectively drive {sum(e['impact_pct'] for e in explanations):.0f}% of all predictions."
        ),
        "top_factors": explanations,
        "audience": "Board / C-Suite",
    }


def run_explainability(model, X, y, problem_type, target_col):
    feature_importance, shap_values, used_shap = compute_feature_importance_shap(
        model, X, problem_type
    )

    importance_chart = generate_importance_chart(feature_importance)
    board_explanation = generate_board_explanation(feature_importance, problem_type, target_col)

    return {
        "feature_importance": feature_importance.to_dict(orient="records"),
        "importance_chart": importance_chart,
        "board_explanation": board_explanation,
        "used_shap": used_shap,
        "method": "SHAP TreeExplainer" if used_shap else "Model Feature Importances",
    }
