import numpy as np


def generate_driver_hierarchy(feature_importance, target_col):
    top_features = feature_importance[:5] if len(feature_importance) >= 5 else feature_importance
    total_imp = sum(f["importance"] for f in top_features)

    drivers = []
    for i, feat in enumerate(top_features):
        pct = feat["importance"] / total_imp * 100 if total_imp > 0 else 0
        drivers.append({
            "rank": i + 1,
            "feature": feat["feature"],
            "impact_pct": round(pct, 1),
            "controllability": "MEDIUM",
            "action": f"Optimize {feat['feature']} to improve {target_col} outcomes",
        })

    return drivers


def generate_segments(df, target_col, problem_type):
    if "classification" not in problem_type:
        numeric_cols = [c for c in df.select_dtypes(include=[np.number]).columns if c != target_col]
        if not numeric_cols:
            return []

        target = df[target_col]
        median = target.median()
        q25 = target.quantile(0.25)
        q75 = target.quantile(0.75)

        segments = [
            {
                "name": "Top Performers",
                "size_pct": round((target > q75).mean() * 100, 1),
                "target_rate": "TOP 25%",
                "characteristics": "Above 75th percentile",
                "strategy": "Retain & Expand",
            },
            {
                "name": "Core Performers",
                "size_pct": round(((target >= q25) & (target <= q75)).mean() * 100, 1),
                "target_rate": "MIDDLE 50%",
                "characteristics": "Between 25th and 75th percentile",
                "strategy": "Optimize & Grow",
            },
            {
                "name": "At Risk",
                "size_pct": round((target < q25).mean() * 100, 1),
                "target_rate": "BOTTOM 25%",
                "characteristics": "Below 25th percentile",
                "strategy": "Intervene or Minimize Cost",
            },
        ]
    else:
        vc = df[target_col].value_counts(normalize=True)
        segments = []
        for val, pct in vc.items():
            segments.append({
                "name": f"Class {val}",
                "size_pct": round(pct * 100, 1),
                "target_rate": f"{pct*100:.1f}%",
                "characteristics": f"Target = {val}",
                "strategy": "Monitor" if pct > 0.3 else "Focus attention",
            })

    return segments


def generate_opportunity_matrix(feature_importance, anomaly_classification):
    matrix = {
        "priority_actions": [],
        "strategic_investments": [],
        "quick_wins": [],
        "deprioritize": [],
    }

    for i, feat in enumerate(feature_importance[:8]):
        item = f"Optimize {feat['feature']} (impact: {feat['importance']:.3f})"
        if i < 2:
            matrix["priority_actions"].append(item)
        elif i < 4:
            matrix["strategic_investments"].append(item)
        elif i < 6:
            matrix["quick_wins"].append(item)
        else:
            matrix["deprioritize"].append(item)

    return matrix


def generate_risk_register(data_quality, leakage_warnings, anomaly_classification):
    risks = []

    if data_quality["overall"] < 70:
        risks.append({
            "risk": "Low Data Quality",
            "probability": "HIGH",
            "impact": f"Data quality score {data_quality['overall']}/100. Model reliability compromised.",
            "mitigation": "Implement data validation at collection point. Clean historical data.",
        })

    risks.append({
        "risk": "Model Drift",
        "probability": "MEDIUM",
        "impact": "Model performance will degrade over time as data patterns shift.",
        "mitigation": "Set up monthly retraining pipeline with PSI drift monitoring.",
    })

    if leakage_warnings:
        critical = [w for w in leakage_warnings if w.get("severity") == "critical"]
        if critical:
            risks.append({
                "risk": "Data Leakage",
                "probability": "HIGH",
                "impact": "Model appears better than it actually is. Production performance will be much worse.",
                "mitigation": "Remove leaked features immediately. Re-evaluate model performance.",
            })

    risks.append({
        "risk": "Adoption Risk",
        "probability": "MEDIUM",
        "impact": "Stakeholders may not trust or act on model recommendations.",
        "mitigation": "Build explainability dashboard. Start with low-stakes pilot deployment.",
    })

    anomaly_risk = anomaly_classification.get("risk_level", "LOW")
    if anomaly_risk in ("MEDIUM", "HIGH"):
        risks.append({
            "risk": "Anomalous Data Patterns",
            "probability": anomaly_risk,
            "impact": anomaly_classification.get("recommendation", "Anomalies detected."),
            "mitigation": "Investigate root causes. Apply appropriate outlier treatment.",
        })

    return risks


def generate_recommendations(target_col, drivers, segments, risks):
    recommendations = {
        "horizon_1": [],
        "horizon_2": [],
        "horizon_3": [],
    }

    if drivers:
        top_driver = drivers[0]
        recommendations["horizon_1"].append({
            "what": f"Optimize {top_driver['feature']} to improve {target_col}",
            "why": f"Top driver with {top_driver['impact_pct']:.0f}% impact on outcomes",
            "how": f"Analyze current {top_driver['feature']} distribution and implement improvement levers",
            "owner": "Operations / Product",
            "timeline": "0–30 days",
            "outcome": f"Estimated {top_driver['impact_pct']*0.3:.0f}% improvement in {target_col}",
            "metric": f"Track {top_driver['feature']} changes vs {target_col} movement",
            "risk": "Improvement may plateau after initial gains",
        })

    recommendations["horizon_1"].append({
        "what": "Deploy champion model to production for ongoing scoring",
        "why": "Automated predictions enable proactive decision-making",
        "how": "Package model as API endpoint with monitoring dashboard",
        "owner": "Data Engineering / MLOps",
        "timeline": "7–14 days",
        "outcome": "Real-time scoring enables immediate interventions",
        "metric": "Prediction latency < 100ms, daily accuracy tracking",
        "risk": "Production data may differ from training data",
    })

    recommendations["horizon_2"].append({
        "what": "Build automated retraining pipeline",
        "why": "Model performance degrades over time without retraining",
        "how": "Set up CI/CD for ML: data validation → retrain → evaluate → deploy",
        "owner": "MLOps Team",
        "timeline": "1–3 months",
        "outcome": "Self-maintaining model that adapts to changing patterns",
        "metric": "Zero undetected model drift events",
        "risk": "Requires investment in MLOps infrastructure",
    })

    if len(segments) > 2:
        at_risk = next((s for s in segments if "Risk" in s["name"] or "BOTTOM" in s.get("target_rate", "")), None)
        if at_risk:
            recommendations["horizon_2"].append({
                "what": f"Launch targeted intervention for '{at_risk['name']}' segment",
                "why": f"This segment represents {at_risk['size_pct']:.0f}% and shows poor outcomes",
                "how": "Design segment-specific strategies based on distinguishing characteristics",
                "owner": "Strategy / Marketing",
                "timeline": "1–3 months",
                "outcome": f"Convert portion of {at_risk['name']} to better performance tier",
                "metric": "Segment migration rate and cost per conversion",
                "risk": "ROI may not justify intervention cost for all entities",
            })

    recommendations["horizon_3"].append({
        "what": "Expand data collection to include additional predictive signals",
        "why": "More features typically improve model accuracy by 5–15%",
        "how": "Identify 3–5 new data sources aligned with top feature importance gaps",
        "owner": "Data Strategy / CDO",
        "timeline": "6–12 months",
        "outcome": "Next model iteration with significantly more predictive power",
        "metric": "Model accuracy improvement vs. data collection cost",
        "risk": "Data integration complexity and privacy compliance",
    })

    return recommendations


def generate_production_blueprint(champion_name, problem_type):
    blueprint = {
        "model_packaging": {
            "format": "scikit-learn Pipeline (joblib serialization)",
            "versioning": f"model_v1.0_{champion_name.lower().replace(' ', '_')}",
            "schema_validation": "Input validation via column type + range checks",
            "performance_sla": "P50 < 50ms, P99 < 200ms",
        },
        "serving_architecture": "FastAPI + Uvicorn + Docker",
        "monitoring": {
            "data_drift": "PSI (Population Stability Index) on top features, daily",
            "concept_drift": "Rolling AUC/RMSE on 30-day window",
            "business_metrics": "Weekly model-attributed outcome tracking",
        },
        "retraining_triggers": [
            "PSI > 0.2 sustained for 7+ days",
            "Business metric degradation > 5% vs 30-day baseline",
            "Primary metric drop > 0.03",
            "Monthly scheduled retrain",
        ],
        "rollback_protocol": "Auto-rollback if new model degrades >3% in first 48h",
    }
    return blueprint


def run_strategic_analysis(
    feature_importance, target_col, problem_type, df,
    data_quality, leakage_warnings, anomaly_classification, champion_name
):
    drivers = generate_driver_hierarchy(feature_importance, target_col)
    segments = generate_segments(df, target_col, problem_type)
    opportunity_matrix = generate_opportunity_matrix(feature_importance, anomaly_classification)
    risk_register = generate_risk_register(data_quality, leakage_warnings, anomaly_classification)
    recommendations = generate_recommendations(target_col, drivers, segments, risk_register)
    production_blueprint = generate_production_blueprint(champion_name, problem_type)

    return {
        "drivers": drivers,
        "segments": segments,
        "opportunity_matrix": opportunity_matrix,
        "risk_register": risk_register,
        "recommendations": recommendations,
        "production_blueprint": production_blueprint,
    }
