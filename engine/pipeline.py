import time
import traceback
import pandas as pd
import numpy as np

from engine.context_engine import run_context_inference
from engine.data_audit import run_data_audit
from engine.preprocessor import run_preprocessing
from engine.eda_engine import run_eda
from engine.feature_engine import run_feature_engineering
from engine.automl_engine import run_automl
from engine.evaluation import run_evaluation
from engine.explainer import run_explainability
from engine.anomaly_engine import run_anomaly_detection
from engine.strategist import run_strategic_analysis


class PipelineState:
    def __init__(self):
        self.status = "idle"
        self.progress = 0
        self.current_stage = ""
        self.stages_completed = []
        self.results = {}
        self.error = None
        self.start_time = None
        self.end_time = None

    def update(self, stage, progress, message=""):
        self.current_stage = stage
        self.progress = progress
        self.status = "running"
        if message:
            self.current_message = message

    def complete_stage(self, stage):
        self.stages_completed.append(stage)

    def to_dict(self):
        return {
            "status": self.status,
            "progress": self.progress,
            "current_stage": self.current_stage,
            "stages_completed": self.stages_completed,
            "error": self.error,
            "elapsed_seconds": round(time.time() - self.start_time, 1) if self.start_time else 0,
        }


PIPELINE_STAGES = [
    {"id": "upload", "name": "Data Upload & Parsing", "weight": 5},
    {"id": "context", "name": "Business Context Inference", "weight": 5},
    {"id": "audit", "name": "Deep Data Intelligence Audit", "weight": 10},
    {"id": "preprocessing", "name": "Intelligent Preprocessing", "weight": 10},
    {"id": "eda", "name": "Business-First EDA", "weight": 10},
    {"id": "features", "name": "Feature Intelligence Engineering", "weight": 10},
    {"id": "automl", "name": "AutoML Training & Ensemble", "weight": 25},
    {"id": "evaluation", "name": "Model Evaluation & Champion Selection", "weight": 5},
    {"id": "explainability", "name": "Explainable AI Layer", "weight": 5},
    {"id": "anomaly", "name": "Anomaly Detection & Risk", "weight": 5},
    {"id": "strategy", "name": "Strategic Intelligence Report", "weight": 5},
    {"id": "complete", "name": "Report Generation", "weight": 5},
]


def run_full_pipeline(df, state):
    state.start_time = time.time()
    state.status = "running"

    try:
        state.update("context", 5, "Inferring business context...")
        context = run_context_inference(df)
        state.results["context"] = context
        state.complete_stage("context")

        target_col = context["target_column"]
        problem_type = context["problem_type"]

        state.update("audit", 10, "Running deep data audit...")
        audit = run_data_audit(df, target_col)
        state.results["audit"] = audit
        state.complete_stage("audit")

        state.update("eda", 20, "Generating business-first visualizations...")
        eda_charts = run_eda(df, target_col, problem_type, audit["signal_strength"])
        state.results["eda"] = eda_charts
        state.complete_stage("eda")

        state.update("preprocessing", 30, "Running intelligent preprocessing...")
        df_processed, prep_log, imbalance = run_preprocessing(
            df, target_col, problem_type, audit["column_roles"]
        )
        state.results["preprocessing"] = {
            "decision_log": prep_log,
            "imbalance": imbalance,
            "shape_before": list(df.shape),
            "shape_after": list(df_processed.shape),
        }
        state.complete_stage("preprocessing")

        state.update("features", 35, "Engineering and selecting features...")
        df_engineered, feature_report = run_feature_engineering(
            df_processed, target_col, problem_type
        )
        state.results["features"] = feature_report
        state.complete_stage("features")

        def progress_callback(stage, pct, msg):
            state.update(stage, pct, msg)

        state.update("automl", 40, "Launching AutoML strategy...")
        automl_results = run_automl(
            df_engineered, target_col, problem_type, imbalance, progress_callback
        )

        champion_model = automl_results.pop("champion_model_object", None)
        X = automl_results.pop("X", None)
        y = automl_results.pop("y", None)
        state.results["automl"] = automl_results
        state.complete_stage("automl")

        state.update("evaluation", 80, "Evaluating champion model...")
        if champion_model is not None and X is not None:
            eval_results = run_evaluation(
                champion_model, X, y, problem_type, automl_results["leaderboard"]
            )
            state.results["evaluation"] = eval_results
        else:
            state.results["evaluation"] = {"error": "No champion model available"}
        state.complete_stage("evaluation")

        state.update("explainability", 85, "Generating explainable AI insights...")
        if champion_model is not None and X is not None:
            xai_results = run_explainability(
                champion_model, X, y, problem_type, target_col
            )
            state.results["explainability"] = xai_results
        else:
            state.results["explainability"] = {"error": "No model for explanation"}
        state.complete_stage("explainability")

        state.update("anomaly", 90, "Running anomaly detection...")
        anomaly_results = run_anomaly_detection(df_engineered, target_col)
        state.results["anomaly"] = anomaly_results
        state.complete_stage("anomaly")

        state.update("strategy", 95, "Generating strategic intelligence report...")
        feature_importance = xai_results.get("feature_importance", []) if champion_model else []
        champion_name = automl_results.get("champion", {}).get("model", "N/A")

        strategy_results = run_strategic_analysis(
            feature_importance, target_col, problem_type, df_engineered,
            audit["data_quality_score"], audit["leakage_warnings"],
            anomaly_results.get("classification", {}), champion_name,
        )
        state.results["strategy"] = strategy_results
        state.complete_stage("strategy")

        state.update("complete", 100, "Pipeline complete!")
        state.status = "complete"
        state.end_time = time.time()
        state.complete_stage("complete")

    except Exception as e:
        state.status = "error"
        state.error = f"{type(e).__name__}: {str(e)}"
        state.end_time = time.time()
        traceback.print_exc()
