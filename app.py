import io
import json
import threading
import pandas as pd
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware

from engine.pipeline import PipelineState, run_full_pipeline, PIPELINE_STAGES

app = FastAPI(title="BUSINESS v5.0 — Autonomous BI & AutoML Command System")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

pipeline_state = PipelineState()
current_df = None


@app.post("/api/upload")
async def upload_csv(file: UploadFile = File(...)):
    global pipeline_state, current_df

    if not file.filename.endswith(".csv"):
        raise HTTPException(status_code=400, detail="Only CSV files are supported")

    contents = await file.read()
    try:
        df = pd.read_csv(io.BytesIO(contents))
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Failed to parse CSV: {str(e)}")

    if df.empty or df.shape[1] < 2:
        raise HTTPException(status_code=400, detail="Dataset must have at least 2 columns and 1 row")

    current_df = df
    pipeline_state = PipelineState()

    thread = threading.Thread(target=run_full_pipeline, args=(df, pipeline_state), daemon=True)
    thread.start()

    return {
        "message": "Pipeline started",
        "filename": file.filename,
        "rows": df.shape[0],
        "columns": df.shape[1],
        "stages": PIPELINE_STAGES,
    }


@app.get("/api/status")
async def get_status():
    return pipeline_state.to_dict()


@app.get("/api/results")
async def get_results():
    if pipeline_state.status == "idle":
        raise HTTPException(status_code=404, detail="No analysis has been run yet")

    safe_results = {}
    for key, value in pipeline_state.results.items():
        try:
            json.dumps(value, default=str)
            safe_results[key] = value
        except (TypeError, ValueError):
            safe_results[key] = str(value)

    return {
        "status": pipeline_state.status,
        "progress": pipeline_state.progress,
        "stages_completed": pipeline_state.stages_completed,
        "results": safe_results,
        "elapsed_seconds": round(
            (pipeline_state.end_time or __import__("time").time()) - pipeline_state.start_time, 1
        ) if pipeline_state.start_time else 0,
    }


@app.get("/api/stages")
async def get_stages():
    return {"stages": PIPELINE_STAGES}


@app.post("/api/chat")
async def chat(body: dict):
    question = body.get("question", "")
    if not question:
        raise HTTPException(status_code=400, detail="Question is required")

    if pipeline_state.status != "complete":
        return {
            "answer": "Please upload a dataset and wait for the analysis to complete before asking questions.",
            "status": pipeline_state.status,
        }

    results = pipeline_state.results
    context = results.get("context", {})
    audit = results.get("audit", {})
    automl = results.get("automl", {})
    evaluation = results.get("evaluation", {})
    strategy = results.get("strategy", {})

    target = context.get("target_column", "target")
    industry = context.get("industry", {}).get("industry", "General")
    problem = context.get("problem_type", "unknown")
    champion = automl.get("champion", {})
    quality = audit.get("data_quality_score", {})
    drivers = strategy.get("drivers", [])

    q_lower = question.lower()

    if any(w in q_lower for w in ["model", "champion", "best", "performance", "accuracy"]):
        metrics = evaluation.get("champion_metrics", {})
        translations = metrics.get("business_translations", {})
        answer_parts = [
            f"**Champion Model: {champion.get('model', 'N/A')}**",
            f"CV Score: {champion.get('cv_score', 0):.4f} ± {champion.get('cv_std', 0):.4f}",
            "",
            "**Business Translation:**",
        ]
        for metric, translation in translations.items():
            answer_parts.append(f"- {metric}: {translation}")
        answer = "\n".join(answer_parts)

    elif any(w in q_lower for w in ["driver", "feature", "important", "factor", "cause"]):
        answer_parts = [f"**Top Drivers of {target}:**", ""]
        for d in drivers[:5]:
            answer_parts.append(f"{d['rank']}. **{d['feature']}** — Impact: {d['impact_pct']:.1f}%")
        answer = "\n".join(answer_parts)

    elif any(w in q_lower for w in ["risk", "danger", "concern", "problem"]):
        risks = strategy.get("risk_register", [])
        answer_parts = ["**Risk Register:**", ""]
        for r in risks:
            answer_parts.append(f"- **{r['risk']}** [{r['probability']}]: {r['impact']}")
            answer_parts.append(f"  → Mitigation: {r['mitigation']}")
        answer = "\n".join(answer_parts)

    elif any(w in q_lower for w in ["recommend", "action", "should", "do", "next"]):
        recs = strategy.get("recommendations", {})
        answer_parts = ["**Immediate Actions (0–30 days):**", ""]
        for rec in recs.get("horizon_1", []):
            answer_parts.append(f"- **{rec['what']}**")
            answer_parts.append(f"  Why: {rec['why']}")
            answer_parts.append(f"  Expected outcome: {rec['outcome']}")
        answer = "\n".join(answer_parts)

    elif any(w in q_lower for w in ["data", "quality", "overview", "summary"]):
        structure = audit.get("structure", {})
        answer = (
            f"**Dataset Profile:**\n"
            f"- Industry: {industry}\n"
            f"- Rows: {structure.get('rows', 0):,} × Columns: {structure.get('columns', 0)}\n"
            f"- Memory: {structure.get('memory_mb', 0)} MB\n"
            f"- Data Quality Score: {quality.get('overall', 0)}/100\n"
            f"  - Completeness: {quality.get('completeness', 0)}/100\n"
            f"  - Consistency: {quality.get('consistency', 0)}/100\n"
            f"  - Accuracy: {quality.get('accuracy', 0)}/100\n"
            f"- ML Problem: {problem.replace('_', ' ').title()}\n"
            f"- Target: {target}"
        )

    elif any(w in q_lower for w in ["anomal", "outlier", "unusual"]):
        anomaly = results.get("anomaly", {})
        clf = anomaly.get("classification", {})
        answer = (
            f"**Anomaly Detection Summary:**\n"
            f"- Risk Level: {clf.get('risk_level', 'N/A')}\n"
            f"- Isolation Forest: {anomaly.get('isolation_forest', {}).get('count', 0)} anomalies detected\n"
            f"- LOF: {anomaly.get('local_outlier_factor', {}).get('count', 0)} anomalies detected\n"
            f"- Recommendation: {clf.get('recommendation', 'N/A')}"
        )

    else:
        answer = (
            f"**Analysis Summary for {industry} Dataset:**\n\n"
            f"This {structure.get('rows', 0):,}-row dataset targets **{target}** "
            f"as a **{problem.replace('_', ' ')}** problem.\n\n"
            f"Champion model **{champion.get('model', 'N/A')}** achieved "
            f"CV score of {champion.get('cv_score', 0):.4f}.\n\n"
            f"Top driver: **{drivers[0]['feature'] if drivers else 'N/A'}** "
            f"({drivers[0]['impact_pct']:.0f}% impact).\n\n"
            f"Try asking about: models, drivers, risks, recommendations, data quality, or anomalies."
        ) if drivers else (
            f"Analysis complete for {industry} dataset. "
            f"Try asking about: models, drivers, risks, recommendations, data quality, or anomalies."
        )

    return {"answer": answer, "status": "complete"}


app.mount("/", StaticFiles(directory="static", html=True), name="static")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
