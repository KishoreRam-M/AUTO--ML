# BUSINESS v5.0 — Autonomous BI & AutoML Command System

[![FastAPI](https://img.shields.io/badge/FastAPI-0.115.0-009688.svg?style=flat&logo=fastapi)](https://fastapi.tiangolo.com/)
[![Python](https://img.shields.io/badge/Python-3.10+-3776AB.svg?style=flat&logo=python&logoColor=white)](https://www.python.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.5.1-F7931E.svg?style=flat&logo=scikit-learn)](https://scikit-learn.org/)
[![XGBoost](https://img.shields.io/badge/XGBoost-2.1.0-239120.svg?style=flat)](https://xgboost.ai/)
[![LightGBM](https://img.shields.io/badge/LightGBM-4.5.0-2D8CFF.svg?style=flat)](https://lightgbm.readthedocs.io/)
[![CatBoost](https://img.shields.io/badge/CatBoost-1.2.5-FFCC00.svg?style=flat)](https://catboost.ai/)
[![SHAP](https://img.shields.io/badge/SHAP-0.45.1-4B0082.svg?style=flat)](https://shap.readthedocs.io/)

An enterprise-grade, fully autonomous Business Intelligence and AutoML platform designed to ingest raw dataset CSVs, automatically infer domain context, audit data quality, execute hyper-optimized model training with ensembling, generate Explainable AI (SHAP) breakdowns, detect anomalies, and produce executive strategic recommendations — all without requiring manual configuration.

---

## 🌟 Key Capabilities

- 🤖 **Zero-Config Context Inference**: Automatically infers industry domain, target column, ML problem type (Classification/Regression), and primary business metric.
- 🔍 **Deep Data Intelligence Audit**: Multi-dimensional quality scoring (Completeness, Consistency, Accuracy, Uniqueness), target leakage detection ($|r| > 0.95$), and signal strength ranking.
- ⚡ **Autonomous Feature Engineering**: Dynamic ratio creation, log transformations for skewed variables, row-level statistical aggregations, variance thresholding, and mutual information ranking.
- 🏆 **Multi-Model AutoML & Ensembling**: Dynamic model zoo execution (LightGBM, XGBoost, CatBoost, Random Forest, Extra Trees, SVM, MLP, Gradient Boosting) coupled with Optuna Bayesian hyperparameter optimization and Voting/Stacking Ensembles.
- 🧠 **Explainable AI (SHAP & Feature Importance)**: Board-level model explainability with top driver impact analyses and decision rationales.
- 🛡️ **Tri-Layer Anomaly Detection**: Isolation Forest, Local Outlier Factor (LOF), and statistical Z-score/IQR consensus anomaly identification.
- 📊 **Strategic Intelligence Generator**: Synthesizes analysis into driver hierarchies, customer/data segmentations, opportunity matrices, 3-horizon strategic timelines, and production deployment blueprints.
- 💬 **Conversational BI Interface**: Natural language Q&A engine powered by session analytical context.

---

## 🏗️ Architecture & Pipeline Flow

The platform operates on a **Session-Scoped Async Pipeline Architecture** where each uploaded dataset spawns an independent, non-blocking execution thread managed by a sequential 10-stage Directed Acyclic Graph (DAG):

```mermaid
graph TD
    A["CSV Upload<br/><b>POST /api/upload</b>"] -->|"pd.read_csv()"| B["Raw DataFrame"]
    B --> C["<b>1. Context Engine</b><br/>Industry Fingerprinting & Target Detection"]
    C --> D["<b>2. Data Intelligence Audit</b><br/>Quality Score & Leakage Check"]
    D --> E["<b>3. Exploratory Data Analysis</b><br/>Distributions & Correlation Matrices"]
    D --> F["<b>4. Intelligent Preprocessing</b><br/>Context Imputation & Frequency/OHE Encoding"]
    F --> G["<b>5. Feature Engineering</b><br/>Ratio Creation & Mutual Info Pruning"]
    G --> H["<b>6. AutoML Zoo & Ensemble</b><br/>Multi-Model Training & Optuna HPO"]
    H --> I["<b>7. Model Evaluation</b><br/>Multi-Criteria Champion Scoring"]
    H --> J["<b>8. Explainable AI</b><br/>SHAP Breakdown & Executive Summary"]
    G --> K["<b>9. Anomaly Engine</b><br/>Isolation Forest + LOF Consensus"]
    J & K & D --> L["<b>10. Strategic Intelligence</b><br/>McKinsey-Grade Executive Report"]
    L --> M["<b>PipelineState Store</b><br/>In-Memory Session Map"]
    M -->|"GET /api/results"| N["<b>Interactive Dashboard</b><br/>Dark-Themed SPA"]
```

---

## 📁 Repository Structure

```
Auto-ML/
├── app.py                     # FastAPI server, REST API endpoints, session router
├── requirements.txt           # Python dependencies
├── codebase_documentation.md  # Detailed technical architectural documentation
├── task.md                    # Project build task roadmap & checklist
├── test_concurrent.py        # Concurrency & session stress testing script
├── engine/                    # Core AutoML & Analytics Modules
│   ├── __init__.py
│   ├── anomaly_engine.py      # Tri-layer anomaly detection algorithm
│   ├── automl_engine.py       # Model zoo, cross-validation, ensembling, Optuna HPO
│   ├── context_engine.py      # Domain inference, target detection, problem classification
│   ├── data_audit.py          # Quality scoring, target leakage check, signal ranking
│   ├── eda_engine.py          # Summary statistics, distributions, correlations
│   ├── evaluation.py         # Business metric translation & champion scoring matrix
│   ├── explainer.py           # SHAP tree/kernel explainer & natural language summaries
│   ├── feature_engine.py      # Dynamic feature generation, transformation, MI filtering
│   ├── pipeline.py            # Sequential pipeline orchestrator & Threaded State
│   ├── preprocessor.py        # Imputation, frequency/one-hot encoding, class balancing
│   └── strategist.py          # Executive report generator, timelines, & blueprints
└── static/                    # Frontend SPA
    ├── index.html             # Command center single-page layout
    ├── index.css              # Glassmorphic dark design system & responsive styling
    └── app.js                 # AJAX polling, Plotly chart rendering, UI state controller
```

---

## ⚙️ Core Engine Modules

| Module | Responsibilities | Key Outputs |
| :--- | :--- | :--- |
| **`context_engine.py`** | Scans dataset schema & values against 8 industry keyword dictionaries; auto-selects target column and ML task type. | Domain context, target column, task type (`classification`/`regression`). |
| **`data_audit.py`** | Computes 4-dimension quality score (0-100), flags target leakage ($|r| > 0.95$), identifies column roles (ID, Target, Feature, Drop). | Data quality score, leakage warnings, column profiling breakdown. |
| **`eda_engine.py`** | Calculates univariate statistics, correlation matrices, and feature-target relationship distributions. | Correlation heatmaps, target distribution stats, bivariate plot specs. |
| **`preprocessor.py`** | Handles missing value imputation (median for skewed, mean for normal), adaptive encoding, and class imbalance checks. | Preprocessed feature matrices, encoding mapping manifests. |
| **`feature_engine.py`** | Generates domain ratio features, row aggregates, log transforms, and computes Mutual Information importance. | Feature importance rankings, engineered feature matrix. |
| **`automl_engine.py`** | Trains up to 10 ML models, builds soft/hard Voting Ensembles, and runs Optuna Bayesian tuning. | Leaderboard metrics, trained model artifacts, HPO trial logs. |
| **`evaluation.py`** | Calculates weighted champion score across accuracy (35%), robustness (20%), explainability (20%), latency (10%), calibration (10%), maintenance (5%). | Champion model declaration, metric comparative matrices. |
| **`explainer.py`** | Runs SHAP feature attribution and converts raw SHAP values into board-ready natural language explanations. | Global SHAP values, executive narrative summaries. |
| **`anomaly_engine.py`** | Combines Isolation Forest, LOF, and Z-score/IQR methods to flag high-risk record anomalies. | Anomaly scores, risk classification distribution. |
| **`strategist.py`** | Synthesizes all analytical outputs into McKinsey-style recommendations, horizon roadmap, and deployment blueprints. | Executive recommendation matrices, strategic roadmaps. |

---

## 🚀 Getting Started

### Prerequisites

- Python 3.10 or higher
- `pip` package manager

### 1. Clone & Setup Workspace

```bash
cd "c:/Project Hub/Auto-ML"
```

### 2. Install Dependencies

Install the required Python packages specified in `requirements.txt`:

```bash
pip install -r requirements.txt
```

### 3. Launch the Server

Start the FastAPI application with Uvicorn:

```bash
uvicorn app:app --reload --host 0.0.0.0 --port 8000
```

Alternatively, run directly via Python:

```bash
python app.py
```

### 4. Access the Dashboard

Open your web browser and navigate to:
```
http://localhost:8000
```

---

## 📡 REST API Reference

| Endpoint | Method | Description |
| :--- | :--- | :--- |
| `POST /api/upload` | `POST` | Upload a raw `.csv` file. Initializes a multi-tenant session and launches pipeline on a daemon thread. |
| `GET /api/status?session_id={id}` | `GET` | Polling endpoint for real-time pipeline execution progress, current stage, and elapsed time. |
| `GET /api/results?session_id={id}` | `GET` | Retrieve complete analytical results, charts, leaderboard data, and strategic reports. |
| `GET /api/stages` | `GET` | Retrieve the pipeline stage manifest and progress weights. |
| `POST /api/chat` | `POST` | Query conversational BI interface against session findings. |

### Example API Request (Upload CSV)

```bash
curl -X POST "http://localhost:8000/api/upload" \
  -H "accept: application/json" \
  -H "Content-Type: multipart/form-data" \
  -F "file=@your_dataset.csv"
```

**Response:**
```json
{
  "message": "Pipeline started",
  "session_id": "c1f7b8a0-3d92-4f1e-8e8e-123456789abc",
  "filename": "your_dataset.csv",
  "rows": 1000,
  "columns": 15,
  "stages": [...]
}
```

---

## 🧪 Testing & Verification

Run concurrent session validation to verify multi-tenant isolation and pipeline stability:

```bash
python test_concurrent.py
```

---

## 📄 License

This project is licensed under the MIT License — see the repository files for details.
