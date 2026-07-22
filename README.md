# VelBot AI — Admissions Counselor 🎓🚀

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115+-009688.svg)](https://fastapi.tiangolo.com/)
[![CrewAI](https://img.shields.io/badge/CrewAI-0.80+-FF4B4B.svg)](https://crewai.com)
[![React 19](https://img.shields.io/badge/React-19.2+-61DAFB.svg)](https://react.dev/)
[![Vite](https://img.shields.io/badge/Vite-8.0+-646CFF.svg)](https://vitejs.dev/)

**VelBot AI** is a production-grade, hybrid-accelerated AI Admissions Counselor designed for **Vel Tech Multi Tech Engineering College**. It delivers real-time, context-aware, multilingual voice and text guidance to prospective students, leveraging a decoupled pre-processing pipeline, single-agent CrewAI orchestrations, Gemini-powered LLMs, and multi-tier semantic caching.

---

## 🌟 Key Features

* 🤖 **CrewAI Single-Agent Architecture:** Highly focused counselor agent executing targeted persuasion directives without pipeline bloat.
* 🗣️ **Voice & Audio Integration:**
  * **Speech-to-Text (STT):** Local high-accuracy transcription powered by [`faster-whisper`](https://github.com/SYSTRAN/faster-whisper).
  * **Text-to-Speech (TTS):** Natural neural audio generation via [`edge-tts`](https://github.com/rany2/edge-tts) featuring expressive voices (`en-IN-NeerjaExpressive`, `ta-IN-Pallavi`), with fallback support.
* 🌐 **Multilingual & Code-Switching Support:** Native handling for English, Tamil, and Tanglish (Tamil written in Latin script), with automatic translation into unified context.
* ⚡ **Ultra-Fast Two-Tier Caching:**
  * **L1 Exact Cache:** Instant response for exact query duplicates (~0 ms).
  * **L2 Semantic Cache:** Cosine similarity search using `sentence-transformers` embeddings to avoid redundant LLM invocations.
* 🎯 **Persuasion & Intent Engine:** Intelligent intent classification and dynamic persuasion directives (*Dream Building*, *Social Proof*, *FOMO*, *Relationship*).
* ⚡ **Intel PyTorch Optimization:** Hardware-level thread cap and OpenMP runtime optimization (`intel_setup.py`) for low-latency CPU inferencing.
* 🎨 **Modern React 19 Frontend:** Sleek, responsive web UI built with React 19, Vite, Lucide icons, and real-time audio playback controls.

---

## 🏗️ System Architecture

VelBot utilizes a 13-stage decoupled pipeline designed for minimum latency and high precision:

```
[ User Query (Text / Voice) ]
            │
            ▼
┌──────────────────────────────────────┐
│  FastAPI Backend (server/app.py)     │
└──────────────────┬───────────────────┘
                   │
  1. Language Detection (English / Tamil / Tanglish)
  2. Tamil/Tanglish ➔ English Translation (Gemini, cached)
  3. Query Normalization & Intent Classification
  4. Personalization & Name Extraction
  5. Persuasion Strategy Selection
                   │
                   ▼
     ┌───────────────────────────┐
     │   L1 Exact Cache Lookup   ├────── (Hit: Instant Return ~0ms)
     └─────────────┬─────────────┘
                   │ Miss
                   ▼
     ┌───────────────────────────┐
     │ L2 Semantic Cache Lookup  ├────── (Hit: Cosine Similarity ~30ms)
     └─────────────┬─────────────┘
                   │ Miss
                   ▼
  6. Domain Knowledge Routing
  7. CrewAI Execution (Gemini LLM + Knowledge Retrieval Tools)
  8. Write Response to L1 & L2 Caching Layers
                   │
                   ▼
┌──────────────────────────────────────┐
│ Edge-TTS Audio Generation (.mp3)     │
└──────────────────┬───────────────────┘
                   │
                   ▼
   [ Response (Text + Audio Stream) ]
```

Detailed architectural documentation is available at [`docs/architecture.md`](docs/architecture.md).

---

## 📁 Repository Structure

```
Veltech_Bot/
├── server/                    # FastAPI Backend & Core Engine
│   ├── app.py                 # Application routes & pipeline orchestrator
│   ├── config.py              # Global configuration & strategies
│   ├── cache/                 # L1 Exact & L2 Semantic Cache implementations
│   ├── crew/                  # CrewAI agents, tasks, and tool bindings
│   ├── llm/                   # Gemini API wrapper & translation handlers
│   ├── pipeline/              # Language detection, intent scoring & normalizer
│   ├── rag/                   # Embeddings generator & knowledge base loaders
│   ├── stt.py                 # Faster-Whisper Speech-to-Text handler
│   ├── tts.py                 # Edge-TTS Text-to-Speech audio synthesizer
│   └── thermal_monitor.py     # CPU thermal & resource monitoring background service
├── frontend/                  # React 19 + Vite Frontend Web App
│   ├── src/                   # React components & UI state management
│   ├── public/                # Static assets & public resources
│   ├── package.json           # Frontend dependency declarations
│   └── vite.config.js         # Vite build configuration
├── knowledge/                 # Admissions knowledge base (JSON records)
├── docs/                      # Technical documentation
│   ├── architecture.md        # System architecture deep dive
│   └── setup.md               # Detailed installation & configuration guide
├── main.py                    # Production server entry point
├── run.py                     # Development server entry point (with auto-reload)
├── intel_setup.py             # Intel hardware optimization initializer
├── pyproject.toml             # Python dependencies & metadata (`uv` compatible)
└── README.md                  # Project overview & documentation
```

---

## 🛠️ Tech Stack

### **Backend & Core AI**
* **Framework:** Python 3.10+, [FastAPI](https://fastapi.tiangolo.com/), [Uvicorn](https://www.uvicorn.org/)
* **AI Agent Framework:** [CrewAI 0.80+](https://crewai.com)
* **LLM Provider:** Google Gemini API (`google-genai`)
* **Embeddings & Vector Search:** `sentence-transformers` (`all-MiniLM-L6-v2`), LanceDB, BM25 (`rank-bm25`)
* **Voice Processing:** `faster-whisper` (STT), `edge-tts` (TTS)
* **Package Manager:** [`uv`](https://github.com/astral-sh/uv)

### **Frontend**
* **Framework:** React 19, Vite
* **UI & Styling:** Modern CSS, [Lucide React](https://lucide.dev/) icons, React Markdown

---

## 🚀 Quick Start Guide

### Prerequisites
* **Python:** `>= 3.10`
* **Node.js:** `>= 18.0` (for frontend development)
* **Package Manager:** `uv` (`pip install uv`)
* **Gemini API Key:** Obtainable from [Google AI Studio](https://aistudio.google.com/)

### 1. Installation

Clone the repository and install backend dependencies:

```bash
git clone https://github.com/KishoreRam-M/Veltech_Bot.git
cd Veltech_Bot

# Install Python dependencies using uv
uv sync
```

### 2. Environment Configuration

Create a `.env` file in the root directory:

```env
GEMINI_API_KEY=your_gemini_api_key_here
NUM_THREADS=4
INTEROP_THREADS=2
```

### 3. Launching the Backend

**Development Mode (Hot Reloading):**
```bash
python run.py
```

**Production Mode:**
```bash
python main.py
```
*The backend server will start at `http://localhost:8000`.*

### 4. Launching the Frontend (Optional for standalone dev)

```bash
cd frontend
npm install
npm run dev
```
*The frontend development server will start at `http://localhost:5173`.*

---

## 🔌 API Endpoints Reference

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/` | Serves the single-page web UI interface |
| `GET` | `/api/health` | Health check status and service verification |
| `POST` | `/api/chat` | Main REST chat endpoint (supports text query, session state & language pref) |
| `POST` | `/api/stt` | Audio file upload endpoint for Speech-to-Text transcription |
| `POST` | `/api/tts` | Text synthesis endpoint generating downloadable `.mp3` audio |
| `WS` | `/ws/chat` | Real-time WebSocket connection for streaming chat sessions |

---

## 📚 Documentation & Guides

* 🏗️ **[System Architecture](docs/architecture.md):** In-depth breakdown of the 13-stage execution pipeline, caching strategies, and domain router.
* ⚙️ **[Setup & Installation Guide](docs/setup.md):** Complete guide to setting up environments, hardware tweaks, and production deployment.
* 💻 **[Frontend README](frontend/README.md):** Component hierarchy and frontend development workflow.

---

## 🤝 Contributing

Contributions, issues, and feature requests are welcome! Feel free to check the [issues page](https://github.com/KishoreRam-M/Veltech_Bot/issues).

---

## 📜 License

Distributed under the MIT License. See `LICENSE` for more details.

*Built with ❤️ for Vel Tech Multi Tech Engineering College.*
