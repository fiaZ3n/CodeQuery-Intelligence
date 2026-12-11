# CodeQuery Intelligence

**CodeQuery Intelligence** is a university-level Natural Language Processing (NLP) web application that classifies programming questions into seven categories and retrieves the top-5 most similar existing questions using real Stack Overflow data, scikit-learn / Sentence-BERT models, a FastAPI + SQLite backend, and a React + TypeScript frontend styled with the **Glassy Lunar** design system.

---

## Project Structure

```text
NLP/
├── backend/                  # FastAPI REST API, SQLite persistence, inference services
│   ├── config.py             # Centralized Pydantic settings
│   ├── database.py           # SQLite schema and query repository
│   ├── main.py               # FastAPI routes (/api/v1/*), CORS, error handlers
│   ├── schemas.py            # Request/response Pydantic models
│   └── services.py           # ClassificationService & DuplicateDetectionService
├── nlp/                      # Offline NLP pipelines & shared preprocessing
│   ├── categories.py         # 7-category taxonomy and deterministic tag/text mapping
│   ├── preprocess.py         # Safe HTML stripping & code-token-preserving normalization
│   ├── data/
│   │   ├── ingest.py         # Stack Exchange API v2.3 & XML dump ingestion
│   │   ├── validate.py       # Schema, ID, missingness, and duplicate-link validation
│   │   ├── split.py          # Union-Find group-aware stratified 70/15/15 splitting
│   │   └── pipeline.py       # Controlled CLI dataset pipeline + SQLite sync
│   ├── classification/
│   │   └── train.py          # TF-IDF + NB / LogReg / Linear SVM training & evaluation
│   └── retrieval/
│       ├── tfidf_index.py    # TF-IDF + Cosine Similarity indexing & threshold tuning
│       └── sbert_index.py    # Optional Sentence-BERT + Cosine Similarity evaluation
├── frontend/                 # React + TypeScript UI served & built via pure Node.js
│   ├── server.mjs            # Pure Node.js (node:http) static UI server & /api proxy
│   ├── scripts/              # Node.js build (esbuild) and node:test runner
│   └── src/
│       ├── api/client.ts     # Typed REST API client
│       ├── components/       # AppShell, GlassCard, StateBanner
│       ├── pages/            # Analyze Code & Overview pages
│       ├── styles/           # Glassy Lunar CSS tokens & responsive styles
│       └── test/App.test.tsx # Node.js (node:test) + Testing Library UI suite
├── tests/                    # Pytest suite (preprocessing, pipeline, API, models, E2E)
├── data/                     # Raw CSVs, processed splits, and SQLite DB (`codequery.db`)
├── artifacts/                # Versioned classification & retrieval artifacts
├── docs/                     # Architecture & Final Evaluation Report
├── requirements.txt          # Python dependencies
└── pyproject.toml            # Pytest configuration
```

---

## Quick Start

### 1. Python Environment

```bash
python3 -m venv .venv
.venv/bin/pip install --upgrade pip
.venv/bin/pip install -r requirements.txt
```

### 2. Controlled Data & Model Pipeline (CLI)

Dataset import and model training run strictly via CLI scripts:

```bash
# Ingest real Stack Overflow questions & duplicate pairs via Stack Exchange API v2.3
.venv/bin/python -m nlp.data.pipeline --source api --version so-api-v1 --pages-per-tag 2

# Or process an already-downloaded Stack Exchange XML dump:
# .venv/bin/python -m nlp.data.pipeline --source xml --posts-xml path/to/Posts.xml --post-links-xml path/to/PostLinks.xml

# Train & evaluate TF-IDF + NB / Logistic Regression / Linear SVM
.venv/bin/python -m nlp.classification.train --version 1.0.0

# Build & evaluate TF-IDF + Cosine Similarity retrieval index
.venv/bin/python -m nlp.retrieval.tfidf_index --version 1.0.0

# Optional: evaluate Sentence-BERT + Cosine Similarity
HF_HUB_DISABLE_XET=1 .venv/bin/python -m nlp.retrieval.sbert_index --version 1.0.0
```

### 3. Run Locally (Development Mode)

```bash
./start.sh
```

Or in two terminals:

```bash
.venv/bin/uvicorn backend.main:app --host 127.0.0.1 --port 8000 --reload
cd frontend && npm run dev
```

Open `http://127.0.0.1:5173` (Node.js `server.mjs` serves the built UI and proxies `/api` requests to `http://127.0.0.1:8000`).
FastAPI interactive OpenAPI docs are available at `http://127.0.0.1:8000/docs`.

### 4. Run as a Single Production Server (or Cloud Host)

When the frontend is built (`cd frontend && npm run build`), FastAPI automatically serves the React UI at `/` alongside `/api/v1/*`:

```bash
cd frontend && npm run build && cd ..
.venv/bin/uvicorn backend.main:app --host 0.0.0.0 --port 8000
```

Open `http://127.0.0.1:8000` (single process, single URL).

### 5. Cloud Hosting Options

- **Render (Free Docker Web Service via [render.yaml](render.yaml)):**
  1. Push the repository to GitHub (`artifacts/code_algorithms/active/*.joblib` is whitelisted in `.gitignore` so the 5.3 MB trained code-only model deploys automatically).
  2. On Render, choose **New + -> Blueprint** (or **Web Service -> Docker**) and connect the GitHub repository.
  3. Render builds [Dockerfile](Dockerfile) and checks `/api/v1/health`.
- **Docker (Any VPS / Railway / Fly.io / Hugging Face Spaces Docker):**
  ```bash
  docker build -t codequery-intelligence .
  docker run -p 8000:8000 codequery-intelligence
  ```
  *(For Hugging Face Spaces Docker, set `app_port: 8000` in your Space README frontmatter or pass `-e PORT=7860`.)*

---

## API Endpoints

- `GET /api/v1/health` — Database, active classifier, code-only algorithm model, and retrieval index status
- `POST /api/v1/analyze-code` — Preprocess raw source code (comment stripping, no execution) and predict multi-label Algorithms & Techniques
- `POST /api/v1/analyze` — Preprocess, classify, retrieve top-5 similar questions, and persist history
- `GET /api/v1/metrics` — Overview statistics and Model Lab experimental reports
- `POST /api/v1/feedback` — Persist user feedback on predictions

---

## Running Tests

```bash
# Backend & NLP tests
.venv/bin/pytest -v

# Frontend build & unit/component tests
cd frontend && npm run build && npm test
```
