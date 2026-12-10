# Architecture & Engineering Design — CodeQuery Intelligence

## 1. System Overview

CodeQuery Intelligence separates offline data preparation and ML training from online FastAPI inference and persistence:

1. **Offline Data Pipeline (`nlp/data/`)**: Ingests real Stack Overflow questions and verified duplicate links (`Posts.xml` / `PostLinks.xml` or Stack Exchange API v2.3), validates schema and IDs, strips HTML safely while preserving code tokens (`C++`, `C#`, `vector<int>`, `!=`, `++`, `segmentation fault`), maps questions deterministically to the 7-category taxonomy, and produces leakage-free 70/15/15 train/validation/test splits.
2. **Offline Model Development (`nlp/classification/`, `nlp/retrieval/`)**:
   - Fits TF-IDF vectorizers strictly on the `train` split.
   - Tunes hyperparameters and similarity thresholds strictly on the `validation` split.
   - Evaluates once on the held-out `test` split and persists versioned artifacts (`artifacts/classification/<version>/`, `artifacts/retrieval/<version>/`).
3. **Database Layer (`backend/database.py`)**: SQLite stores `questions`, `duplicate_relationships`, `analysis_history`, `similarity_results`, `user_feedback`, `dataset_versions`, `model_metadata`, and `evaluation_results` independently of NLP computation.
4. **Backend API (`backend/main.py`, `backend/services.py`)**: FastAPI loads versioned artifacts at startup. If artifacts are absent, `/api/v1/analyze` returns `503 Service Unavailable` rather than fabricating predictions. Confidence scores are omitted (`confidence_supported=false`) when the active model (`LinearSVC`) does not produce calibrated probabilities.
5. **Frontend (`frontend/`)**: React + TypeScript SPA adhering to the **Glassy Lunar** theme (`frontend.md`). Keeps navigation persistently mounted across Overview, Analyze Question, Question Library, Model Lab, and Dataset & Pipeline.

---

## 2. Leakage-Free Group-Aware Splitting

In `nlp/data/split.py`:
- Verified duplicate relationships (`duplicate_relationships.csv`) form an undirected graph over `question_id`s.
- A Union-Find structure assigns each connected component of duplicates the same `duplicate_group_id`.
- `StratifiedGroupKFold` partitions groups across `train`, `validation`, and `test` (~70% / 15% / 15%) while preserving category balance and guaranteeing zero cross-split duplicate edges (`cross_split_duplicate_edges == 0`).

---

## 3. Category Mapping Strategy

In `nlp/categories.py`:
- Because Stack Overflow tags include broad language tags (`python`, `c++`, `java`) that do not imply a single problem category, mapping combines specific tag rules (`TAG_CATEGORY_RULES`) with explicit title/body cues (`TEXT_CUES`).
- Questions with zero category evidence remain unmapped (`unmapped_questions.csv`) rather than being assigned arbitrary labels, and competing top scores are logged (`ambiguous_questions.csv`).

---

## 4. Security & Reliability Controls

- **No code execution:** Submitted programming snippets are treated strictly as text; no `eval`, `exec`, or subprocess execution occurs on user input.
- **Input bounds:** `AnalyzeRequest` enforces title length `[5, 300]`, description length `[15, 10000]`, and max `10` tags.
- **Controlled training/ingestion:** No public HTTP endpoints accept file uploads or trigger model retraining; ingestion and training are restricted to CLI execution.
- **CORS:** Restricted to configured local frontend origins (`localhost:5173`, `127.0.0.1:5173`).
- **Explicit errors:** Database failures and missing model artifacts return HTTP `503`; invalid inputs return `422`; unknown resources return `404`.
