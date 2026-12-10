# CodeQuery Intelligence — Experimental Evaluation & Final Report

## 1. Dataset Summary (`so-api-v1`)

- **Source:** Stack Exchange API v2.3 (`stackoverflow`)
- **Imported & Validated Questions:** 2,699 real programming questions (0 invalid records, 0 missing required fields)
- **Verified Duplicate Relationships:** 581 edges (0 orphan links)
- **Category Labeling:** 2,390 labeled across 7 categories; 309 unmapped; 122 flagged as ambiguous
- **Leakage-Free Group-Aware Splits:**
  - `train.csv`: 1,670 questions (270 within-split duplicate edges)
  - `validation.csv`: 360 questions (60 within-split duplicate edges)
  - `test.csv`: 360 questions (58 within-split duplicate edges)
  - **Cross-split duplicate edges:** 0

---

## 2. Classification Results (Held-Out Test Split, N = 360)

All TF-IDF vectorizers (`ngram_range=(1, 2)`, `min_df=2`, `max_features=30000`, `sublinear_tf=True`, technical token pattern preserving `C++`, `C#`, `vector<int>`, `!=`, `++`) were fitted on `train.csv` only. Hyperparameters were selected on `validation.csv` by Macro F1, and the winning model (**TF-IDF + Linear SVM**) was selected strictly from validation performance (`81.87%` Macro F1).

| Model | Best Config (Val) | Test Accuracy | Macro Precision | Macro Recall | Macro F1 | Weighted F1 |
|---|---|---:|---:|---:|---:|---:|
| TF-IDF + Multinomial Naive Bayes | `alpha=0.1` | 71.94% | 83.90% | 61.61% | 65.86% | 69.91% |
| TF-IDF + Logistic Regression | `C=2.0` | 79.72% | 79.17% | 78.91% | 78.55% | 79.85% |
| **TF-IDF + Linear SVM (Active)** | `C=1.0` | **81.67%** | **82.57%** | **79.93%** | **80.86%** | **81.65%** |

*Observation:* Linear SVM outperformed Multinomial Naive Bayes (+15.00% Macro F1) and Logistic Regression (+2.31% Macro F1) on the held-out test set. Because `LinearSVC` outputs raw decision margins rather than calibrated probabilities, live `/api/v1/analyze` responses intentionally report `confidence_supported=false` rather than fabricating probability scores.

---

## 3. Duplicate Detection Results (Held-Out Test Split, 120 Duplicate Queries, K = 5)

| Method | Representation | Precision@5 | Recall@5 | F1 @ Validated Threshold | Validated Threshold | Avg Index Latency (ms) |
|---|---|---:|---:|---:|---:|---:|
| TF-IDF + Cosine Similarity | TF-IDF (train vocab) | 14.67% | 65.14% | 31.28% | 0.200 | 2.30 |
| Sentence-BERT + Cosine Similarity | `all-MiniLM-L6-v2` (384-d) | 20.00% | 86.11% | 56.90% | 0.700 | 1.11 |

*Note on Retrieval Latency:* Sentence-BERT latency (`1.11 ms`) measures cosine similarity search over precomputed 384-d corpus embeddings (excluding query encoding time), whereas TF-IDF (`2.30 ms`) includes sparse query vectorization.

---

## 4. Methodological Limitations

1. **Silver/Heuristic Category Labels:** Stack Overflow does not provide native 7-class category ground truth; labels were derived deterministically from tags and textual cues (`nlp/categories.py`), meaning classifier accuracy reflects alignment with that taxonomy rather than manual human annotation.
2. **Incomplete Negative Labels in Duplicate Retrieval:** Unlinked Stack Overflow question pairs are not guaranteed to be verified non-duplicates. Precision@5 and thresholded F1 therefore act as conservative lower bounds against known closed-as-duplicate links, and cosine similarity is never presented as a duplicate probability.
3. **Class Imbalance:** `Syntax & Compilation` has fewer samples than `Language & API Usage`, contributing to lower recall on minority classes in Naive Bayes before class-balanced linear models (`LinearSVC` / `LogisticRegression`) improved minority recall.
