"""TF-IDF + Cosine Similarity indexing, validation threshold tuning, and test evaluation."""

from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime, timezone
import json
import logging
from pathlib import Path
import shutil
import time
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from backend.config import settings
from backend.database import SQLiteRepository
from nlp.preprocess import TECHNICAL_TOKEN_PATTERN

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger("codequery.retrieval")


def _build_adj(duplicates_df: pd.DataFrame) -> dict[int, set[int]]:
    adj: dict[int, set[int]] = defaultdict(set)
    for row in duplicates_df.itertuples(index=False):
        s = int(row.source_question_id)
        t = int(row.target_question_id)
        if s != t:
            adj[s].add(t)
            adj[t].add(s)
    return adj


def _evaluate_retrieval_split(
    *,
    query_ids: list[int],
    query_texts: list[str],
    vectorizer: TfidfVectorizer,
    corpus_ids: list[int],
    corpus_matrix: Any,
    dup_adj: dict[int, set[int]],
    k: int = 5,
    thresholds: list[float] | None = None,
) -> dict[str, Any]:
    """Evaluate Precision@K, Recall@K, latency, and thresholded F1 on verified duplicates.

    Note: Unlinked question pairs are not guaranteed to be verified non-duplicates;
    precision and F1 therefore represent conservative lower bounds against known links.
    """
    corpus_id_to_idx = {qid: idx for idx, qid in enumerate(corpus_ids)}
    eligible_queries: list[tuple[int, str, set[int]]] = []
    for qid, text in zip(query_ids, query_texts):
        neighbors = dup_adj.get(qid, set()) & set(corpus_ids)
        if neighbors:
            eligible_queries.append((qid, text, neighbors))

    if not eligible_queries:
        return {
            "evaluated_queries": 0,
            "k": k,
            "precision_at_k": None,
            "recall_at_k": None,
            "f1_at_threshold": None,
            "validated_threshold": None,
            "avg_retrieval_latency_ms": None,
            "notes": "No verified duplicate queries present in this split.",
        }

    precisions: list[float] = []
    recalls: list[float] = []
    latencies_ms: list[float] = []
    pair_scores: list[tuple[float, int]] = []

    for qid, text, true_neighbors in eligible_queries:
        t0 = time.perf_counter()
        q_vec = vectorizer.transform([text])
        sims = cosine_similarity(q_vec, corpus_matrix).ravel()
        # Exclude self-match
        self_idx = corpus_id_to_idx.get(qid)
        if self_idx is not None:
            sims[self_idx] = -1.0

        top_indices = np.argsort(-sims)[:k]
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

        retrieved_ids = [corpus_ids[int(i)] for i in top_indices if sims[int(i)] > 0.0]
        hits = sum(1 for rid in retrieved_ids if rid in true_neighbors)
        precisions.append(hits / k)
        recalls.append(hits / len(true_neighbors))

        for idx in top_indices:
            sc = float(sims[int(idx)])
            if sc >= 0.0:
                rid = corpus_ids[int(idx)]
                pair_scores.append((sc, 1 if rid in true_neighbors else 0))

    threshold_grid = thresholds or [round(0.10 + 0.05 * i, 2) for i in range(13)]
    best_thresh = threshold_grid[0]
    best_f1 = -1.0

    for thr in threshold_grid:
        tp = sum(1 for sc, lbl in pair_scores if sc >= thr and lbl == 1)
        fp = sum(1 for sc, lbl in pair_scores if sc >= thr and lbl == 0)
        fn = sum(1 for sc, lbl in pair_scores if sc < thr and lbl == 1)
        if tp == 0:
            f1 = 0.0
        else:
            p = tp / (tp + fp)
            r = tp / (tp + fn)
            f1 = 2 * p * r / (p + r)
        if f1 > best_f1:
            best_f1 = f1
            best_thresh = thr

    return {
        "evaluated_queries": len(eligible_queries),
        "k": k,
        "precision_at_k": float(np.mean(precisions)),
        "recall_at_k": float(np.mean(recalls)),
        "f1_at_threshold": float(max(0.0, best_f1)),
        "validated_threshold": float(best_thresh),
        "avg_retrieval_latency_ms": float(np.mean(latencies_ms)),
        "notes": (
            f"Evaluated on {len(eligible_queries)} verified duplicate queries. "
            "Unlinked pairs are not treated as verified non-duplicates."
        ),
    }


def build_and_evaluate_tfidf_index(
    *,
    processed_dir: Path | None = None,
    raw_dir: Path | None = None,
    artifacts_dir: Path | None = None,
    index_version: str = "1.0.0",
    top_k: int = 5,
    sync_db: bool = True,
) -> dict[str, Any]:
    proc_dir = processed_dir or settings.processed_data_dir
    r_dir = raw_dir or settings.raw_data_dir
    art_dir = artifacts_dir or settings.artifacts_dir

    proc_path = proc_dir / "processed_questions.csv"
    train_path = proc_dir / "train.csv"
    val_path = proc_dir / "validation.csv"
    test_path = proc_dir / "test.csv"
    dup_path = r_dir / "duplicate_relationships.csv"

    for p in (proc_path, train_path, val_path, test_path):
        if not p.is_file():
            raise FileNotFoundError(f"Required processed dataset file missing: {p}")

    proc_df = pd.read_csv(proc_path)
    train_df = pd.read_csv(train_path)
    val_df = pd.read_csv(val_path)
    test_df = pd.read_csv(test_path)
    dups_df = pd.read_csv(dup_path) if dup_path.is_file() else pd.DataFrame()

    # Fit TF-IDF vocabulary strictly on training texts to prevent leakage
    train_texts = train_df["combined_text"].fillna("").astype(str).tolist()
    min_df = 2 if len(train_texts) >= 40 else 1
    vectorizer = TfidfVectorizer(
        token_pattern=TECHNICAL_TOKEN_PATTERN,
        lowercase=True,
        ngram_range=(1, 2),
        min_df=min_df,
        max_features=40000,
        sublinear_tf=True,
    )
    vectorizer.fit(train_texts)

    corpus_ids = proc_df["question_id"].astype(int).tolist()
    corpus_texts = proc_df["combined_text"].fillna("").astype(str).tolist()
    corpus_matrix = vectorizer.transform(corpus_texts)

    dup_adj = _build_adj(dups_df) if not dups_df.empty else {}

    # Tune threshold on validation split
    val_eval = _evaluate_retrieval_split(
        query_ids=val_df["question_id"].astype(int).tolist(),
        query_texts=val_df["combined_text"].fillna("").astype(str).tolist(),
        vectorizer=vectorizer,
        corpus_ids=corpus_ids,
        corpus_matrix=corpus_matrix,
        dup_adj=dup_adj,
        k=top_k,
    )
    tuned_threshold = val_eval.get("validated_threshold") or 0.25

    # Evaluate once on held-out test split using validation-tuned threshold
    test_eval = _evaluate_retrieval_split(
        query_ids=test_df["question_id"].astype(int).tolist(),
        query_texts=test_df["combined_text"].fillna("").astype(str).tolist(),
        vectorizer=vectorizer,
        corpus_ids=corpus_ids,
        corpus_matrix=corpus_matrix,
        dup_adj=dup_adj,
        k=top_k,
        thresholds=[float(tuned_threshold)],
    )

    records: list[dict[str, Any]] = []
    for row in proc_df.itertuples(index=False):
        tags_list = [t for t in str(row.tags).split("|") if t] if pd.notna(row.tags) else []
        records.append(
            {
                "question_id": int(row.question_id),
                "title": str(row.title) if pd.notna(row.title) else "",
                "body_clean": str(row.body_clean) if pd.notna(row.body_clean) else "",
                "category": str(row.category) if pd.notna(row.category) and str(row.category) else None,
                "programming_language": str(row.programming_language)
                if pd.notna(row.programming_language) and str(row.programming_language)
                else None,
                "tags": tags_list,
                "source_url": str(row.source_url) if pd.notna(row.source_url) and str(row.source_url) else None,
            }
        )

    evaluated_at = datetime.now(timezone.utc).isoformat()
    version_dir = art_dir / "retrieval" / index_version
    active_dir = art_dir / "retrieval" / "active"
    version_dir.mkdir(parents=True, exist_ok=True)
    if active_dir.exists():
        shutil.rmtree(active_dir)
    active_dir.mkdir(parents=True, exist_ok=True)

    metadata = {
        "method_key": "tfidf_cosine",
        "method_name": "TF-IDF + Cosine Similarity",
        "representation": "TF-IDF",
        "index_version": index_version,
        "indexed_count": len(records),
        "validated_threshold": tuned_threshold,
        "validation_eval": val_eval,
        "test_eval": test_eval,
        "evaluated_at": evaluated_at,
    }

    for target_dir in (version_dir, active_dir):
        joblib.dump(vectorizer, target_dir / "vectorizer.joblib")
        joblib.dump(corpus_matrix, target_dir / "question_matrix.joblib")
        (target_dir / "records.json").write_text(json.dumps(records), encoding="utf-8")
        (target_dir / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    if sync_db:
        repo = SQLiteRepository(settings.database_path)
        repo.init_db()
        with repo.connect() as conn:
            conn.execute(
                """
                INSERT INTO evaluation_results (
                    task_type, model_key, model_name, representation,
                    split_evaluated, metrics_json, confusion_matrix_json,
                    labels_json, is_selected, model_version, evaluated_at
                ) VALUES ('duplicate_detection', 'tfidf_cosine', 'TF-IDF + Cosine Similarity', 'TF-IDF',
                          'test', ?, NULL, '[]', 1, ?, ?)
                ON CONFLICT(task_type, model_key) DO UPDATE SET
                    metrics_json = excluded.metrics_json,
                    model_version = excluded.model_version,
                    evaluated_at = excluded.evaluated_at;
                """,
                (
                    json.dumps(
                        {
                            "k": test_eval["k"],
                            "precision_at_k": test_eval["precision_at_k"],
                            "recall_at_k": test_eval["recall_at_k"],
                            "f1_at_threshold": test_eval["f1_at_threshold"],
                            "validated_threshold": tuned_threshold,
                            "avg_retrieval_latency_ms": test_eval["avg_retrieval_latency_ms"],
                            "notes": test_eval["notes"],
                        }
                    ),
                    index_version,
                    evaluated_at,
                ),
            )

    return metadata


def main() -> None:
    parser = argparse.ArgumentParser(description="Build and evaluate TF-IDF duplicate retrieval index")
    parser.add_argument("--version", default="1.0.0")
    parser.add_argument("--no-db-sync", action="store_true")
    args = parser.parse_args()
    meta = build_and_evaluate_tfidf_index(index_version=args.version, sync_db=not args.no_db_sync)
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
