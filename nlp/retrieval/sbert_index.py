"""Optional advanced duplicate detection: Sentence-BERT + Cosine Similarity."""

from __future__ import annotations

import argparse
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
from sklearn.metrics.pairwise import cosine_similarity

from backend.config import settings
from backend.database import SQLiteRepository
from nlp.retrieval.tfidf_index import _build_adj

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger("codequery.sbert")


def _evaluate_embedding_split(
    *,
    query_ids: list[int],
    corpus_ids: list[int],
    corpus_embeddings: np.ndarray,
    dup_adj: dict[int, set[int]],
    k: int = 5,
    thresholds: list[float] | None = None,
) -> dict[str, Any]:
    corpus_id_to_idx = {qid: idx for idx, qid in enumerate(corpus_ids)}
    eligible_queries: list[tuple[int, set[int]]] = []
    for qid in query_ids:
        neighbors = dup_adj.get(qid, set()) & set(corpus_ids)
        if neighbors and qid in corpus_id_to_idx:
            eligible_queries.append((qid, neighbors))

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

    for qid, true_neighbors in eligible_queries:
        t0 = time.perf_counter()
        q_idx = corpus_id_to_idx[qid]
        q_emb = corpus_embeddings[q_idx : q_idx + 1]
        sims = cosine_similarity(q_emb, corpus_embeddings).ravel()
        sims[q_idx] = -1.0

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

    threshold_grid = thresholds or [round(0.30 + 0.05 * i, 2) for i in range(13)]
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
            f"Evaluated on {len(eligible_queries)} verified duplicate queries using pretrained Sentence-BERT. "
            "Latency reflects index cosine search over precomputed embeddings; unlinked pairs are not verified non-duplicates."
        ),
    }


def build_and_evaluate_sbert_index(
    *,
    model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
    processed_dir: Path | None = None,
    raw_dir: Path | None = None,
    artifacts_dir: Path | None = None,
    index_version: str = "1.0.0",
    top_k: int = 5,
    sync_db: bool = True,
) -> dict[str, Any]:
    from sentence_transformers import SentenceTransformer

    proc_dir = processed_dir or settings.processed_data_dir
    r_dir = raw_dir or settings.raw_data_dir
    art_dir = artifacts_dir or settings.artifacts_dir

    proc_df = pd.read_csv(proc_dir / "processed_questions.csv")
    val_df = pd.read_csv(proc_dir / "validation.csv")
    test_df = pd.read_csv(proc_dir / "test.csv")
    dup_path = r_dir / "duplicate_relationships.csv"
    dups_df = pd.read_csv(dup_path) if dup_path.is_file() else pd.DataFrame()

    logger.info("Loading Sentence-BERT model %s...", model_name)
    encoder = SentenceTransformer(model_name)

    corpus_ids = proc_df["question_id"].astype(int).tolist()
    corpus_texts = [
        f"{str(row.title)} {str(row.body_clean)[:600]}"
        for row in proc_df.itertuples(index=False)
    ]

    embeddings = encoder.encode(
        corpus_texts,
        batch_size=64,
        show_progress_bar=False,
        normalize_embeddings=True,
        convert_to_numpy=True,
    )

    dup_adj = _build_adj(dups_df) if not dups_df.empty else {}

    val_eval = _evaluate_embedding_split(
        query_ids=val_df["question_id"].astype(int).tolist(),
        corpus_ids=corpus_ids,
        corpus_embeddings=embeddings,
        dup_adj=dup_adj,
        k=top_k,
    )
    tuned_threshold = val_eval.get("validated_threshold") or 0.55

    test_eval = _evaluate_embedding_split(
        query_ids=test_df["question_id"].astype(int).tolist(),
        corpus_ids=corpus_ids,
        corpus_embeddings=embeddings,
        dup_adj=dup_adj,
        k=top_k,
        thresholds=[float(tuned_threshold)],
    )

    evaluated_at = datetime.now(timezone.utc).isoformat()
    version_dir = art_dir / "retrieval_sbert" / index_version
    active_dir = art_dir / "retrieval_sbert" / "active"
    version_dir.mkdir(parents=True, exist_ok=True)
    if active_dir.exists():
        shutil.rmtree(active_dir)
    active_dir.mkdir(parents=True, exist_ok=True)

    metadata = {
        "method_key": "sbert_cosine",
        "method_name": "Sentence-BERT + Cosine Similarity",
        "representation": model_name,
        "index_version": index_version,
        "indexed_count": len(corpus_ids),
        "embedding_dim": int(embeddings.shape[1]),
        "validated_threshold": tuned_threshold,
        "validation_eval": val_eval,
        "test_eval": test_eval,
        "evaluated_at": evaluated_at,
    }

    for target_dir in (version_dir, active_dir):
        joblib.dump(embeddings, target_dir / "embeddings.joblib")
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
                ) VALUES ('duplicate_detection', 'sbert_cosine', 'Sentence-BERT + Cosine Similarity',
                          ?, 'test', ?, NULL, '[]', 0, ?, ?)
                ON CONFLICT(task_type, model_key) DO UPDATE SET
                    representation = excluded.representation,
                    metrics_json = excluded.metrics_json,
                    model_version = excluded.model_version,
                    evaluated_at = excluded.evaluated_at;
                """,
                (
                    model_name,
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
    parser = argparse.ArgumentParser(description="Build and evaluate Sentence-BERT retrieval index")
    parser.add_argument("--model", default="sentence-transformers/all-MiniLM-L6-v2")
    parser.add_argument("--version", default="1.0.0")
    parser.add_argument("--no-db-sync", action="store_true")
    args = parser.parse_args()
    meta = build_and_evaluate_sbert_index(
        model_name=args.model,
        index_version=args.version,
        sync_db=not args.no_db_sync,
    )
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
