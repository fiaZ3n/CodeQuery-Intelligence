"""SQLite persistence layer for CodeQuery Intelligence.

Kept strictly separate from NLP training and inference logic.
"""

from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timezone
import json
import logging
from pathlib import Path
import sqlite3
from typing import Any, Iterator

from nlp.categories import CATEGORY_NAMES
from nlp.tags_taxonomy import ALL_KNOWN_TAGS

logger = logging.getLogger(__name__)


class DatabaseError(RuntimeError):
    """Raised when a SQLite read or write operation fails."""


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


SCHEMA_SQL = """
PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS questions (
    question_id INTEGER PRIMARY KEY,
    title TEXT NOT NULL,
    body_raw TEXT NOT NULL,
    body_clean TEXT NOT NULL,
    combined_text TEXT NOT NULL,
    category TEXT,
    category_id INTEGER,
    programming_language TEXT,
    tags_json TEXT NOT NULL DEFAULT '[]',
    source_url TEXT,
    creation_date TEXT,
    split TEXT,
    dataset_version TEXT
);

CREATE INDEX IF NOT EXISTS idx_questions_category ON questions(category);
CREATE INDEX IF NOT EXISTS idx_questions_language ON questions(programming_language);
CREATE INDEX IF NOT EXISTS idx_questions_split ON questions(split);

CREATE TABLE IF NOT EXISTS duplicate_relationships (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    source_question_id INTEGER NOT NULL,
    target_question_id INTEGER NOT NULL,
    link_type TEXT NOT NULL DEFAULT 'duplicate',
    dataset_version TEXT,
    UNIQUE(source_question_id, target_question_id, link_type)
);

CREATE INDEX IF NOT EXISTS idx_dup_source ON duplicate_relationships(source_question_id);
CREATE INDEX IF NOT EXISTS idx_dup_target ON duplicate_relationships(target_question_id);

CREATE TABLE IF NOT EXISTS analysis_history (
    analysis_id INTEGER PRIMARY KEY AUTOINCREMENT,
    title TEXT NOT NULL,
    description TEXT NOT NULL,
    programming_language TEXT,
    tags_json TEXT NOT NULL DEFAULT '[]',
    preprocessed_text TEXT NOT NULL,
    predicted_category TEXT NOT NULL,
    category_id INTEGER,
    model_name TEXT NOT NULL,
    model_version TEXT NOT NULL,
    confidence_supported INTEGER NOT NULL DEFAULT 0,
    confidence_score REAL,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS similarity_results (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    analysis_id INTEGER NOT NULL,
    candidate_question_id INTEGER NOT NULL,
    rank INTEGER NOT NULL,
    similarity_score REAL NOT NULL,
    match_label TEXT NOT NULL,
    retrieval_method TEXT NOT NULL,
    FOREIGN KEY(analysis_id) REFERENCES analysis_history(analysis_id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS user_feedback (
    feedback_id INTEGER PRIMARY KEY AUTOINCREMENT,
    analysis_id INTEGER NOT NULL,
    target_question_id INTEGER,
    rating TEXT NOT NULL,
    predicted_category_correct INTEGER,
    comment TEXT,
    created_at TEXT NOT NULL,
    FOREIGN KEY(analysis_id) REFERENCES analysis_history(analysis_id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS dataset_versions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    dataset_version TEXT NOT NULL UNIQUE,
    dataset_source TEXT NOT NULL,
    imported_question_count INTEGER NOT NULL,
    processed_question_count INTEGER NOT NULL,
    invalid_record_count INTEGER NOT NULL,
    missing_values_json TEXT NOT NULL DEFAULT '{}',
    duplicate_relationship_count INTEGER NOT NULL DEFAULT 0,
    preprocessing_status TEXT NOT NULL,
    split_summary_json TEXT,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS model_metadata (
    model_key TEXT PRIMARY KEY,
    model_name TEXT NOT NULL,
    model_version TEXT NOT NULL,
    task_type TEXT NOT NULL,
    artifact_path TEXT NOT NULL,
    is_active INTEGER NOT NULL DEFAULT 0,
    trained_at TEXT NOT NULL,
    dataset_version TEXT,
    status TEXT NOT NULL,
    notes TEXT
);

CREATE TABLE IF NOT EXISTS evaluation_results (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    task_type TEXT NOT NULL,
    model_key TEXT NOT NULL,
    model_name TEXT NOT NULL,
    representation TEXT,
    split_evaluated TEXT,
    metrics_json TEXT NOT NULL,
    confusion_matrix_json TEXT,
    labels_json TEXT NOT NULL DEFAULT '[]',
    is_selected INTEGER NOT NULL DEFAULT 0,
    model_version TEXT,
    evaluated_at TEXT NOT NULL,
    UNIQUE(task_type, model_key)
);
"""


DEFAULT_CLASSIFICATION_BASELINES: list[tuple[str, str]] = [
    ("naive_bayes", "TF-IDF + Multinomial Naive Bayes"),
    ("logistic_regression", "TF-IDF + Logistic Regression"),
    ("linear_svm", "TF-IDF + Linear SVM"),
]

DEFAULT_DUPLICATE_METHODS: list[tuple[str, str, str]] = [
    ("tfidf_cosine", "TF-IDF + Cosine Similarity", "TF-IDF"),
    ("sbert_cosine", "Sentence-BERT + Cosine Similarity", "Sentence-BERT"),
]

DEFAULT_MULTILABEL_BASELINES: list[tuple[str, str]] = [
    ("ovr_logistic_regression", "TF-IDF + One-vs-Rest Logistic Regression"),
    ("ovr_linear_svm", "TF-IDF + One-vs-Rest Linear SVM"),
    ("binary_relevance_sgd", "TF-IDF + MultiOutput / Binary Relevance (SGD Log-Loss)"),
]

DEFAULT_CODE_ALGORITHM_BASELINES: list[tuple[str, str]] = [
    ("code_ovr_logreg", "Code TF-IDF + One-vs-Rest Logistic Regression"),
    ("code_ovr_linear_svm", "Code TF-IDF + One-vs-Rest Linear SVM"),
    ("code_binary_relevance_sgd", "Code TF-IDF + Binary Relevance (SGD Log-Loss)"),
]


class SQLiteRepository:
    def __init__(self, db_path: Path) -> None:
        self.db_path = Path(db_path)

    def init_db(self) -> None:
        try:
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
            with self.connect() as conn:
                conn.executescript(SCHEMA_SQL)
        except sqlite3.Error as exc:
            logger.exception("Failed to initialize SQLite database at %s", self.db_path)
            raise DatabaseError(f"Database initialization failed: {exc}") from exc

    def sync_code_evaluation_report_if_empty(self, report_path: Path) -> None:
        """Seed evaluated code-only model metrics from disk on fresh deployments."""
        if not report_path.is_file():
            return
        try:
            payload = json.loads(report_path.read_text(encoding="utf-8"))
        except Exception:
            logger.warning("Could not parse code evaluation report at %s", report_path)
            return

        experiments = payload.get("experiments") or []
        if not experiments:
            return

        selected_key = payload.get("selected_model_key")
        model_version = str(payload.get("model_version") or "1.0.0")
        evaluated_at = str(payload.get("evaluated_at") or utc_now_iso())
        labels = json.dumps(payload.get("active_tags") or [])

        with self.connect() as conn:
            row = conn.execute(
                "SELECT COUNT(*) AS cnt FROM evaluation_results WHERE task_type = 'code_algorithms';"
            ).fetchone()
            if row and int(row["cnt"]) > 0:
                return

            for exp in experiments:
                test_metrics = dict(exp.get("test_metrics") or {})
                if "validated_threshold" in exp:
                    test_metrics["validated_threshold"] = exp["validated_threshold"]
                model_key = str(exp["model_key"])
                conn.execute(
                    """
                    INSERT OR IGNORE INTO evaluation_results (
                        task_type, model_key, model_name, representation, split_evaluated,
                        metrics_json, confusion_matrix_json, labels_json,
                        is_selected, model_version, evaluated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
                    """,
                    (
                        "code_algorithms",
                        model_key,
                        str(exp.get("model_name") or model_key),
                        "TF-IDF (Code Tokens + Char N-grams)",
                        "test",
                        json.dumps(test_metrics),
                        None,
                        labels,
                        1 if model_key == selected_key else 0,
                        model_version,
                        evaluated_at,
                    ),
                )

    @contextmanager
    def connect(self) -> Iterator[sqlite3.Connection]:
        conn: sqlite3.Connection | None = None
        try:
            conn = sqlite3.connect(self.db_path, timeout=10.0)
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA foreign_keys = ON;")
            yield conn
            conn.commit()
        except sqlite3.Error as exc:
            if conn is not None:
                conn.rollback()
            logger.exception("SQLite operation error")
            raise DatabaseError(f"Database error: {exc}") from exc
        finally:
            if conn is not None:
                conn.close()

    def ping(self) -> bool:
        try:
            with self.connect() as conn:
                conn.execute("SELECT 1;").fetchone()
            return True
        except DatabaseError:
            return False

    def count_indexed_questions(self) -> int:
        with self.connect() as conn:
            row = conn.execute("SELECT COUNT(*) AS cnt FROM questions;").fetchone()
            return int(row["cnt"]) if row else 0

    def get_questions(
        self,
        q: str | None = None,
        category: str | None = None,
        language: str | None = None,
        tag: str | None = None,
        page: int = 1,
        page_size: int = 12,
    ) -> dict[str, Any]:
        clauses: list[str] = []
        params: list[Any] = []

        if q:
            like = f"%{q.strip()}%"
            clauses.append("(title LIKE ? OR body_clean LIKE ?)")
            params.extend([like, like])
        if category:
            clauses.append("category = ?")
            params.append(category.strip())
        if language:
            clauses.append("LOWER(programming_language) = LOWER(?)")
            params.append(language.strip())
        if tag:
            clauses.append("LOWER(tags_json) LIKE LOWER(?)")
            params.append(f'%"{tag.strip()}"%')

        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        offset = (page - 1) * page_size

        with self.connect() as conn:
            total_row = conn.execute(
                f"SELECT COUNT(*) AS cnt FROM questions {where_sql};",
                params,
            ).fetchone()
            total = int(total_row["cnt"]) if total_row else 0

            rows = conn.execute(
                f"""
                SELECT q.question_id, q.title, q.category, q.programming_language,
                       q.tags_json, q.source_url, q.creation_date,
                       (
                         SELECT COUNT(*)
                         FROM duplicate_relationships d
                         WHERE d.source_question_id = q.question_id
                            OR d.target_question_id = q.question_id
                       ) AS duplicate_count
                FROM questions q
                {where_sql}
                ORDER BY q.question_id DESC
                LIMIT ? OFFSET ?;
                """,
                [*params, page_size, offset],
            ).fetchall()

            cat_rows = conn.execute(
                "SELECT DISTINCT category FROM questions WHERE category IS NOT NULL ORDER BY category;"
            ).fetchall()
            lang_rows = conn.execute(
                "SELECT DISTINCT programming_language FROM questions WHERE programming_language IS NOT NULL ORDER BY programming_language;"
            ).fetchall()

        items = [
            {
                "question_id": int(r["question_id"]),
                "title": r["title"],
                "category": r["category"],
                "programming_language": r["programming_language"],
                "tags": json.loads(r["tags_json"] or "[]"),
                "source_url": r["source_url"],
                "creation_date": r["creation_date"],
                "duplicate_count": int(r["duplicate_count"] or 0),
            }
            for r in rows
        ]
        total_pages = max(1, (total + page_size - 1) // page_size) if total > 0 else 1

        return {
            "items": items,
            "total": total,
            "page": page,
            "page_size": page_size,
            "total_pages": total_pages,
            "available_categories": [r["category"] for r in cat_rows],
            "available_languages": [r["programming_language"] for r in lang_rows],
        }

    def get_question_by_id(self, question_id: int) -> dict[str, Any] | None:
        with self.connect() as conn:
            row = conn.execute(
                """
                SELECT question_id, title, body_raw, body_clean, category,
                       tags_json, programming_language, source_url, creation_date
                FROM questions
                WHERE question_id = ?;
                """,
                (question_id,),
            ).fetchone()
            if not row:
                return None

            link_rows = conn.execute(
                """
                SELECT d.link_type,
                       CASE WHEN d.source_question_id = ? THEN d.target_question_id ELSE d.source_question_id END AS related_id,
                       q.title AS related_title,
                       q.source_url AS related_source_url
                FROM duplicate_relationships d
                LEFT JOIN questions q
                  ON q.question_id = CASE WHEN d.source_question_id = ? THEN d.target_question_id ELSE d.source_question_id END
                WHERE d.source_question_id = ? OR d.target_question_id = ?;
                """,
                (question_id, question_id, question_id, question_id),
            ).fetchall()

        seen_related: set[tuple[int, str]] = set()
        duplicate_links: list[dict[str, Any]] = []
        for lr in link_rows:
            rel_id = int(lr["related_id"])
            ltype = lr["link_type"]
            if (rel_id, ltype) in seen_related:
                continue
            seen_related.add((rel_id, ltype))
            duplicate_links.append(
                {
                    "related_question_id": rel_id,
                    "title": lr["related_title"],
                    "source_url": lr["related_source_url"],
                    "link_type": ltype,
                }
            )

        return {
            "question_id": int(row["question_id"]),
            "title": row["title"],
            "body_raw": row["body_raw"],
            "body_clean": row["body_clean"],
            "category": row["category"],
            "tags": json.loads(row["tags_json"] or "[]"),
            "programming_language": row["programming_language"],
            "source_url": row["source_url"],
            "creation_date": row["creation_date"],
            "duplicate_links": duplicate_links,
        }

    def save_analysis_and_results(
        self,
        *,
        title: str,
        description: str,
        programming_language: str | None,
        tags: list[str],
        preprocessed_text: str,
        predicted_category: str,
        category_id: int | None,
        model_name: str,
        model_version: str,
        confidence_supported: bool,
        confidence_score: float | None,
        similar_items: list[dict[str, Any]],
        retrieval_method: str,
    ) -> tuple[int, str]:
        created_at = utc_now_iso()
        with self.connect() as conn:
            cursor = conn.execute(
                """
                INSERT INTO analysis_history (
                    title, description, programming_language, tags_json,
                    preprocessed_text, predicted_category, category_id,
                    model_name, model_version, confidence_supported,
                    confidence_score, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
                """,
                (
                    title,
                    description,
                    programming_language,
                    json.dumps(tags),
                    preprocessed_text,
                    predicted_category,
                    category_id,
                    model_name,
                    model_version,
                    1 if confidence_supported else 0,
                    confidence_score,
                    created_at,
                ),
            )
            analysis_id = int(cursor.lastrowid)

            for rank, item in enumerate(similar_items, start=1):
                conn.execute(
                    """
                    INSERT INTO similarity_results (
                        analysis_id, candidate_question_id, rank,
                        similarity_score, match_label, retrieval_method
                    ) VALUES (?, ?, ?, ?, ?, ?);
                    """,
                    (
                        analysis_id,
                        int(item["question_id"]),
                        rank,
                        float(item["similarity_score"]),
                        item["match_label"],
                        retrieval_method,
                    ),
                )

        return analysis_id, created_at

    def save_feedback(
        self,
        *,
        analysis_id: int,
        target_question_id: int | None,
        rating: str,
        predicted_category_correct: bool | None,
        comment: str | None,
    ) -> tuple[int, str] | None:
        created_at = utc_now_iso()
        with self.connect() as conn:
            exists = conn.execute(
                "SELECT 1 FROM analysis_history WHERE analysis_id = ?;",
                (analysis_id,),
            ).fetchone()
            if not exists:
                return None

            cursor = conn.execute(
                """
                INSERT INTO user_feedback (
                    analysis_id, target_question_id, rating,
                    predicted_category_correct, comment, created_at
                ) VALUES (?, ?, ?, ?, ?, ?);
                """,
                (
                    analysis_id,
                    target_question_id,
                    rating,
                    None if predicted_category_correct is None else (1 if predicted_category_correct else 0),
                    comment,
                    created_at,
                ),
            )
            return int(cursor.lastrowid), created_at

    def get_metrics_payload(
        self,
        *,
        active_model_name: str | None,
        active_model_version: str | None,
        model_loaded: bool,
    ) -> dict[str, Any]:
        with self.connect() as conn:
            q_cnt_row = conn.execute("SELECT COUNT(*) AS cnt FROM questions;").fetchone()
            indexed_questions = int(q_cnt_row["cnt"]) if q_cnt_row else 0

            dup_cnt_row = conn.execute(
                "SELECT COUNT(*) AS cnt FROM duplicate_relationships;"
            ).fetchone()
            verified_dups = int(dup_cnt_row["cnt"]) if dup_cnt_row else 0

            cat_rows = conn.execute(
                """
                SELECT category, COUNT(*) AS cnt
                FROM questions
                WHERE category IS NOT NULL
                GROUP BY category
                ORDER BY cnt DESC;
                """
            ).fetchall()

            recent_rows = conn.execute(
                """
                SELECT a.analysis_id, a.title, a.predicted_category, a.model_name, a.created_at,
                       (
                         SELECT MAX(s.similarity_score)
                         FROM similarity_results s
                         WHERE s.analysis_id = a.analysis_id
                       ) AS top_similarity_score
                FROM analysis_history a
                ORDER BY a.analysis_id DESC
                LIMIT 10;
                """
            ).fetchall()

            dataset_row = conn.execute(
                "SELECT preprocessing_status FROM dataset_versions ORDER BY id DESC LIMIT 1;"
            ).fetchone()

            eval_rows = conn.execute("SELECT * FROM evaluation_results;").fetchall()

        eval_by_key: dict[tuple[str, str], sqlite3.Row] = {
            (r["task_type"], r["model_key"]): r for r in eval_rows
        }

        classification_experiments: list[dict[str, Any]] = []
        for model_key, model_name in DEFAULT_CLASSIFICATION_BASELINES:
            row = eval_by_key.get(("classification", model_key))
            if row is None:
                classification_experiments.append(
                    {
                        "model_key": model_key,
                        "model_name": model_name,
                        "status": "not_evaluated",
                        "accuracy": None,
                        "macro_precision": None,
                        "macro_recall": None,
                        "macro_f1": None,
                        "weighted_f1": None,
                        "confusion_matrix": None,
                        "labels": [],
                        "split_evaluated": None,
                        "is_selected": False,
                        "model_version": None,
                        "evaluated_at": None,
                    }
                )
            else:
                metrics = json.loads(row["metrics_json"])
                classification_experiments.append(
                    {
                        "model_key": model_key,
                        "model_name": row["model_name"],
                        "status": "evaluated",
                        "accuracy": metrics.get("accuracy"),
                        "macro_precision": metrics.get("macro_precision"),
                        "macro_recall": metrics.get("macro_recall"),
                        "macro_f1": metrics.get("macro_f1"),
                        "weighted_f1": metrics.get("weighted_f1"),
                        "confusion_matrix": json.loads(row["confusion_matrix_json"])
                        if row["confusion_matrix_json"]
                        else None,
                        "labels": json.loads(row["labels_json"] or "[]"),
                        "split_evaluated": row["split_evaluated"],
                        "is_selected": bool(row["is_selected"]),
                        "model_version": row["model_version"],
                        "evaluated_at": row["evaluated_at"],
                    }
                )

        duplicate_experiments: list[dict[str, Any]] = []
        for method_key, method_name, representation in DEFAULT_DUPLICATE_METHODS:
            row = eval_by_key.get(("duplicate_detection", method_key))
            if row is None:
                duplicate_experiments.append(
                    {
                        "method_key": method_key,
                        "method_name": method_name,
                        "representation": representation,
                        "status": "not_evaluated",
                        "k": None,
                        "precision_at_k": None,
                        "recall_at_k": None,
                        "f1_at_threshold": None,
                        "validated_threshold": None,
                        "avg_retrieval_latency_ms": None,
                        "notes": None,
                        "evaluated_at": None,
                    }
                )
            else:
                metrics = json.loads(row["metrics_json"])
                duplicate_experiments.append(
                    {
                        "method_key": method_key,
                        "method_name": row["model_name"],
                        "representation": row["representation"] or representation,
                        "status": "evaluated",
                        "k": metrics.get("k"),
                        "precision_at_k": metrics.get("precision_at_k"),
                        "recall_at_k": metrics.get("recall_at_k"),
                        "f1_at_threshold": metrics.get("f1_at_threshold"),
                        "validated_threshold": metrics.get("validated_threshold"),
                        "avg_retrieval_latency_ms": metrics.get("avg_retrieval_latency_ms"),
                        "notes": metrics.get("notes"),
                        "evaluated_at": row["evaluated_at"],
                    }
                )

        multilabel_experiments: list[dict[str, Any]] = []
        for model_key, model_name in DEFAULT_MULTILABEL_BASELINES:
            row = eval_by_key.get(("multilabel_tags", model_key))
            if row is None:
                multilabel_experiments.append(
                    {
                        "model_key": model_key,
                        "model_name": model_name,
                        "status": "not_evaluated",
                        "micro_precision": None,
                        "micro_recall": None,
                        "micro_f1": None,
                        "macro_precision": None,
                        "macro_recall": None,
                        "macro_f1": None,
                        "hamming_loss": None,
                        "exact_match_ratio": None,
                        "validated_threshold": None,
                        "tag_count": None,
                        "is_selected": False,
                        "model_version": None,
                        "evaluated_at": None,
                    }
                )
            else:
                metrics = json.loads(row["metrics_json"])
                labels_list = json.loads(row["labels_json"] or "[]")
                multilabel_experiments.append(
                    {
                        "model_key": model_key,
                        "model_name": row["model_name"],
                        "status": "evaluated",
                        "micro_precision": metrics.get("micro_precision"),
                        "micro_recall": metrics.get("micro_recall"),
                        "micro_f1": metrics.get("micro_f1"),
                        "macro_precision": metrics.get("macro_precision"),
                        "macro_recall": metrics.get("macro_recall"),
                        "macro_f1": metrics.get("macro_f1"),
                        "hamming_loss": metrics.get("hamming_loss"),
                        "exact_match_ratio": metrics.get("exact_match_ratio"),
                        "validated_threshold": metrics.get("validated_threshold"),
                        "tag_count": len(labels_list),
                        "is_selected": bool(row["is_selected"]),
                        "model_version": row["model_version"],
                        "evaluated_at": row["evaluated_at"],
                    }
                )

        code_algorithm_experiments: list[dict[str, Any]] = []
        for model_key, model_name in DEFAULT_CODE_ALGORITHM_BASELINES:
            row = eval_by_key.get(("code_algorithms", model_key))
            if row is None:
                code_algorithm_experiments.append(
                    {
                        "model_key": model_key,
                        "model_name": model_name,
                        "status": "not_evaluated",
                        "micro_precision": None,
                        "micro_recall": None,
                        "micro_f1": None,
                        "macro_precision": None,
                        "macro_recall": None,
                        "macro_f1": None,
                        "hamming_loss": None,
                        "exact_match_ratio": None,
                        "validated_threshold": None,
                        "tag_count": None,
                        "is_selected": False,
                        "model_version": None,
                        "evaluated_at": None,
                    }
                )
            else:
                metrics = json.loads(row["metrics_json"])
                labels_list = json.loads(row["labels_json"] or "[]")
                code_algorithm_experiments.append(
                    {
                        "model_key": model_key,
                        "model_name": row["model_name"],
                        "status": "evaluated",
                        "micro_precision": metrics.get("micro_precision"),
                        "micro_recall": metrics.get("micro_recall"),
                        "micro_f1": metrics.get("micro_f1"),
                        "macro_precision": metrics.get("macro_precision"),
                        "macro_recall": metrics.get("macro_recall"),
                        "macro_f1": metrics.get("macro_f1"),
                        "hamming_loss": metrics.get("hamming_loss"),
                        "exact_match_ratio": metrics.get("exact_match_ratio"),
                        "validated_threshold": metrics.get("validated_threshold"),
                        "tag_count": len(labels_list),
                        "is_selected": bool(row["is_selected"]),
                        "model_version": row["model_version"],
                        "evaluated_at": row["evaluated_at"],
                    }
                )

        return {
            "overview": {
                "indexed_questions": indexed_questions,
                "supported_categories": CATEGORY_NAMES,
                "verified_duplicate_relationships": verified_dups,
                "active_classification_model": active_model_name,
                "active_model_version": active_model_version,
                "recent_analyses": [
                    {
                        "analysis_id": int(r["analysis_id"]),
                        "title": r["title"],
                        "predicted_category": r["predicted_category"],
                        "model_name": r["model_name"],
                        "top_similarity_score": r["top_similarity_score"],
                        "created_at": r["created_at"],
                    }
                    for r in recent_rows
                ],
                "category_distribution": [
                    {"category": r["category"], "count": int(r["cnt"])} for r in cat_rows
                ],
                "dataset_status": dataset_row["preprocessing_status"]
                if dataset_row
                else "not_imported",
                "model_status": "loaded" if model_loaded else "not_trained",
            },
            "classification_experiments": classification_experiments,
            "duplicate_experiments": duplicate_experiments,
            "multilabel_experiments": multilabel_experiments,
            "code_algorithm_experiments": code_algorithm_experiments,
            "supported_tags": ALL_KNOWN_TAGS,
        }

    def get_dataset_status_payload(self, active_model_version: str | None) -> dict[str, Any]:
        with self.connect() as conn:
            ds_row = conn.execute(
                "SELECT * FROM dataset_versions ORDER BY id DESC LIMIT 1;"
            ).fetchone()
            cat_rows = conn.execute(
                """
                SELECT category, COUNT(*) AS cnt
                FROM questions
                WHERE category IS NOT NULL
                GROUP BY category
                ORDER BY cnt DESC;
                """
            ).fetchall()
            model_row = conn.execute(
                "SELECT status, model_version FROM model_metadata WHERE is_active = 1 ORDER BY trained_at DESC LIMIT 1;"
            ).fetchone()

        if ds_row is None:
            return {
                "dataset_source": None,
                "dataset_version": None,
                "imported_question_count": 0,
                "processed_question_count": 0,
                "invalid_record_count": 0,
                "missing_values_summary": {},
                "category_distribution": [],
                "duplicate_relationship_count": 0,
                "preprocessing_status": "not_started",
                "active_model_version": active_model_version,
                "latest_training_status": model_row["status"] if model_row else "not_trained",
                "split_summary": None,
                "last_updated_at": None,
            }

        return {
            "dataset_source": ds_row["dataset_source"],
            "dataset_version": ds_row["dataset_version"],
            "imported_question_count": int(ds_row["imported_question_count"]),
            "processed_question_count": int(ds_row["processed_question_count"]),
            "invalid_record_count": int(ds_row["invalid_record_count"]),
            "missing_values_summary": json.loads(ds_row["missing_values_json"] or "{}"),
            "category_distribution": [
                {"category": r["category"], "count": int(r["cnt"])} for r in cat_rows
            ],
            "duplicate_relationship_count": int(ds_row["duplicate_relationship_count"]),
            "preprocessing_status": ds_row["preprocessing_status"],
            "active_model_version": active_model_version
            or (model_row["model_version"] if model_row else None),
            "latest_training_status": model_row["status"] if model_row else "not_trained",
            "split_summary": json.loads(ds_row["split_summary_json"])
            if ds_row["split_summary_json"]
            else None,
            "last_updated_at": ds_row["created_at"],
        }
