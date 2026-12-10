"""Multi-label competitive programming tag classification training & evaluation."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import logging
from pathlib import Path
import shutil
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    hamming_loss,
    precision_score,
    recall_score,
)
from sklearn.multiclass import OneVsRestClassifier
from sklearn.multioutput import MultiOutputClassifier
from sklearn.preprocessing import MultiLabelBinarizer
from sklearn.svm import LinearSVC

from backend.config import settings
from backend.database import SQLiteRepository
from nlp.preprocess import TECHNICAL_TOKEN_PATTERN
from nlp.tags_taxonomy import ALL_KNOWN_TAGS

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger("codequery.multilabel")


def _compute_multilabel_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    return {
        "micro_precision": float(precision_score(y_true, y_pred, average="micro", zero_division=0)),
        "micro_recall": float(recall_score(y_true, y_pred, average="micro", zero_division=0)),
        "micro_f1": float(f1_score(y_true, y_pred, average="micro", zero_division=0)),
        "macro_precision": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "macro_recall": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "hamming_loss": float(hamming_loss(y_true, y_pred)),
        "exact_match_ratio": float(accuracy_score(y_true, y_pred)),
    }


def _score_matrix(estimator: Any, X: Any) -> tuple[np.ndarray, bool]:
    """Return raw score matrix (probabilities if supported, else decision margins) and prob flag."""
    if hasattr(estimator, "predict_proba"):
        probs = estimator.predict_proba(X)
        # MultiOutputClassifier returns list of (n_samples, 2) arrays
        if isinstance(probs, list):
            mat = np.column_stack([p[:, 1] if p.shape[1] > 1 else p[:, 0] for p in probs])
            return mat, True
        return np.asarray(probs), True

    margins = estimator.decision_function(X)
    return np.asarray(margins), False


def train_and_evaluate_multilabel(
    *,
    processed_dir: Path | None = None,
    artifacts_dir: Path | None = None,
    model_version: str = "1.0.0",
    dataset_version: str = "cf-tags-v1",
    sync_db: bool = True,
) -> dict[str, Any]:
    proc_dir = processed_dir or (settings.processed_data_dir / "codeforces")
    art_dir = artifacts_dir or settings.artifacts_dir

    train_df = pd.read_csv(proc_dir / "train.csv")
    val_df = pd.read_csv(proc_dir / "validation.csv")
    test_df = pd.read_csv(proc_dir / "test.csv")

    X_train_text = train_df["combined_text"].fillna("").astype(str).tolist()
    X_val_text = val_df["combined_text"].fillna("").astype(str).tolist()
    X_test_text = test_df["combined_text"].fillna("").astype(str).tolist()

    def _parse_tags_col(df: pd.DataFrame) -> list[list[str]]:
        return [[t for t in str(s).split("|") if t] for s in df["tags"].fillna("")]

    y_train_lists = _parse_tags_col(train_df)
    y_val_lists = _parse_tags_col(val_df)
    y_test_lists = _parse_tags_col(test_df)

    # Keep consistent tag order from tags.md for all tags present in training split
    train_present = {t for row in y_train_lists for t in row}
    active_tags = [t for t in ALL_KNOWN_TAGS if t in train_present]
    zero_support_tags = [t for t in ALL_KNOWN_TAGS if t not in train_present]

    mlb = MultiLabelBinarizer(classes=active_tags)
    Y_train = mlb.fit_transform(y_train_lists)
    Y_val = mlb.transform(y_val_lists)
    Y_test = mlb.transform(y_test_lists)

    min_df = 2 if len(X_train_text) >= 100 else 1
    vectorizer = TfidfVectorizer(
        token_pattern=TECHNICAL_TOKEN_PATTERN,
        lowercase=True,
        ngram_range=(1, 2),
        min_df=min_df,
        max_features=60000,
        sublinear_tf=True,
    )
    X_train = vectorizer.fit_transform(X_train_text)
    X_val = vectorizer.transform(X_val_text)
    X_test = vectorizer.transform(X_test_text)

    specs = [
        (
            "ovr_logistic_regression",
            "TF-IDF + One-vs-Rest Logistic Regression",
            OneVsRestClassifier(
                LogisticRegression(C=2.0, max_iter=1000, class_weight="balanced", random_state=42)
            ),
            [0.35, 0.40, 0.45, 0.50, 0.55, 0.60],
        ),
        (
            "ovr_linear_svm",
            "TF-IDF + One-vs-Rest Linear SVM",
            OneVsRestClassifier(
                LinearSVC(C=0.5, class_weight="balanced", random_state=42)
            ),
            [-0.25, -0.10, 0.0, 0.10, 0.25],
        ),
        (
            "binary_relevance_sgd",
            "TF-IDF + MultiOutput / Binary Relevance (SGD Log-Loss)",
            MultiOutputClassifier(
                SGDClassifier(
                    loss="log_loss",
                    alpha=1e-4,
                    class_weight="balanced",
                    max_iter=1000,
                    random_state=42,
                )
            ),
            [0.35, 0.40, 0.45, 0.50, 0.55, 0.60],
        ),
    ]

    experiments: list[dict[str, Any]] = []
    trained: dict[str, dict[str, Any]] = {}

    for model_key, model_name, estimator, thresholds in specs:
        logger.info("Training multi-label classifier: %s...", model_name)
        estimator.fit(X_train, Y_train)

        val_scores, supports_proba = _score_matrix(estimator, X_val)
        best_thr = thresholds[0]
        best_val_metrics: dict[str, float] | None = None

        for thr in thresholds:
            val_pred = (val_scores >= thr).astype(int)
            m = _compute_multilabel_metrics(Y_val, val_pred)
            if best_val_metrics is None or m["micro_f1"] > best_val_metrics["micro_f1"]:
                best_thr = thr
                best_val_metrics = m

        assert best_val_metrics is not None
        test_scores, _ = _score_matrix(estimator, X_test)
        test_pred = (test_scores >= best_thr).astype(int)
        test_metrics = _compute_multilabel_metrics(Y_test, test_pred)

        trained[model_key] = {
            "estimator": estimator,
            "threshold": float(best_thr),
            "supports_proba": supports_proba,
        }
        experiments.append(
            {
                "model_key": model_key,
                "model_name": model_name,
                "validated_threshold": float(best_thr),
                "supports_proba": supports_proba,
                "validation_metrics": best_val_metrics,
                "test_metrics": test_metrics,
            }
        )

    selected = max(experiments, key=lambda e: e["validation_metrics"]["micro_f1"])
    selected_key = selected["model_key"]
    evaluated_at = datetime.now(timezone.utc).isoformat()

    version_dir = art_dir / "multilabel_tags" / model_version
    active_dir = art_dir / "multilabel_tags" / "active"
    version_dir.mkdir(parents=True, exist_ok=True)
    if active_dir.exists():
        shutil.rmtree(active_dir)
    active_dir.mkdir(parents=True, exist_ok=True)

    metadata = {
        "model_key": selected_key,
        "model_name": selected["model_name"],
        "model_version": model_version,
        "dataset_version": dataset_version,
        "active_tags": active_tags,
        "zero_support_tags": zero_support_tags,
        "all_taxonomy_tags": ALL_KNOWN_TAGS,
        "validated_threshold": trained[selected_key]["threshold"],
        "confidence_supported": trained[selected_key]["supports_proba"],
        "train_samples": len(train_df),
        "validation_samples": len(val_df),
        "test_samples": len(test_df),
        "vocabulary_size": len(vectorizer.vocabulary_),
        "trained_at": evaluated_at,
    }

    report = {
        "selected_model_key": selected_key,
        "model_version": model_version,
        "dataset_version": dataset_version,
        "evaluated_at": evaluated_at,
        "active_tag_count": len(active_tags),
        "zero_support_tags": zero_support_tags,
        "experiments": experiments,
    }

    for target_dir in (version_dir, active_dir):
        joblib.dump(vectorizer, target_dir / "vectorizer.joblib")
        joblib.dump(trained[selected_key]["estimator"], target_dir / "classifier.joblib")
        joblib.dump(mlb, target_dir / "mlb.joblib")
        (target_dir / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
        (target_dir / "evaluation_report.json").write_text(
            json.dumps(report, indent=2), encoding="utf-8"
        )

    if sync_db:
        repo = SQLiteRepository(settings.database_path)
        repo.init_db()
        with repo.connect() as conn:
            conn.execute("UPDATE model_metadata SET is_active = 0 WHERE task_type = 'multilabel_tags';")
            conn.execute(
                """
                INSERT INTO model_metadata (
                    model_key, model_name, model_version, task_type,
                    artifact_path, is_active, trained_at, dataset_version, status, notes
                ) VALUES (?, ?, ?, 'multilabel_tags', ?, 1, ?, ?, 'completed', ?)
                ON CONFLICT(model_key) DO UPDATE SET
                    model_name = excluded.model_name,
                    model_version = excluded.model_version,
                    artifact_path = excluded.artifact_path,
                    is_active = 1,
                    trained_at = excluded.trained_at,
                    dataset_version = excluded.dataset_version,
                    status = excluded.status,
                    notes = excluded.notes;
                """,
                (
                    selected_key,
                    selected["model_name"],
                    model_version,
                    str(version_dir),
                    evaluated_at,
                    dataset_version,
                    f"Best validation Micro F1; threshold={trained[selected_key]['threshold']}",
                ),
            )

            for item in experiments:
                tm = item["test_metrics"]
                conn.execute(
                    """
                    INSERT INTO evaluation_results (
                        task_type, model_key, model_name, representation,
                        split_evaluated, metrics_json, confusion_matrix_json,
                        labels_json, is_selected, model_version, evaluated_at
                    ) VALUES ('multilabel_tags', ?, ?, 'TF-IDF', 'test', ?, NULL, ?, ?, ?, ?)
                    ON CONFLICT(task_type, model_key) DO UPDATE SET
                        model_name = excluded.model_name,
                        metrics_json = excluded.metrics_json,
                        labels_json = excluded.labels_json,
                        is_selected = excluded.is_selected,
                        model_version = excluded.model_version,
                        evaluated_at = excluded.evaluated_at;
                    """,
                    (
                        item["model_key"],
                        item["model_name"],
                        json.dumps(
                            {
                                **tm,
                                "validated_threshold": item["validated_threshold"],
                            }
                        ),
                        json.dumps(active_tags),
                        1 if item["model_key"] == selected_key else 0,
                        model_version,
                        evaluated_at,
                    ),
                )

    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Train multi-label competitive programming tag models")
    parser.add_argument("--version", default="1.0.0")
    parser.add_argument("--no-db-sync", action="store_true")
    args = parser.parse_args()
    report = train_and_evaluate_multilabel(
        model_version=args.version,
        sync_db=not args.no_db_sync,
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
