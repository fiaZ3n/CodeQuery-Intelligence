"""Train, tune on validation, evaluate on held-out test, and persist classifier artifacts."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import logging
from pathlib import Path
import shutil
from typing import Any

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC

from backend.config import settings
from backend.database import SQLiteRepository
from nlp.categories import CATEGORY_TO_ID
from nlp.preprocess import TECHNICAL_TOKEN_PATTERN

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger("codequery.classification")


def _compute_metrics(y_true: list[str], y_pred: list[str], labels: list[str]) -> dict[str, Any]:
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_precision": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "macro_recall": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
        "labels": labels,
    }


def train_and_evaluate_classifiers(
    *,
    processed_dir: Path | None = None,
    artifacts_dir: Path | None = None,
    model_version: str = "1.0.0",
    dataset_version: str | None = None,
    sync_db: bool = True,
) -> dict[str, Any]:
    proc_dir = processed_dir or settings.processed_data_dir
    art_dir = artifacts_dir or settings.artifacts_dir

    train_path = proc_dir / "train.csv"
    val_path = proc_dir / "validation.csv"
    test_path = proc_dir / "test.csv"
    for p in (train_path, val_path, test_path):
        if not p.is_file():
            raise FileNotFoundError(f"Required split file not found: {p}")

    train_df = pd.read_csv(train_path)
    val_df = pd.read_csv(val_path)
    test_df = pd.read_csv(test_path)

    if dataset_version is None:
        report_path = proc_dir / "dataset_report.json"
        if report_path.is_file():
            dataset_version = json.loads(report_path.read_text(encoding="utf-8")).get(
                "dataset_version", "unknown"
            )
        else:
            dataset_version = "unknown"

    X_train_text = train_df["combined_text"].fillna("").astype(str).tolist()
    y_train = train_df["category"].astype(str).tolist()

    X_val_text = val_df["combined_text"].fillna("").astype(str).tolist()
    y_val = val_df["category"].astype(str).tolist()

    X_test_text = test_df["combined_text"].fillna("").astype(str).tolist()
    y_test = test_df["category"].astype(str).tolist()

    labels = sorted(
        set(y_train) | set(y_val) | set(y_test),
        key=lambda c: CATEGORY_TO_ID.get(c, 999),
    )

    # Fit TF-IDF strictly on training data only
    min_df = 2 if len(X_train_text) >= 40 else 1
    vectorizer = TfidfVectorizer(
        token_pattern=TECHNICAL_TOKEN_PATTERN,
        lowercase=True,
        ngram_range=(1, 2),
        min_df=min_df,
        max_features=30000,
        sublinear_tf=True,
    )
    X_train = vectorizer.fit_transform(X_train_text)
    X_val = vectorizer.transform(X_val_text)
    X_test = vectorizer.transform(X_test_text)

    candidate_specs = [
        (
            "naive_bayes",
            "TF-IDF + Multinomial Naive Bayes",
            [("alpha=0.1", MultinomialNB(alpha=0.1)), ("alpha=0.5", MultinomialNB(alpha=0.5)), ("alpha=1.0", MultinomialNB(alpha=1.0))],
        ),
        (
            "logistic_regression",
            "TF-IDF + Logistic Regression",
            [
                ("C=0.5", LogisticRegression(C=0.5, max_iter=1000, class_weight="balanced", random_state=42)),
                ("C=1.0", LogisticRegression(C=1.0, max_iter=1000, class_weight="balanced", random_state=42)),
                ("C=2.0", LogisticRegression(C=2.0, max_iter=1000, class_weight="balanced", random_state=42)),
            ],
        ),
        (
            "linear_svm",
            "TF-IDF + Linear SVM",
            [
                ("C=0.25", LinearSVC(C=0.25, class_weight="balanced", random_state=42)),
                ("C=0.5", LinearSVC(C=0.5, class_weight="balanced", random_state=42)),
                ("C=1.0", LinearSVC(C=1.0, class_weight="balanced", random_state=42)),
            ],
        ),
    ]

    results: list[dict[str, Any]] = []
    trained_models: dict[str, Any] = {}

    for model_key, model_name, configs in candidate_specs:
        best_cfg_name = ""
        best_model = None
        best_val_metrics: dict[str, Any] | None = None

        for cfg_name, estimator in configs:
            estimator.fit(X_train, y_train)
            val_pred = estimator.predict(X_val).tolist()
            val_metrics = _compute_metrics(y_val, val_pred, labels)
            if best_val_metrics is None or (
                val_metrics["macro_f1"],
                val_metrics["weighted_f1"],
            ) > (
                best_val_metrics["macro_f1"],
                best_val_metrics["weighted_f1"],
            ):
                best_cfg_name = cfg_name
                best_model = estimator
                best_val_metrics = val_metrics

        assert best_model is not None and best_val_metrics is not None
        # Evaluate selected configuration once on held-out test split
        test_pred = best_model.predict(X_test).tolist()
        test_metrics = _compute_metrics(y_test, test_pred, labels)
        trained_models[model_key] = best_model
        results.append(
            {
                "model_key": model_key,
                "model_name": model_name,
                "best_hyperparameters": best_cfg_name,
                "validation_metrics": best_val_metrics,
                "test_metrics": test_metrics,
            }
        )

    # Select best model strictly by validation Macro F1 (then validation Weighted F1)
    selected = max(
        results,
        key=lambda r: (
            r["validation_metrics"]["macro_f1"],
            r["validation_metrics"]["weighted_f1"],
        ),
    )
    selected_key = selected["model_key"]
    evaluated_at = datetime.now(timezone.utc).isoformat()

    version_dir = art_dir / "classification" / model_version
    active_dir = art_dir / "classification" / "active"
    version_dir.mkdir(parents=True, exist_ok=True)
    if active_dir.exists():
        shutil.rmtree(active_dir)
    active_dir.mkdir(parents=True, exist_ok=True)

    metadata = {
        "model_key": selected_key,
        "model_name": selected["model_name"],
        "model_version": model_version,
        "dataset_version": dataset_version,
        "best_hyperparameters": selected["best_hyperparameters"],
        "labels": labels,
        "confidence_supported": hasattr(trained_models[selected_key], "predict_proba"),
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
        "experiments": results,
    }

    for target_dir in (version_dir, active_dir):
        joblib.dump(vectorizer, target_dir / "vectorizer.joblib")
        joblib.dump(trained_models[selected_key], target_dir / "classifier.joblib")
        (target_dir / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
        (target_dir / "evaluation_report.json").write_text(
            json.dumps(report, indent=2), encoding="utf-8"
        )

    if sync_db:
        repo = SQLiteRepository(settings.database_path)
        repo.init_db()
        with repo.connect() as conn:
            conn.execute("UPDATE model_metadata SET is_active = 0 WHERE task_type = 'classification';")
            conn.execute(
                """
                INSERT INTO model_metadata (
                    model_key, model_name, model_version, task_type,
                    artifact_path, is_active, trained_at, dataset_version, status, notes
                ) VALUES (?, ?, ?, 'classification', ?, 1, ?, ?, 'completed', ?)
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
                    f"Best validation Macro F1; hyperparams={selected['best_hyperparameters']}",
                ),
            )

            for item in results:
                tm = item["test_metrics"]
                conn.execute(
                    """
                    INSERT INTO evaluation_results (
                        task_type, model_key, model_name, representation,
                        split_evaluated, metrics_json, confusion_matrix_json,
                        labels_json, is_selected, model_version, evaluated_at
                    ) VALUES ('classification', ?, ?, 'TF-IDF', 'test', ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(task_type, model_key) DO UPDATE SET
                        model_name = excluded.model_name,
                        split_evaluated = excluded.split_evaluated,
                        metrics_json = excluded.metrics_json,
                        confusion_matrix_json = excluded.confusion_matrix_json,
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
                                "accuracy": tm["accuracy"],
                                "macro_precision": tm["macro_precision"],
                                "macro_recall": tm["macro_recall"],
                                "macro_f1": tm["macro_f1"],
                                "weighted_f1": tm["weighted_f1"],
                            }
                        ),
                        json.dumps(tm["confusion_matrix"]),
                        json.dumps(tm["labels"]),
                        1 if item["model_key"] == selected_key else 0,
                        model_version,
                        evaluated_at,
                    ),
                )

    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Train & evaluate programming question classifiers")
    parser.add_argument("--version", default="1.0.0")
    parser.add_argument("--no-db-sync", action="store_true")
    args = parser.parse_args()
    report = train_and_evaluate_classifiers(
        model_version=args.version,
        sync_db=not args.no_db_sync,
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
