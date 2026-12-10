"""Automated tests for classification training/inference and duplicate retrieval."""

from __future__ import annotations

from pathlib import Path
import pandas as pd
import pytest

from backend.services import (
    ClassificationService,
    DuplicateDetectionService,
    ModelUnavailableError,
)
from nlp.classification.train import train_and_evaluate_classifiers
from nlp.data.split import split_dataset_group_stratified
from nlp.preprocess import combine_question_fields
from nlp.retrieval.tfidf_index import build_and_evaluate_tfidf_index


def _build_synthetic_test_corpus(tmp_path: Path) -> tuple[Path, Path]:
    """Create a synthetic corpus strictly for isolated unit testing."""
    proc_dir = tmp_path / "processed"
    raw_dir = tmp_path / "raw"
    proc_dir.mkdir(parents=True, exist_ok=True)
    raw_dir.mkdir(parents=True, exist_ok=True)

    templates = [
        (
            "Debugging & Runtime Errors",
            1,
            "c++",
            "c++|segmentation-fault",
            "Segmentation fault in C++ vector<int> erase loop",
            "Program crashes with segmentation fault when erasing elements from std::vector<int>.",
        ),
        (
            "Syntax & Compilation",
            2,
            "C++",
            "c++|compiler-errors",
            "Compiler error expected semicolon before brace in C++",
            "g++ compilation fails with syntax error expected semicolon before closing brace.",
        ),
        (
            "Algorithms & Problem Solving",
            3,
            "Python",
            "python|sorting|binary-search",
            "Binary search algorithm on rotated sorted array",
            "How to implement binary search recursion algorithm to find target in O(log n)?",
        ),
        (
            "Data Structures",
            4,
            "Java",
            "java|hash-table|binary-tree",
            "Implement balanced binary tree and hashmap lookup in Java",
            "Comparing binary search tree traversal and hashmap collision chaining data structures.",
        ),
    ]

    rows = []
    qid = 1
    for rep in range(12):
        for cat, cid, lang, tags, title, body in templates:
            full_title = f"{title} variant {rep}"
            full_body = f"{body} sample iteration {rep}"
            rows.append(
                {
                    "question_id": qid,
                    "title": full_title,
                    "body_raw": f"<p>{full_body}</p>",
                    "body_clean": full_body,
                    "combined_text": combine_question_fields(full_title, full_body, lang, tags.split("|")),
                    "tags": tags,
                    "programming_language": lang,
                    "source_url": f"https://stackoverflow.com/questions/{qid}",
                    "creation_date": "2024-01-01T00:00:00Z",
                    "category": cat,
                    "category_id": cid,
                }
            )
            qid += 1

    proc_df = pd.DataFrame(rows)
    proc_df.to_csv(proc_dir / "processed_questions.csv", index=False)

    # Create synthetic duplicate pairs within the same category
    dups_df = pd.DataFrame(
        [
            {"source_question_id": 1, "target_question_id": 5, "link_type": "duplicate"},
            {"source_question_id": 2, "target_question_id": 6, "link_type": "duplicate"},
            {"source_question_id": 3, "target_question_id": 7, "link_type": "duplicate"},
            {"source_question_id": 4, "target_question_id": 8, "link_type": "duplicate"},
            {"source_question_id": 9, "target_question_id": 13, "link_type": "duplicate"},
            {"source_question_id": 10, "target_question_id": 14, "link_type": "duplicate"},
            {"source_question_id": 11, "target_question_id": 15, "link_type": "duplicate"},
            {"source_question_id": 12, "target_question_id": 16, "link_type": "duplicate"},
        ]
    )
    dups_df.to_csv(raw_dir / "duplicate_relationships.csv", index=False)

    train_df, val_df, test_df = split_dataset_group_stratified(proc_df, dups_df)
    train_df.to_csv(proc_dir / "train.csv", index=False)
    val_df.to_csv(proc_dir / "validation.csv", index=False)
    test_df.to_csv(proc_dir / "test.csv", index=False)
    return proc_dir, raw_dir


def test_classification_and_retrieval_end_to_end_on_test_corpus(tmp_path: Path) -> None:
    proc_dir, raw_dir = _build_synthetic_test_corpus(tmp_path)
    art_dir = tmp_path / "artifacts"

    cls_report = train_and_evaluate_classifiers(
        processed_dir=proc_dir,
        artifacts_dir=art_dir,
        model_version="test-1.0.0",
        dataset_version="synthetic-test",
        sync_db=False,
    )
    assert len(cls_report["experiments"]) == 3
    assert cls_report["selected_model_key"] in {"naive_bayes", "logistic_regression", "linear_svm"}

    ret_meta = build_and_evaluate_tfidf_index(
        processed_dir=proc_dir,
        raw_dir=raw_dir,
        artifacts_dir=art_dir,
        index_version="test-1.0.0",
        top_k=5,
        sync_db=False,
    )
    assert ret_meta["indexed_count"] == 48

    # Inference via ClassificationService
    cls_svc = ClassificationService(art_dir)
    assert cls_svc.load() is True
    pred = cls_svc.predict("c++ vector<int> segmentation fault erase loop")
    assert pred.predicted_category == "Debugging & Runtime Errors"

    # Retrieval via DuplicateDetectionService
    ret_svc = DuplicateDetectionService(art_dir)
    assert ret_svc.load() is True

    # Exact match retrieval + self-match exclusion
    exact_q = combine_question_fields(
        "Segmentation fault in C++ vector<int> erase loop variant 0",
        "Program crashes with segmentation fault when erasing elements from std::vector<int>. sample iteration 0",
        "C++",
        ["c++", "segmentation-fault"],
    )
    hits_with_self, _, _ = ret_svc.retrieve(exact_q, top_k=5)
    assert len(hits_with_self) == 5
    assert hits_with_self[0].question_id == 1
    assert hits_with_self[0].similarity_score > 0.9

    hits_no_self, _, _ = ret_svc.retrieve(exact_q, top_k=5, exclude_question_id=1)
    assert all(item.question_id != 1 for item in hits_no_self)
    # Scores strictly descending
    scores = [item.similarity_score for item in hits_no_self]
    assert scores == sorted(scores, reverse=True)

    # Unrelated query returns empty list
    unrelated_hits, _, _ = ret_svc.retrieve("completely unrelated cooking recipe avocado toast", top_k=5)
    assert unrelated_hits == []


def test_missing_artifacts_raise_model_unavailable(tmp_path: Path) -> None:
    cls_svc = ClassificationService(tmp_path / "missing")
    assert cls_svc.load() is False
    with pytest.raises(ModelUnavailableError):
        cls_svc.predict("python keyerror")

    ret_svc = DuplicateDetectionService(tmp_path / "missing")
    assert ret_svc.load() is False
    with pytest.raises(ModelUnavailableError):
        ret_svc.retrieve("python keyerror")
