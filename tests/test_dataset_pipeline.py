"""Tests for dataset validation, category preparation, and leakage-free splitting."""

from __future__ import annotations

import pandas as pd

from nlp.data.split import split_dataset_group_stratified, summarize_group_leakage
from nlp.data.validate import validate_raw_dataset


def test_validate_raw_dataset_filters_invalid_and_orphan_links() -> None:
    raw_q = pd.DataFrame(
        [
            {
                "question_id": 10,
                "title": "Valid Python dict key error",
                "body": "<p>Why do I get KeyError in Python?</p>",
                "tags": "python|exception",
                "source_url": "https://stackoverflow.com/questions/10",
                "creation_date": "2024-01-01T00:00:00Z",
            },
            {
                "question_id": 10,  # duplicate ID
                "title": "Duplicate ID row",
                "body": "<p>Duplicate ID body text</p>",
                "tags": "python",
                "source_url": "https://stackoverflow.com/questions/10",
                "creation_date": "2024-01-01T00:00:00Z",
            },
            {
                "question_id": -5,  # invalid ID
                "title": "Bad ID",
                "body": "<p>Body text</p>",
                "tags": "python",
                "source_url": "",
                "creation_date": "",
            },
            {
                "question_id": 20,
                "title": "Valid C++ vector crash",
                "body": "<p>std::vector&lt;int&gt; segmentation fault</p>",
                "tags": "c++|vector",
                "source_url": "https://stackoverflow.com/questions/20",
                "creation_date": "2024-01-02T00:00:00Z",
            },
        ]
    )
    raw_dups = pd.DataFrame(
        [
            {"source_question_id": 10, "target_question_id": 20, "link_type": "duplicate"},
            {"source_question_id": 10, "target_question_id": 999999, "link_type": "duplicate"},
            {"source_question_id": 20, "target_question_id": 20, "link_type": "duplicate"},
        ]
    )

    res = validate_raw_dataset(raw_q, raw_dups)
    assert res.imported_count == 4
    assert res.valid_count == 2
    assert res.invalid_count == 2
    assert len(res.valid_duplicates) == 1
    assert res.orphan_duplicate_links == 2


def test_group_aware_split_prevents_duplicate_leakage() -> None:
    rows = []
    for idx in range(1, 41):
        cat = "Debugging & Runtime Errors" if idx % 2 == 0 else "Data Structures"
        rows.append(
            {
                "question_id": idx,
                "title": f"Sample programming question {idx}",
                "body_clean": "Sample text",
                "combined_text": f"sample text {idx}",
                "category": cat,
            }
        )
    labeled = pd.DataFrame(rows)

    # Link pairs (1, 2), (2, 3), (4, 5), (6, 7), (8, 9), (10, 11)
    dups = pd.DataFrame(
        [
            {"source_question_id": 1, "target_question_id": 2, "link_type": "duplicate"},
            {"source_question_id": 2, "target_question_id": 3, "link_type": "duplicate"},
            {"source_question_id": 4, "target_question_id": 5, "link_type": "duplicate"},
            {"source_question_id": 6, "target_question_id": 7, "link_type": "duplicate"},
            {"source_question_id": 8, "target_question_id": 9, "link_type": "duplicate"},
            {"source_question_id": 10, "target_question_id": 11, "link_type": "duplicate"},
        ]
    )

    train_df, val_df, test_df = split_dataset_group_stratified(labeled, dups)
    assert len(train_df) + len(val_df) + len(test_df) == 40
    audit = summarize_group_leakage(train_df, val_df, test_df, dups)
    assert audit["cross_split_duplicate_edges"] == 0
