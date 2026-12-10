"""Tests for tags.md taxonomy, rating separation, and multi-label tag classification."""

from __future__ import annotations

from pathlib import Path
import pandas as pd

from backend.services import MultiLabelTagService
from nlp.classification.train_multilabel import train_and_evaluate_multilabel
from nlp.data.codeforces_pipeline import parse_codeforces_statement
from nlp.tags_taxonomy import ALL_KNOWN_TAGS, split_tags_and_rating


def test_split_tags_and_rating_preserves_unknown_and_separates_rating() -> None:
    known, unknown, rating = split_tags_and_rating(
        "['binary search', 'greedy', 'games', 'custom-unknown-tag', '*1900']"
    )
    assert rating == 1900
    assert known == ["binary search", "greedy", "games"]
    assert unknown == ["custom-unknown-tag"]
    assert len(ALL_KNOWN_TAGS) == 40


def test_parse_codeforces_statement_strips_header_boilerplate() -> None:
    raw = (
        "B. Binary Ladder\n"
        "time limit per test2 secondsmemory limit per test256 megabytes"
        "inputstandard inputoutputstandard output"
        "Find the maximum step x using binary search."
    )
    idx, title, body = parse_codeforces_statement(raw)
    assert idx == "B"
    assert "Binary Ladder" in title
    assert "time limit per test" not in body
    assert "binary search" in body


def test_multilabel_train_and_service_inference_on_test_corpus(tmp_path: Path) -> None:
    """Train and run MultiLabelTagService on a small synthetic test-only corpus."""
    proc_dir = tmp_path / "processed"
    art_dir = tmp_path / "artifacts"
    proc_dir.mkdir(parents=True, exist_ok=True)

    base_rows = [
        ("binary search|greedy", "Find maximum x using binary search and greedy steps"),
        ("dp|math", "Count number of ways modulo prime using dynamic programming dp"),
        ("graphs|dfs and similar|trees", "Traverse tree edges with dfs and find shortest path in graph"),
        ("data structures|dsu", "Merge disjoint sets using dsu union find data structures"),
    ]
    train_rows = []
    val_rows = []
    test_rows = []
    for rep in range(8):
        for tags, text in base_rows:
            train_rows.append({"combined_text": f"{text} {rep}", "tags": tags})
    for rep in range(2):
        for tags, text in base_rows:
            val_rows.append({"combined_text": f"{text} val {rep}", "tags": tags})
            test_rows.append({"combined_text": f"{text} test {rep}", "tags": tags})

    pd.DataFrame(train_rows).to_csv(proc_dir / "train.csv", index=False)
    pd.DataFrame(val_rows).to_csv(proc_dir / "validation.csv", index=False)
    pd.DataFrame(test_rows).to_csv(proc_dir / "test.csv", index=False)

    report = train_and_evaluate_multilabel(
        processed_dir=proc_dir,
        artifacts_dir=art_dir,
        model_version="test-ml-1.0",
        dataset_version="synthetic-test",
        sync_db=False,
    )
    assert len(report["experiments"]) == 3

    svc = MultiLabelTagService(art_dir)
    assert svc.load() is True
    res = svc.predict_tags("find maximum x using binary search and greedy steps")
    predicted_names = {item["tag"] for item in res.tags + res.candidate_tags}
    assert "binary search" in predicted_names or "greedy" in predicted_names
