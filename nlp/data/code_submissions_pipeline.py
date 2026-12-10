"""Real Codeforces accepted source-code dataset pipeline (code-only, no problem text)."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import logging
from pathlib import Path
from typing import Any

import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

from backend.config import settings
from nlp.preprocess import preprocess_code_for_nlp
from nlp.tags_taxonomy import TAG_GROUPS

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger("codequery.code_pipeline")

ALGO_TECHNIQUE_TAGS: list[str] = list(TAG_GROUPS["Algorithms & Techniques"])
ALGO_TAG_SET: set[str] = set(ALGO_TECHNIQUE_TAGS)


def run_code_submissions_pipeline(
    *,
    parquet_path: Path | None = None,
    processed_dir: Path | None = None,
    max_per_problem: int = 8,
    random_state: int = 42,
) -> dict[str, Any]:
    pq_file = parquet_path or (settings.raw_data_dir / "codeforces_submissions.parquet")
    if not pq_file.is_file():
        raise FileNotFoundError(f"Code submissions parquet not found: {pq_file}")

    p_dir = processed_dir or (settings.processed_data_dir / "codeforces_code")
    p_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_parquet(
        pq_file,
        columns=["contestId", "index", "tags", "programmingLanguage", "verdict", "code"],
    )
    raw_count = len(df)
    ok_df = df[df["verdict"] == "OK"].copy()
    ok_df["prob_id"] = ok_df["contestId"].astype(str) + ok_df["index"].astype(str)
    ok_df["code"] = ok_df["code"].fillna("").astype(str)
    ok_df = ok_df[(ok_df["code"].str.len() >= 30) & (ok_df["code"].str.len() <= 15000)].copy()

    records: list[dict[str, Any]] = []
    seen_code: set[str] = set()
    per_problem_counts: dict[str, int] = {}
    filtered_out = 0

    for row in ok_df.itertuples(index=False):
        prob_id = str(row.prob_id)
        if per_problem_counts.get(prob_id, 0) >= max_per_problem:
            continue

        algo_tags = [
            str(t).strip().lower()
            for t in (row.tags if row.tags is not None else [])
            if str(t).strip().lower() in ALGO_TAG_SET
        ]
        # Preserve canonical order and deduplicate
        algo_tags = [t for t in ALGO_TECHNIQUE_TAGS if t in set(algo_tags)]
        if not algo_tags:
            filtered_out += 1
            continue

        clean_code = preprocess_code_for_nlp(str(row.code))
        if len(clean_code) < 20 or clean_code in seen_code:
            filtered_out += 1
            continue

        seen_code.add(clean_code)
        per_problem_counts[prob_id] = per_problem_counts.get(prob_id, 0) + 1
        records.append(
            {
                "prob_id": prob_id,
                "programming_language": str(row.programmingLanguage or "Python"),
                "code_clean": clean_code,
                "tags": "|".join(algo_tags),
            }
        )

    clean_df = pd.DataFrame(records)

    # Strict problem-level group split (70 / 15 / 15) so solutions for the same problem
    # never appear across train/validation/test partitions.
    gss_test = GroupShuffleSplit(n_splits=1, test_size=0.15, random_state=random_state)
    train_val_idx, test_idx = next(gss_test.split(clean_df, groups=clean_df["prob_id"]))
    train_val_df = clean_df.iloc[train_val_idx].reset_index(drop=True)
    test_df = clean_df.iloc[test_idx].reset_index(drop=True)

    gss_val = GroupShuffleSplit(n_splits=1, test_size=0.15 / 0.85, random_state=random_state)
    train_idx, val_idx = next(gss_val.split(train_val_df, groups=train_val_df["prob_id"]))
    train_df = train_val_df.iloc[train_idx].reset_index(drop=True)
    val_df = train_val_df.iloc[val_idx].reset_index(drop=True)

    assert set(train_df["prob_id"]).isdisjoint(set(val_df["prob_id"]))
    assert set(train_df["prob_id"]).isdisjoint(set(test_df["prob_id"]))
    assert set(val_df["prob_id"]).isdisjoint(set(test_df["prob_id"]))

    train_df.to_csv(p_dir / "train.csv", index=False)
    val_df.to_csv(p_dir / "validation.csv", index=False)
    test_df.to_csv(p_dir / "test.csv", index=False)

    tag_counts: dict[str, int] = {t: 0 for t in ALGO_TECHNIQUE_TAGS}
    for tstr in clean_df["tags"]:
        for t in str(tstr).split("|"):
            if t in tag_counts:
                tag_counts[t] += 1

    report = {
        "dataset_source": "HuggingFace MatrixStudio/Codeforces-Python-Submissions (code-only, verdict=OK)",
        "dataset_version": "cf-code-algo-v1",
        "raw_submission_count": raw_count,
        "processed_code_count": len(clean_df),
        "unique_problems": int(clean_df["prob_id"].nunique()),
        "filtered_or_deduped_count": filtered_out,
        "split_summary": {
            "train": len(train_df),
            "validation": len(val_df),
            "test": len(test_df),
        },
        "tag_counts": tag_counts,
        "generated_at": datetime.now(timezone.utc).isoformat(),
    }
    (p_dir / "code_dataset_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare Codeforces accepted source-code dataset")
    parser.add_argument("--parquet", type=Path, default=None)
    args = parser.parse_args()
    print(json.dumps(run_code_submissions_pipeline(parquet_path=args.parquet), indent=2))


if __name__ == "__main__":
    main()
