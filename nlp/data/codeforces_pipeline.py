"""Real Codeforces competitive programming dataset ingestion, cleaning, and splitting."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import logging
from pathlib import Path
import re
from typing import Any

import httpx
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

from backend.config import settings
from nlp.preprocess import normalize_programming_text
from nlp.tags_taxonomy import ALL_KNOWN_TAGS, split_tags_and_rating

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger("codequery.codeforces")

CODEFORCES_PARQUET_URL = (
    "https://huggingface.co/api/datasets/walk-alone/codeforces-problems/parquet/default/train/0.parquet"
)

_HEADER_RE = re.compile(
    r"^(?P<idx>[A-Z][0-9A-Z]?)\.\s*(?P<title>.+?)(?=time limit per test)",
    re.DOTALL,
)
_BOILERPLATE_END_RE = re.compile(
    r"time limit per test.*?outputstandard output",
    re.IGNORECASE | re.DOTALL,
)
_VERSION_SUFFIX_RE = re.compile(r"\s*\((?:easy|hard|medium)\s+version\)\s*$", re.IGNORECASE)


def parse_codeforces_statement(raw_statement: str) -> tuple[str, str, str]:
    """Extract (problem_index, title, clean_statement) from raw Codeforces problem_statement."""
    text = str(raw_statement or "").strip()
    problem_index = ""
    title = ""

    header_match = _HEADER_RE.match(text)
    if header_match:
        problem_index = header_match.group("idx").strip()
        title = header_match.group("title").strip()

    body = _BOILERPLATE_END_RE.sub("", text, count=1).strip()
    if not body:
        body = text
    return problem_index, title, body


def _base_title_group(title: str, fallback_idx: int) -> str:
    if not title:
        return f"problem-{fallback_idx}"
    norm = _VERSION_SUFFIX_RE.sub("", title.strip().lower()).strip()
    return norm or f"problem-{fallback_idx}"


def run_codeforces_pipeline(
    *,
    parquet_path: Path | None = None,
    raw_dir: Path | None = None,
    processed_dir: Path | None = None,
    random_state: int = 42,
) -> dict[str, Any]:
    r_dir = raw_dir or settings.raw_data_dir
    p_dir = processed_dir or (settings.processed_data_dir / "codeforces")
    r_dir.mkdir(parents=True, exist_ok=True)
    p_dir.mkdir(parents=True, exist_ok=True)

    pq_file = parquet_path or (r_dir / "codeforces_problems.parquet")
    if not pq_file.is_file():
        logger.info("Downloading real Codeforces dataset from HuggingFace...")
        with httpx.stream("GET", CODEFORCES_PARQUET_URL, follow_redirects=True, timeout=120.0) as resp:
            resp.raise_for_status()
            with open(pq_file, "wb") as f:
                for chunk in resp.iter_bytes():
                    f.write(chunk)

    df = pd.read_parquet(pq_file)
    records: list[dict[str, Any]] = []
    seen_texts: set[str] = set()
    invalid_count = 0

    for idx, row in df.iterrows():
        raw_stmt = str(row.get("problem_statement") or "")
        known_tags, unknown_tags, rating = split_tags_and_rating(row.get("tags"))
        if len(raw_stmt.strip()) < 20 or not known_tags:
            invalid_count += 1
            continue

        p_idx, title, body = parse_codeforces_statement(raw_stmt)
        combined = normalize_programming_text(f"{title} {body}")
        if not combined or combined in seen_texts:
            invalid_count += 1
            continue
        seen_texts.add(combined)

        records.append(
            {
                "problem_id": f"cf-{idx}",
                "problem_index": p_idx,
                "title": title,
                "statement_clean": body,
                "combined_text": combined,
                "rating": rating if rating is not None else "",
                "tags": "|".join(known_tags),
                "unknown_tags": "|".join(unknown_tags),
                "time_limit": str(row.get("time_limit") or ""),
                "memory_limit": str(row.get("memory_limit") or ""),
                "source_platform": "Codeforces",
                "group_key": _base_title_group(title, int(idx)),
            }
        )

    clean_df = pd.DataFrame(records)
    clean_df.to_csv(r_dir / "codeforces_raw.csv", index=False)

    # Group-aware split (70% train / 15% val / 15% test) keeping Easy/Hard version pairs together
    gss_test = GroupShuffleSplit(n_splits=1, test_size=0.15, random_state=random_state)
    train_val_idx, test_idx = next(gss_test.split(clean_df, groups=clean_df["group_key"]))
    train_val_df = clean_df.iloc[train_val_idx].reset_index(drop=True)
    test_df = clean_df.iloc[test_idx].reset_index(drop=True)

    val_ratio = 0.15 / 0.85
    gss_val = GroupShuffleSplit(n_splits=1, test_size=val_ratio, random_state=random_state)
    train_idx, val_idx = next(gss_val.split(train_val_df, groups=train_val_df["group_key"]))
    train_df = train_val_df.iloc[train_idx].reset_index(drop=True)
    val_df = train_val_df.iloc[val_idx].reset_index(drop=True)

    train_df.to_csv(p_dir / "train.csv", index=False)
    val_df.to_csv(p_dir / "validation.csv", index=False)
    test_df.to_csv(p_dir / "test.csv", index=False)

    # Tag distribution summary across all 40 tags from tags.md
    tag_counts: dict[str, int] = {t: 0 for t in ALL_KNOWN_TAGS}
    for tstr in clean_df["tags"]:
        for t in str(tstr).split("|"):
            if t in tag_counts:
                tag_counts[t] += 1

    report = {
        "dataset_source": "HuggingFace walk-alone/codeforces-problems (Codeforces)",
        "dataset_version": "cf-tags-v1",
        "raw_count": len(df),
        "processed_count": len(clean_df),
        "invalid_or_deduped_count": invalid_count,
        "split_summary": {
            "train": len(train_df),
            "validation": len(val_df),
            "test": len(test_df),
        },
        "tag_counts": tag_counts,
        "zero_support_tags": [t for t, c in tag_counts.items() if c == 0],
        "generated_at": datetime.now(timezone.utc).isoformat(),
    }
    (p_dir / "codeforces_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest & prepare Codeforces multi-label dataset")
    parser.add_argument("--parquet", type=Path, default=None)
    args = parser.parse_args()
    report = run_codeforces_pipeline(parquet_path=args.parquet)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
