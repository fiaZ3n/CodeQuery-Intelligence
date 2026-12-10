"""Controlled CLI pipeline for dataset ingestion, preprocessing, labeling, splitting, and DB sync."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import logging
from pathlib import Path

import pandas as pd

from backend.config import settings
from backend.database import SQLiteRepository
from nlp.categories import map_question_to_category
from nlp.data.ingest import fetch_stackexchange_api, ingest_stackexchange_xml
from nlp.data.split import split_dataset_group_stratified, summarize_group_leakage
from nlp.data.validate import validate_raw_dataset
from nlp.preprocess import (
    combine_question_fields,
    infer_programming_language,
    normalize_programming_text,
    parse_tags,
    strip_html_safely,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger("codequery.pipeline")


def run_data_pipeline(
    *,
    source_mode: str,
    dataset_version: str,
    posts_xml: Path | None = None,
    post_links_xml: Path | None = None,
    raw_csv_dir: Path | None = None,
    pages_per_tag: int = 2,
    sync_db: bool = True,
) -> dict[str, object]:
    raw_dir = settings.raw_data_dir
    proc_dir = settings.processed_data_dir
    raw_dir.mkdir(parents=True, exist_ok=True)
    proc_dir.mkdir(parents=True, exist_ok=True)

    if source_mode == "api":
        dataset_source = "Stack Exchange API v2.3 (stackoverflow)"
        raw_q_path, raw_d_path = fetch_stackexchange_api(
            raw_dir,
            pages_per_tag=pages_per_tag,
        )
    elif source_mode == "xml":
        if not posts_xml or not posts_xml.is_file():
            raise FileNotFoundError(f"Posts.xml not found: {posts_xml}")
        dataset_source = f"Stack Exchange XML Dump ({posts_xml.name})"
        raw_q_path, raw_d_path = ingest_stackexchange_xml(posts_xml, post_links_xml, raw_dir)
    elif source_mode == "csv":
        base = raw_csv_dir or raw_dir
        raw_q_path = base / "raw_questions.csv"
        raw_d_path = base / "duplicate_relationships.csv"
        if not raw_q_path.is_file():
            raise FileNotFoundError(f"raw_questions.csv not found: {raw_q_path}")
        dataset_source = f"Local Raw CSV ({raw_q_path.name})"
    else:
        raise ValueError(f"Unsupported source_mode: {source_mode}")

    raw_questions = pd.read_csv(raw_q_path)
    raw_dups = pd.read_csv(raw_d_path) if raw_d_path.is_file() else pd.DataFrame()

    val = validate_raw_dataset(raw_questions, raw_dups)
    logger.info(
        "Validated raw dataset: imported=%d, valid=%d, invalid=%d, duplicate_links=%d",
        val.imported_count,
        val.valid_count,
        val.invalid_count,
        len(val.valid_duplicates),
    )

    processed_rows: list[dict[str, object]] = []
    unmapped_rows: list[dict[str, object]] = []
    ambiguous_rows: list[dict[str, object]] = []

    for row in val.valid_questions.itertuples(index=False):
        qid = int(row.question_id)
        title_raw = str(row.title)
        body_raw = str(row.body)
        tags = parse_tags(str(row.tags) if pd.notna(row.tags) else "")

        title_clean = strip_html_safely(title_raw)
        body_clean = strip_html_safely(body_raw)
        combined_text = combine_question_fields(title=title_raw, body=body_raw, tags=tags)
        lang = infer_programming_language(tags)
        cat_res = map_question_to_category(tags=tags, title=title_clean, body_clean=body_clean)

        record = {
            "question_id": qid,
            "title": title_clean or normalize_programming_text(title_raw),
            "body_raw": body_raw,
            "body_clean": body_clean,
            "combined_text": combined_text,
            "tags": "|".join(tags),
            "programming_language": lang or "",
            "source_url": str(row.source_url) if pd.notna(row.source_url) else "",
            "creation_date": str(row.creation_date) if pd.notna(row.creation_date) else "",
            "category": cat_res.category or "",
            "category_id": cat_res.category_id if cat_res.category_id is not None else "",
            "mapping_basis": cat_res.confidence_basis,
            "is_ambiguous": cat_res.is_ambiguous,
        }
        processed_rows.append(record)
        if cat_res.category is None:
            unmapped_rows.append(record)
        elif cat_res.is_ambiguous:
            ambiguous_rows.append(record)

    processed_df = pd.DataFrame(processed_rows)
    processed_path = proc_dir / "processed_questions.csv"
    processed_df.to_csv(processed_path, index=False)

    if unmapped_rows:
        pd.DataFrame(unmapped_rows).to_csv(proc_dir / "unmapped_questions.csv", index=False)
    if ambiguous_rows:
        pd.DataFrame(ambiguous_rows).to_csv(proc_dir / "ambiguous_questions.csv", index=False)

    labeled_df = processed_df[processed_df["category"].astype(str).str.strip() != ""].copy()
    train_df, val_df, test_df = split_dataset_group_stratified(labeled_df, val.valid_duplicates)

    train_df.to_csv(proc_dir / "train.csv", index=False)
    val_df.to_csv(proc_dir / "validation.csv", index=False)
    test_df.to_csv(proc_dir / "test.csv", index=False)

    leakage_audit = summarize_group_leakage(train_df, val_df, test_df, val.valid_duplicates)
    split_map = {}
    for split_name, part in (("train", train_df), ("validation", val_df), ("test", test_df)):
        for qid in part["question_id"].astype(int).tolist():
            split_map[qid] = split_name

    summary = {
        "dataset_source": dataset_source,
        "dataset_version": dataset_version,
        "imported_question_count": val.imported_count,
        "processed_question_count": len(processed_df),
        "labeled_question_count": len(labeled_df),
        "unmapped_question_count": len(unmapped_rows),
        "ambiguous_question_count": len(ambiguous_rows),
        "invalid_record_count": val.invalid_count,
        "missing_values": val.missing_values,
        "duplicate_relationship_count": len(val.valid_duplicates),
        "orphan_duplicate_links": val.orphan_duplicate_links,
        "split_summary": {
            "train": len(train_df),
            "validation": len(val_df),
            "test": len(test_df),
        },
        "leakage_audit": leakage_audit,
        "generated_at": datetime.now(timezone.utc).isoformat(),
    }
    (proc_dir / "dataset_report.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    if sync_db:
        repo = SQLiteRepository(settings.database_path)
        repo.init_db()
        with repo.connect() as conn:
            conn.execute("DELETE FROM duplicate_relationships;")
            conn.execute("DELETE FROM questions;")
            for rec in processed_rows:
                qid = int(rec["question_id"])
                tags_list = [t for t in str(rec["tags"]).split("|") if t]
                conn.execute(
                    """
                    INSERT INTO questions (
                        question_id, title, body_raw, body_clean, combined_text,
                        category, category_id, programming_language, tags_json,
                        source_url, creation_date, split, dataset_version
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
                    """,
                    (
                        qid,
                        rec["title"],
                        rec["body_raw"],
                        rec["body_clean"],
                        rec["combined_text"],
                        rec["category"] or None,
                        int(rec["category_id"]) if rec["category_id"] != "" else None,
                        rec["programming_language"] or None,
                        json.dumps(tags_list),
                        rec["source_url"] or None,
                        rec["creation_date"] or None,
                        split_map.get(qid),
                        dataset_version,
                    ),
                )

            for dup in val.valid_duplicates.itertuples(index=False):
                conn.execute(
                    """
                    INSERT OR IGNORE INTO duplicate_relationships (
                        source_question_id, target_question_id, link_type, dataset_version
                    ) VALUES (?, ?, ?, ?);
                    """,
                    (
                        int(dup.source_question_id),
                        int(dup.target_question_id),
                        str(dup.link_type),
                        dataset_version,
                    ),
                )

            conn.execute(
                """
                INSERT INTO dataset_versions (
                    dataset_version, dataset_source, imported_question_count,
                    processed_question_count, invalid_record_count, missing_values_json,
                    duplicate_relationship_count, preprocessing_status,
                    split_summary_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(dataset_version) DO UPDATE SET
                    dataset_source = excluded.dataset_source,
                    imported_question_count = excluded.imported_question_count,
                    processed_question_count = excluded.processed_question_count,
                    invalid_record_count = excluded.invalid_record_count,
                    missing_values_json = excluded.missing_values_json,
                    duplicate_relationship_count = excluded.duplicate_relationship_count,
                    preprocessing_status = excluded.preprocessing_status,
                    split_summary_json = excluded.split_summary_json,
                    created_at = excluded.created_at;
                """,
                (
                    dataset_version,
                    dataset_source,
                    val.imported_count,
                    len(processed_df),
                    val.invalid_count,
                    json.dumps(val.missing_values),
                    len(val.valid_duplicates),
                    "completed",
                    json.dumps(summary["split_summary"]),
                    summary["generated_at"],
                ),
            )

    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="CodeQuery Intelligence Dataset Pipeline")
    parser.add_argument("--source", choices=["api", "xml", "csv"], required=True)
    parser.add_argument("--version", default="so-v1")
    parser.add_argument("--posts-xml", type=Path, default=None)
    parser.add_argument("--post-links-xml", type=Path, default=None)
    parser.add_argument("--raw-csv-dir", type=Path, default=None)
    parser.add_argument("--pages-per-tag", type=int, default=2)
    parser.add_argument("--no-db-sync", action="store_true")
    args = parser.parse_args()

    report = run_data_pipeline(
        source_mode=args.source,
        dataset_version=args.version,
        posts_xml=args.posts_xml,
        post_links_xml=args.post_links_xml,
        raw_csv_dir=args.raw_csv_dir,
        pages_per_tag=args.pages_per_tag,
        sync_db=not args.no_db_sync,
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
