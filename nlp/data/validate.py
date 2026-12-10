"""Dataset validation and cleaning diagnostics."""

from __future__ import annotations

from dataclasses import dataclass
import pandas as pd

from nlp.data.ingest import DUPLICATE_COLUMNS, RAW_QUESTION_COLUMNS


@dataclass
class ValidationResult:
    valid_questions: pd.DataFrame
    invalid_questions: pd.DataFrame
    valid_duplicates: pd.DataFrame
    imported_count: int
    valid_count: int
    invalid_count: int
    missing_values: dict[str, int]
    orphan_duplicate_links: int


def validate_raw_dataset(
    raw_questions: pd.DataFrame,
    raw_duplicates: pd.DataFrame | None = None,
) -> ValidationResult:
    """Validate required schema, ID uniqueness, missingness, and duplicate edges."""
    missing_cols = [c for c in RAW_QUESTION_COLUMNS if c not in raw_questions.columns]
    if missing_cols:
        raise ValueError(f"Missing required columns in raw questions: {missing_cols}")

    df = raw_questions.copy()
    imported_count = len(df)

    missing_values: dict[str, int] = {}
    for col in RAW_QUESTION_COLUMNS:
        series = df[col]
        null_cnt = int(series.isna().sum())
        if series.dtype == object or str(series.dtype) == "str":
            empty_cnt = int((series.fillna("").astype(str).str.strip() == "").sum())
            missing_values[col] = empty_cnt
        else:
            missing_values[col] = null_cnt

    # Validate each record without silently dropping diagnostics
    df["_qid_num"] = pd.to_numeric(df["question_id"], errors="coerce")
    has_valid_id = df["_qid_num"].notna() & (df["_qid_num"] > 0)
    has_title = df["title"].fillna("").astype(str).str.strip().str.len() >= 3
    has_body = df["body"].fillna("").astype(str).str.strip().str.len() >= 5

    is_duplicate_id = df["_qid_num"].duplicated(keep="first")
    valid_mask = has_valid_id & has_title & has_body & (~is_duplicate_id)

    valid_df = df.loc[valid_mask, RAW_QUESTION_COLUMNS].copy()
    valid_df["question_id"] = valid_df["question_id"].astype(int)
    invalid_df = df.loc[~valid_mask, RAW_QUESTION_COLUMNS].copy()

    valid_ids = set(valid_df["question_id"].tolist())

    if raw_duplicates is None or raw_duplicates.empty:
        valid_dups = pd.DataFrame(columns=DUPLICATE_COLUMNS)
        orphan_count = 0
    else:
        missing_dup_cols = [c for c in DUPLICATE_COLUMNS if c not in raw_duplicates.columns]
        if missing_dup_cols:
            raise ValueError(f"Missing required duplicate columns: {missing_dup_cols}")

        dups = raw_duplicates.copy()
        dups["source_question_id"] = pd.to_numeric(dups["source_question_id"], errors="coerce")
        dups["target_question_id"] = pd.to_numeric(dups["target_question_id"], errors="coerce")
        dups = dups.dropna(subset=["source_question_id", "target_question_id"]).copy()
        dups["source_question_id"] = dups["source_question_id"].astype(int)
        dups["target_question_id"] = dups["target_question_id"].astype(int)

        in_corpus = (
            dups["source_question_id"].isin(valid_ids)
            & dups["target_question_id"].isin(valid_ids)
            & (dups["source_question_id"] != dups["target_question_id"])
        )
        orphan_count = int((~in_corpus).sum())
        valid_dups = (
            dups.loc[in_corpus, DUPLICATE_COLUMNS]
            .drop_duplicates(subset=["source_question_id", "target_question_id", "link_type"])
            .reset_index(drop=True)
        )

    return ValidationResult(
        valid_questions=valid_df.reset_index(drop=True),
        invalid_questions=invalid_df.reset_index(drop=True),
        valid_duplicates=valid_dups,
        imported_count=imported_count,
        valid_count=len(valid_df),
        invalid_count=len(invalid_df),
        missing_values=missing_values,
        orphan_duplicate_links=orphan_count,
    )
