"""Group-aware stratified dataset splitting (70% train / 15% val / 15% test).

Connected components of verified duplicate relationships are assigned to the same
split so duplicate pairs never leak between training and evaluation partitions.
"""

from __future__ import annotations

from collections import defaultdict
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold


class _UnionFind:
    def __init__(self, items: list[int]) -> None:
        self.parent: dict[int, int] = {x: x for x in items}

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[rb] = ra


def assign_duplicate_groups(
    question_ids: list[int],
    duplicates_df: pd.DataFrame | None,
) -> list[int]:
    """Assign each question ID to its duplicate connected-component group ID."""
    uf = _UnionFind(question_ids)
    qid_set = set(question_ids)

    if duplicates_df is not None and not duplicates_df.empty:
        for row in duplicates_df.itertuples(index=False):
            src = int(row.source_question_id)
            tgt = int(row.target_question_id)
            if src in qid_set and tgt in qid_set:
                uf.union(src, tgt)

    return [uf.find(qid) for qid in question_ids]


def split_dataset_group_stratified(
    labeled_df: pd.DataFrame,
    duplicates_df: pd.DataFrame | None,
    *,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split labeled questions into 70/15/15 train/validation/test without group leakage."""
    df = labeled_df.copy().reset_index(drop=True)
    if len(df) < 10:
        raise ValueError("Need at least 10 labeled questions to perform train/val/test split.")

    qids = df["question_id"].astype(int).tolist()
    groups = assign_duplicate_groups(qids, duplicates_df)
    df["duplicate_group_id"] = groups

    # Filter or verify minimum group count for StratifiedGroupKFold
    unique_groups = df["duplicate_group_id"].nunique()
    min_class_count = int(df["category"].value_counts().min())
    if unique_groups < 3 or min_class_count < 3:
        raise ValueError(
            f"Need at least 3 independent groups and 3 samples per class; found groups={unique_groups}, min_class={min_class_count}."
        )

    # Use up to 20-fold StratifiedGroupKFold (bounded by unique groups & smallest class)
    # to approximate 70 / 15 / 15 without cross-group leakage.
    n_splits = min(20, unique_groups, min_class_count)
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=random_state)

    y = df["category"].astype(str).tolist()
    fold_assignments: list[int] = [-1] * len(df)
    for fold_idx, (_, test_idx) in enumerate(sgkf.split(df, y, groups)):
        for idx in test_idx:
            fold_assignments[idx] = fold_idx

    # Allocate ~15% folds to test, ~15% to validation, remaining ~70% to train
    val_folds_count = max(1, round(n_splits * 0.15))
    test_folds_count = max(1, round(n_splits * 0.15))
    if val_folds_count + test_folds_count >= n_splits:
        val_folds_count = 1
        test_folds_count = 1

    test_folds = set(range(test_folds_count))
    val_folds = set(range(test_folds_count, test_folds_count + val_folds_count))

    split_labels = []
    for f in fold_assignments:
        if f in test_folds:
            split_labels.append("test")
        elif f in val_folds:
            split_labels.append("validation")
        else:
            split_labels.append("train")

    df["split"] = split_labels
    train_df = df[df["split"] == "train"].reset_index(drop=True)
    val_df = df[df["split"] == "validation"].reset_index(drop=True)
    test_df = df[df["split"] == "test"].reset_index(drop=True)

    # Leakage verification assertions
    train_groups = set(train_df["duplicate_group_id"])
    val_groups = set(val_df["duplicate_group_id"])
    test_groups = set(test_df["duplicate_group_id"])
    assert train_groups.isdisjoint(val_groups), "Duplicate group leaked between train and validation!"
    assert train_groups.isdisjoint(test_groups), "Duplicate group leaked between train and test!"
    assert val_groups.isdisjoint(test_groups), "Duplicate group leaked between validation and test!"

    return train_df, val_df, test_df


def summarize_group_leakage(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    duplicates_df: pd.DataFrame | None,
) -> dict[str, int]:
    """Audit cross-split duplicate edge counts (must all be zero)."""
    split_map: dict[int, str] = {}
    for name, part in (("train", train_df), ("validation", val_df), ("test", test_df)):
        for qid in part["question_id"].astype(int).tolist():
            split_map[qid] = name

    cross_edges = 0
    within_counts: dict[str, int] = defaultdict(int)
    if duplicates_df is not None and not duplicates_df.empty:
        for row in duplicates_df.itertuples(index=False):
            s = split_map.get(int(row.source_question_id))
            t = split_map.get(int(row.target_question_id))
            if s and t:
                if s != t:
                    cross_edges += 1
                else:
                    within_counts[s] += 1

    return {
        "cross_split_duplicate_edges": cross_edges,
        "within_train_edges": within_counts["train"],
        "within_validation_edges": within_counts["validation"],
        "within_test_edges": within_counts["test"],
    }
