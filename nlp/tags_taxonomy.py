"""Authoritative competitive programming tag taxonomy from tags.md."""

from __future__ import annotations

import ast
import re
from typing import Iterable

TAG_GROUPS: dict[str, list[str]] = {
    "Algorithms & Techniques": [
        "implementation",
        "greedy",
        "dp",
        "brute force",
        "constructive algorithms",
        "divide and conquer",
        "binary search",
        "two pointers",
        "bitmasks",
        "meet-in-the-middle",
        "ternary search",
        "sortings",
    ],
    "Data Structures": [
        "data structures",
        "dsu",
        "segment tree",
        "fenwick tree",
        "sparse table",
        "hashing",
    ],
    "Graph Algorithms": [
        "graphs",
        "dfs and similar",
        "trees",
        "shortest paths",
        "flows",
        "graph matchings",
        "2-sat",
    ],
    "Mathematics": [
        "math",
        "number theory",
        "combinatorics",
        "geometry",
        "probabilities",
        "matrices",
        "chinese remainder theorem",
    ],
    "Strings": [
        "strings",
        "string suffix structures",
        "expression parsing",
    ],
    "Specialized Topics": [
        "games",
        "interactive",
        "fft",
        "schedules",
        "*special",
    ],
}

ALL_KNOWN_TAGS: list[str] = [tag for tags in TAG_GROUPS.values() for tag in tags]
KNOWN_TAG_SET: set[str] = set(ALL_KNOWN_TAGS)
TAG_TO_GROUP: dict[str, str] = {
    tag: group for group, tags in TAG_GROUPS.items() for tag in tags
}

_RATING_TAG_RE = re.compile(r"^\*(\d{3,4})$")


def parse_raw_tag_list(raw_tags: str | Iterable[str] | None) -> list[str]:
    """Parse list-like or stringified Python list / pipe-separated tag fields."""
    if raw_tags is None:
        return []
    if isinstance(raw_tags, str):
        text = raw_tags.strip()
        if not text:
            return []
        if text.startswith("[") and text.endswith("]"):
            try:
                parsed = ast.literal_eval(text)
                if isinstance(parsed, (list, tuple)):
                    return [str(t).strip().lower() for t in parsed if str(t).strip()]
            except (ValueError, SyntaxError):
                pass
        return [t.strip().lower() for t in re.split(r"[,|]+", text) if t.strip()]
    return [str(t).strip().lower() for t in raw_tags if str(t).strip()]


def split_tags_and_rating(
    raw_tags: str | Iterable[str] | None,
) -> tuple[list[str], list[str], int | None]:
    """Separate problem difficulty ratings (*3000) from problem tags.

    Returns (known_tags, unknown_tags, extracted_rating).
    Unknown tags are preserved rather than silently discarded per tags.md.
    """
    parsed = parse_raw_tag_list(raw_tags)
    known: list[str] = []
    unknown: list[str] = []
    rating: int | None = None

    for token in parsed:
        m = _RATING_TAG_RE.match(token)
        if m:
            rating = int(m.group(1))
            continue
        if token in KNOWN_TAG_SET:
            if token not in known:
                known.append(token)
        else:
            if token not in unknown:
                unknown.append(token)

    return known, unknown, rating
