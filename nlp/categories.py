"""Authoritative 7-class category definitions and deterministic tag/text mapping."""

from __future__ import annotations

from dataclasses import dataclass
import re

CATEGORIES: list[tuple[int, str]] = [
    (1, "Debugging & Runtime Errors"),
    (2, "Syntax & Compilation"),
    (3, "Algorithms & Problem Solving"),
    (4, "Data Structures"),
    (5, "Complexity & Performance"),
    (6, "Language & API Usage"),
    (7, "Programming Concepts & Theory"),
]

ID_TO_CATEGORY: dict[int, str] = dict(CATEGORIES)
CATEGORY_TO_ID: dict[str, int] = {name: cid for cid, name in CATEGORIES}
CATEGORY_NAMES: list[str] = [name for _, name in CATEGORIES]

# Tag rules ordered by specificity; evaluated together with title/body cues so
# a single general language tag (e.g. "python", "c++") does not force one class.
TAG_CATEGORY_RULES: dict[str, str] = {
    # 1. Debugging & Runtime Errors
    "debugging": "Debugging & Runtime Errors",
    "runtime-error": "Debugging & Runtime Errors",
    "segmentation-fault": "Debugging & Runtime Errors",
    "segfault": "Debugging & Runtime Errors",
    "nullpointerexception": "Debugging & Runtime Errors",
    "exception": "Debugging & Runtime Errors",
    "traceback": "Debugging & Runtime Errors",
    "stack-trace": "Debugging & Runtime Errors",
    "memory-leaks": "Debugging & Runtime Errors",
    "valgrind": "Debugging & Runtime Errors",
    "gdb": "Debugging & Runtime Errors",
    "crash": "Debugging & Runtime Errors",
    "undefined-behavior": "Debugging & Runtime Errors",
    # 2. Syntax & Compilation
    "syntax": "Syntax & Compilation",
    "syntax-error": "Syntax & Compilation",
    "compiler-errors": "Syntax & Compilation",
    "compilation": "Syntax & Compilation",
    "linker-errors": "Syntax & Compilation",
    "linker": "Syntax & Compilation",
    "gcc": "Syntax & Compilation",
    "clang": "Syntax & Compilation",
    "javac": "Syntax & Compilation",
    "msbuild": "Syntax & Compilation",
    "parse-error": "Syntax & Compilation",
    "indentation": "Syntax & Compilation",
    "preprocessor": "Syntax & Compilation",
    # 3. Algorithms & Problem Solving
    "algorithm": "Algorithms & Problem Solving",
    "algorithms": "Algorithms & Problem Solving",
    "sorting": "Algorithms & Problem Solving",
    "searching": "Algorithms & Problem Solving",
    "binary-search": "Algorithms & Problem Solving",
    "dynamic-programming": "Algorithms & Problem Solving",
    "recursion": "Algorithms & Problem Solving",
    "backtracking": "Algorithms & Problem Solving",
    "greedy": "Algorithms & Problem Solving",
    "graph-algorithm": "Algorithms & Problem Solving",
    "shortest-path": "Algorithms & Problem Solving",
    "dijkstra": "Algorithms & Problem Solving",
    "breadth-first-search": "Algorithms & Problem Solving",
    "depth-first-search": "Algorithms & Problem Solving",
    "regex": "Algorithms & Problem Solving",
    # 4. Data Structures
    "data-structures": "Data Structures",
    "arrays": "Data Structures",
    "list": "Data Structures",
    "linked-list": "Data Structures",
    "dictionary": "Data Structures",
    "hashmap": "Data Structures",
    "hash-table": "Data Structures",
    "set": "Data Structures",
    "tree": "Data Structures",
    "binary-tree": "Data Structures",
    "binary-search-tree": "Data Structures",
    "graph": "Data Structures",
    "stack": "Data Structures",
    "queue": "Data Structures",
    "heap": "Data Structures",
    "priority-queue": "Data Structures",
    "stdvector": "Data Structures",
    "vector": "Data Structures",
    "dataframe": "Data Structures",
    # 5. Complexity & Performance
    "performance": "Complexity & Performance",
    "optimization": "Complexity & Performance",
    "time-complexity": "Complexity & Performance",
    "space-complexity": "Complexity & Performance",
    "big-o": "Complexity & Performance",
    "complexity-theory": "Complexity & Performance",
    "memory-management": "Complexity & Performance",
    "benchmarking": "Complexity & Performance",
    "profiling": "Complexity & Performance",
    "multithreading": "Complexity & Performance",
    "concurrency": "Complexity & Performance",
    "caching": "Complexity & Performance",
    # 6. Language & API Usage
    "api": "Language & API Usage",
    "standard-library": "Language & API Usage",
    "stl": "Language & API Usage",
    "linq": "Language & API Usage",
    "streams": "Language & API Usage",
    "pandas": "Language & API Usage",
    "numpy": "Language & API Usage",
    "asyncio": "Language & API Usage",
    "collections": "Language & API Usage",
    "file-io": "Language & API Usage",
    "json": "Language & API Usage",
    "datetime": "Language & API Usage",
    "string-formatting": "Language & API Usage",
    "generics": "Language & API Usage",
    "lambda": "Language & API Usage",
    # 7. Programming Concepts & Theory
    "oop": "Programming Concepts & Theory",
    "object-oriented": "Programming Concepts & Theory",
    "inheritance": "Programming Concepts & Theory",
    "polymorphism": "Programming Concepts & Theory",
    "functional-programming": "Programming Concepts & Theory",
    "design-patterns": "Programming Concepts & Theory",
    "type-theory": "Programming Concepts & Theory",
    "closures": "Programming Concepts & Theory",
    "scope": "Programming Concepts & Theory",
    "immutability": "Programming Concepts & Theory",
    "pass-by-reference": "Programming Concepts & Theory",
    "pass-by-value": "Programming Concepts & Theory",
    "pointers": "Programming Concepts & Theory",
    "language-agnostic": "Programming Concepts & Theory",
}

TEXT_CUES: list[tuple[str, re.Pattern[str]]] = [
    (
        "Debugging & Runtime Errors",
        re.compile(
            r"\b(segmentation fault|segfault|traceback|exception|nullpointerexception|stack overflow|core dumped|runtime error|crash(?:es|ing)?|debug(?:ging)?|keyerror|indexerror|typeerror|valueerror|attributeerror|undefined reference|memory leak)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "Syntax & Compilation",
        re.compile(
            r"\b(syntax error|syntaxerror|compile(?:r|ation)? error|failed to compile|expected [';})]|unexpected token|linker error|unresolved external|invalid syntax|indentationerror|cannot find symbol)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "Complexity & Performance",
        re.compile(
            r"\b(time complexity|space complexity|big[- ]?o|o\(n|o\(log|performance|optimize|optimization|faster|speed up|bottleneck|benchmark|memory usage|latency)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "Algorithms & Problem Solving",
        re.compile(
            r"\b(algorithm|sort(?:ing)?|binary search|dynamic programming|memoization|recursion|recursive|bfs|dfs|shortest path|permutation|combination|palindrome|subarray|substring)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "Data Structures",
        re.compile(
            r"\b(linked list|binary tree|hash ?map|hash ?table|dictionary|priority queue|heap|trie|matrix|2d array|vector<|std::vector|std::map|dataframe)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "Programming Concepts & Theory",
        re.compile(
            r"\b(difference between|what is the difference|polymorphism|inheritance|encapsulation|abstraction|closure|pass by reference|pass by value|immutable|mutable|design pattern|SOLID|covariant)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "Language & API Usage",
        re.compile(
            r"\b(how to|how do i|convert|parse|format|library|module|import|standard library|method|function|iterator|decorator|async|await|stream|lambda|api)\b",
            re.IGNORECASE,
        ),
    ),
]


@dataclass(frozen=True)
class CategoryMappingResult:
    category: str | None
    category_id: int | None
    confidence_basis: str
    is_ambiguous: bool
    matched_categories: tuple[str, ...]


def map_question_to_category(
    tags: list[str],
    title: str = "",
    body_clean: str = "",
) -> CategoryMappingResult:
    """Map a programming question deterministically to one primary category.

    Because Stack Overflow questions can carry multiple tags (and general language
    tags like `python` or `c++` do not uniquely determine problem intent), we score
    category evidence from both specific tags and explicit title/body textual cues.
    Records with zero evidence are marked unmapped (`category=None`); records with
    competing top scores are flagged `is_ambiguous=True` for inspection.
    """
    scores: dict[str, float] = {name: 0.0 for name in CATEGORY_NAMES}
    normalized_tags = [t.strip().lower() for t in tags if t and t.strip()]

    for tag in normalized_tags:
        mapped = TAG_CATEGORY_RULES.get(tag)
        if mapped:
            scores[mapped] += 2.0

    combined = f"{title}\n{body_clean}"
    for cat_name, pattern in TEXT_CUES:
        matches = pattern.findall(combined)
        if matches:
            # Language & API Usage cue is broad, so weight it slightly lower than error/complexity cues
            weight = 0.8 if cat_name == "Language & API Usage" else 1.5
            scores[cat_name] += min(3, len(matches)) * weight

    ranked = sorted(
        ((cat, score) for cat, score in scores.items() if score > 0.0),
        key=lambda item: (-item[1], CATEGORY_TO_ID[item[0]]),
    )
    if not ranked:
        return CategoryMappingResult(
            category=None,
            category_id=None,
            confidence_basis="unmapped",
            is_ambiguous=False,
            matched_categories=(),
        )

    top_cat, top_score = ranked[0]
    tied_or_close = [cat for cat, sc in ranked if abs(sc - top_score) < 0.25]
    is_ambiguous = len(tied_or_close) > 1
    basis = "tags+text" if any(t in TAG_CATEGORY_RULES for t in normalized_tags) else "text_cues"

    return CategoryMappingResult(
        category=top_cat,
        category_id=CATEGORY_TO_ID[top_cat],
        confidence_basis=basis,
        is_ambiguous=is_ambiguous,
        matched_categories=tuple(cat for cat, _ in ranked),
    )
