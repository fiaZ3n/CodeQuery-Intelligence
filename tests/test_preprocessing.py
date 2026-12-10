"""Unit tests for reusable NLP preprocessing and category mapping."""

from __future__ import annotations

from nlp.categories import CATEGORY_NAMES, map_question_to_category
from nlp.preprocess import (
    combine_question_fields,
    infer_programming_language,
    normalize_programming_text,
    parse_tags,
    preprocess_code_for_nlp,
    strip_html_safely,
)


def test_strip_html_safely_removes_tags_and_preserves_code() -> None:
    raw = (
        "<p>Why does <code>std::vector&lt;int&gt;</code> fail when <code>i != 0</code>?</p>"
        "<pre><code>for (int i = 0; i &lt; n; i++) { vec.push_back(i); }</code></pre>"
    )
    cleaned = strip_html_safely(raw)
    assert "<p>" not in cleaned
    assert "<code>" not in cleaned
    assert "std::vector<int>" in cleaned
    assert "i != 0" in cleaned
    assert "i++" in cleaned


def test_normalize_programming_text_preserves_critical_tokens() -> None:
    sample = "C++ and C# comparison: vector<int> != empty, i++ causes segmentation fault   in   loop."
    norm = normalize_programming_text(sample)
    assert "c++" in norm
    assert "c#" in norm
    assert "vector<int>" in norm
    assert "!=" in norm
    assert "++" in norm
    assert "segmentation fault" in norm
    assert "   " not in norm


def test_empty_and_invalid_inputs_return_empty_string() -> None:
    assert strip_html_safely("") == ""
    assert strip_html_safely(None) == ""
    assert normalize_programming_text("   \n\t  ") == ""
    assert combine_question_fields("", None, None, []) == ""
    # Non-string defensive check
    assert strip_html_safely(12345) == ""  # type: ignore[arg-type]


def test_parse_tags_and_language_inference() -> None:
    assert parse_tags("<c++><stdvector><segmentation-fault>") == [
        "c++",
        "stdvector",
        "segmentation-fault",
    ]
    assert parse_tags("python, pandas, dataframe") == ["python", "pandas", "dataframe"]
    assert infer_programming_language(["c++", "vector"]) == "C++"
    assert infer_programming_language(["python"], explicit_language="Python") == "Python"


def test_category_mapping_assigns_valid_categories_or_unmapped() -> None:
    res1 = map_question_to_category(
        tags=["c++", "segmentation-fault"],
        title="Segmentation fault when dereferencing null pointer",
        body_clean="Program crashes with segfault at runtime.",
    )
    assert res1.category == "Debugging & Runtime Errors"
    assert res1.category in CATEGORY_NAMES

    res2 = map_question_to_category(tags=[], title="Hello", body_clean="General question")
    assert res2.category is None
    assert res2.confidence_basis == "unmapped"


def test_preprocess_code_for_nlp_strips_comments_and_keeps_code() -> None:
    sample_code = """
    # This comment mentions dynamic programming and dp
    def binary_search(arr, target):
        lo, hi = 0, len(arr) - 1
        /* multi-line comment */
        while lo <= hi: // inline comment
            mid = (lo + hi) // 2
            if arr[mid] == target:
                return mid
        return -1
    """
    cleaned = preprocess_code_for_nlp(sample_code)
    assert "dynamic programming" not in cleaned
    assert "multi-line comment" not in cleaned
    assert "inline comment" not in cleaned
    assert "while lo <= hi:" in cleaned
    assert "(lo + hi) // 2" in cleaned
