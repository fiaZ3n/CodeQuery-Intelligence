"""Reusable text preprocessing pipeline for training and inference.

Carefully removes Stack Exchange HTML markup while preserving programming language
identifiers (C++, C#, F#), operators (!=, ==, ++, --, ->, ::), template syntax
(vector<int>), and technical terms (segmentation fault). Never executes code.
"""

from __future__ import annotations

import html
import re
from typing import Iterable

from bs4 import BeautifulSoup

# Token pattern preserving technical identifiers, operators, template expressions,
# and standard alphanumeric words for TF-IDF vectorization.
TECHNICAL_TOKEN_PATTERN = (
    r"(?:c\+\+|c#|f#|\.net|std::[a-z_][a-z0-9_]*|[a-z_][a-z0-9_]*<[^>\s]{1,32}>|"
    r"!=|==|<=|>=|\+\+|--|->|::|<<|>>|[a-z0-9_]+(?:[+#.-][a-z0-9_]+)*)"
)
CODE_TOKEN_PATTERN = (
    r"(?:[A-Za-z_][A-Za-z0-9_]*|!=|==|<=|>=|<<|>>|//|\*\*|\+=|-=|\*=|/=|&=|\|=|\^=|[+\-*/%&|^~<>])"
)
_LINE_COMMENT_RE = re.compile(r"(?m)(?:#.*$|(?:^\s*|(?<=[;{}:])\s*)//.*$)")
_BLOCK_COMMENT_RE = re.compile(r"/\*.*?\*/", re.DOTALL)

_WHITESPACE_RE = re.compile(r"\s+")
_CODE_FENCE_RE = re.compile(r"```[a-zA-Z0-9_+-]*\n?")
_LANGUAGE_ALIASES: dict[str, str] = {
    "cpp": "C++",
    "c++": "C++",
    "csharp": "C#",
    "c#": "C#",
    "python": "Python",
    "python-3.x": "Python",
    "python-2.7": "Python",
    "java": "Java",
    "javascript": "JavaScript",
    "js": "JavaScript",
    "typescript": "TypeScript",
    "ts": "TypeScript",
    "c": "C",
    "go": "Go",
    "golang": "Go",
    "rust": "Rust",
    "sql": "SQL",
    "mysql": "SQL",
    "postgresql": "SQL",
    "php": "PHP",
    "ruby": "Ruby",
    "swift": "Swift",
    "kotlin": "Kotlin",
    "r": "R",
}


_HTML_TAGS_PATTERN = re.compile(
    r"</?(?:p|br|hr|pre|code|blockquote|ul|ol|li|a|em|strong|b|i|u|s|del|kbd|sub|sup|"
    r"h[1-6]|div|span|table|thead|tbody|tr|td|th|img)\b[^>]*>",
    re.IGNORECASE,
)
_GENERIC_ANGLE_RE = re.compile(
    r"([A-Za-z_][A-Za-z0-9_:]*)<([A-Za-z_][A-Za-z0-9_:,\s*&\[\]]{0,40})>"
)


def strip_html_safely(raw_text: str | None) -> str:
    """Strip HTML tags while decoding entities and preserving code block & generic syntax."""
    if not raw_text or not isinstance(raw_text, str):
        return ""

    # Protect C++/Java/TS generic type parameters like vector<int> from HTML tag stripping.
    protected = _GENERIC_ANGLE_RE.sub(r"\1&lt;\2&gt;", raw_text)

    if _HTML_TAGS_PATTERN.search(protected):
        soup = BeautifulSoup(protected, "html.parser")
        for tag in soup.find_all(["pre", "code"]):
            text = tag.get_text(" ", strip=False)
            tag.replace_with(f" {text} ")
        extracted = soup.get_text(" ", strip=False)
    else:
        extracted = protected

    decoded = html.unescape(extracted)
    cleaned = _CODE_FENCE_RE.sub(" ", decoded)
    return _WHITESPACE_RE.sub(" ", cleaned).strip()


def normalize_programming_text(text: str | None) -> str:
    """Normalize text carefully without stripping code tokens or operators.

    Lowercases standard prose while keeping C++, C#, vector<int>, !=, ++, and
    domain phrases like segmentation fault intact.
    """
    stripped = strip_html_safely(text)
    if not stripped:
        return ""
    lowered = stripped.lower()
    return _WHITESPACE_RE.sub(" ", lowered).strip()


def combine_question_fields(
    title: str | None,
    body: str | None,
    programming_language: str | None = None,
    tags: Iterable[str] | None = None,
) -> str:
    """Produce a single normalized NLP input string shared by training and inference."""
    clean_title = normalize_programming_text(title)
    clean_body = normalize_programming_text(body)
    clean_lang = normalize_programming_text(programming_language) if programming_language else ""
    clean_tags = " ".join(
        normalize_programming_text(t) for t in (tags or []) if t and str(t).strip()
    )

    parts = [p for p in (clean_title, clean_body, clean_lang, clean_tags) if p]
    return _WHITESPACE_RE.sub(" ", " ".join(parts)).strip()


def infer_programming_language(
    tags: Iterable[str] | None,
    explicit_language: str | None = None,
) -> str | None:
    """Resolve canonical programming language name from explicit input or tags."""
    if explicit_language and explicit_language.strip():
        key = explicit_language.strip().lower()
        return _LANGUAGE_ALIASES.get(key, explicit_language.strip())

    for tag in tags or []:
        key = str(tag).strip().lower()
        if key in _LANGUAGE_ALIASES:
            return _LANGUAGE_ALIASES[key]
    return None


def parse_tags(raw_tags: str | Iterable[str] | None) -> list[str]:
    """Parse Stack Exchange `<tag1><tag2>` or comma/space-separated tag strings."""
    if raw_tags is None:
        return []
    if not isinstance(raw_tags, str):
        return [str(t).strip().lower() for t in raw_tags if str(t).strip()]

    text = raw_tags.strip()
    if not text:
        return []
    if "<" in text and ">" in text:
        bracketed = re.findall(r"<([^>]+)>", text)
        if bracketed:
            return [t.strip().lower() for t in bracketed if t.strip()]
    return [t.strip().lower() for t in re.split(r"[,;|\s]+", text) if t.strip()]


def preprocess_code_for_nlp(code: str | None) -> str:
    """Normalize source code for algorithm/technique classification.

    Strips comments so predictions rely on code structure, keywords, library calls,
    and operators rather than natural-language prose, while preserving case and symbols.
    Never executes code.
    """
    if not code or not isinstance(code, str):
        return ""
    no_block = _BLOCK_COMMENT_RE.sub(" ", code)
    no_line = _LINE_COMMENT_RE.sub(" ", no_block)
    return _WHITESPACE_RE.sub(" ", no_line).strip()
