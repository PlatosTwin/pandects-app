"""Plain-text excerpts of section XML, shared by the REST and MCP search surfaces."""

from __future__ import annotations

import re
import unicodedata
from bisect import bisect_right
from collections.abc import Iterable
from html import unescape

from backend.core.text_search import parse_text_search_terms

_TAG_RE = re.compile(r"<[^>]+>")
_WHITESPACE_RE = re.compile(r"\s+")
# Page breaks inside section XML: `<page>69</page>` (the printed page number) and
# `<pageUUID>66af9b9a-...</pageUUID>` (the page id). Their content is not agreement
# text, so it is dropped with the element instead of leaking into excerpts as
# "... 69 66af9b9a-20dc-11f1-ac97-be44a5e954c8 ...".
_PAGE_MARKER_RE = re.compile(r"<(pageUUID|page)\b[^>]*?(?:/>|>.*?</\1\s*>)", re.DOTALL)


def _strip_tags(xml: str) -> str:
    return _TAG_RE.sub(" ", _PAGE_MARKER_RE.sub(" ", xml))


def extract_text_from_xml(xml: object) -> str:
    """Strip tags, page markers, and entities from section XML, collapsing whitespace."""
    if not isinstance(xml, str):
        return ""
    text_content = unescape(_strip_tags(xml))
    return _WHITESPACE_RE.sub(" ", text_content).strip()


def strip_xml_snippet(xml_value: object, *, max_chars: int = 220) -> str | None:
    """Leading excerpt of a section, or None when it has no text."""
    normalized = extract_text_from_xml(xml_value)
    if not normalized:
        return None
    if len(normalized) <= max_chars:
        return normalized
    return f"{normalized[: max_chars - 1].rstrip()}…"


def focused_snippet(
    text_content: str, *, focus_terms: list[str], max_chars: int
) -> tuple[str, list[str]]:
    """Excerpt centered on the earliest focus term, plus the terms that were found.

    Falls back to the leading excerpt when no focus term occurs in the text.
    """
    patterns = (
        (re.compile(re.escape(_index_form(term.strip())), re.IGNORECASE), term)
        for term in focus_terms if term.strip()
    )
    return _matched_excerpt(text_content, patterns, max_chars)


def _snippet_window(cleaned_text: str, focus_index: int | None, max_chars: int) -> str:
    if len(cleaned_text) <= max_chars:
        return cleaned_text

    start = max((focus_index or 0) - max_chars // 3, 0)
    start = min(start, len(cleaned_text) - max_chars)
    end = start + max_chars
    prefix = "..." if start > 0 else ""
    suffix = "..." if end < len(cleaned_text) else ""
    snippet = cleaned_text[start + len(prefix) : end - len(suffix)].strip()
    if suffix:
        snippet = snippet.rstrip(" .,;:")
    return prefix + snippet + suffix


def _term_pattern(term: str) -> str:
    if term.endswith("*"):
        return re.escape(term[:-1]) + r"\w*"
    return re.escape(term)


def text_match_patterns(text_query: str, match_mode: str) -> list[re.Pattern[str]]:
    """Regexes locating a text query in extracted text, mirroring the search semantics.

    ``phrase`` yields one ordered pattern; ``all_terms``/``any_terms`` yield one per term.
    A trailing ``*`` matches any word continuation, as in the search itself.
    """
    terms = parse_text_search_terms(text_query)
    if match_mode == "phrase":
        body = r"\W+".join(_term_pattern(term) for term in terms)
        return [re.compile(rf"(?<!\w){body}(?!\w)", re.IGNORECASE)]
    return [
        re.compile(rf"(?<!\w){_term_pattern(term)}(?!\w)", re.IGNORECASE)
        for term in dict.fromkeys(terms)
    ]


def _index_form(text: str) -> str:
    return unicodedata.normalize("NFKC", text).casefold()


def _source_span(text: str, start: int, end: int) -> tuple[int, int]:
    """Locate a normalized match in the original spelling, including expansions like ﬁ."""
    def prefix_length(position: int) -> int:
        return len(_index_form(text[:position]))

    # The rightmost prefix includes any composing marks. A match ending
    # partway through a ligature must include that entire source character.
    positions = range(len(text) + 1)
    left = bisect_right(positions, start, key=prefix_length) - 1
    right = bisect_right(positions, end, lo=left, key=prefix_length) - 1
    return left, right + int(prefix_length(right) < end)


def text_match_snippet(
    text_content: str, *, patterns: list[re.Pattern[str]], max_chars: int
) -> tuple[str, list[str]]:
    """Excerpt centered on the earliest text-query match, plus the matched spans.

    ``matched_terms`` holds the distinct spans as they appear in the text (for example
    ``"Termination Fee"``), so a client can highlight them without re-tokenizing.
    """
    return _matched_excerpt(text_content, ((pattern, None) for pattern in patterns), max_chars)


def _matched_excerpt(
    text_content: str, patterns: Iterable[tuple[re.Pattern[str], str | None]], max_chars: int
) -> tuple[str, list[str]]:
    cleaned_text = unicodedata.normalize("NFC", _WHITESPACE_RE.sub(" ", text_content).strip())
    if cleaned_text == "":
        return "", []
    indexed = cleaned_text if cleaned_text.isascii() else _index_form(cleaned_text)
    # Equal total lengths alone do not imply equal offsets. A contraction
    # elsewhere in the section can cancel an expansion in a matched word.
    remap = len(indexed) != len(cleaned_text) or not unicodedata.is_normalized("NFKC", cleaned_text)
    best_index: int | None = None
    matched_terms: list[str] = []
    for pattern, label in patterns:
        found = pattern.search(indexed)
        if found is None:
            continue
        start, end = found.span()
        if remap:
            start, end = _source_span(cleaned_text, start, end)
        # Focus terms echo the supplied labels. Text queries return the actual source spans.
        span = label if label is not None else cleaned_text[start:end]
        if label is not None or span not in matched_terms:
            matched_terms.append(span)
        if best_index is None or start < best_index:
            best_index = start
    return _snippet_window(cleaned_text, best_index, max_chars), matched_terms


__all__ = [
    "extract_text_from_xml",
    "focused_snippet",
    "strip_xml_snippet",
    "text_match_patterns",
    "text_match_snippet",
]
