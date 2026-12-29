from __future__ import annotations

import re
import unicodedata


MAX_TEXT_QUERY_CHARS = 256
MAX_TEXT_SEARCH_TERMS = 24
MAX_ANY_TEXT_SEARCH_TERMS = 8
MAX_TEXT_PREFIX_TERMS = 4
MIN_TEXT_PREFIX_CHARS = 3
TEXT_SEARCH_MAX_STATEMENT_SECONDS = 20
TEXT_SEARCH_MODES = frozenset({"phrase", "all_terms", "any_terms"})
DEFAULT_INNODB_STOPWORDS = frozenset(
    {
        "a",
        "about",
        "an",
        "are",
        "as",
        "at",
        "be",
        "by",
        "com",
        "de",
        "en",
        "for",
        "from",
        "how",
        "i",
        "in",
        "is",
        "it",
        "la",
        "of",
        "on",
        "or",
        "that",
        "the",
        "this",
        "to",
        "und",
        "was",
        "what",
        "when",
        "where",
        "who",
        "will",
        "with",
        "www",
    }
)
_TEXT_SEARCH_TERM_RE = re.compile(r"[^\W_]+(?:['’][^\W_]+)*(?:\*)?", re.UNICODE)


def _normalized_query(text_query: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", text_query).casefold().split())


def parse_text_search_terms(text_query: str) -> list[str]:
    normalized_query = _normalized_query(text_query)
    if not normalized_query:
        raise ValueError("text_query must contain searchable text.")
    if len(normalized_query) > MAX_TEXT_QUERY_CHARS:
        raise ValueError(
            f"text_query must be at most {MAX_TEXT_QUERY_CHARS} characters."
        )

    for index, char in enumerate(normalized_query):
        if char != "*":
            continue
        previous = normalized_query[index - 1] if index else ""
        following = (
            normalized_query[index + 1]
            if index + 1 < len(normalized_query)
            else ""
        )
        if not previous.isalnum() or (
            following and (following.isalnum() or following in "_'’*")
        ):
            raise ValueError(
                "Only a single trailing `*` on a word is supported for prefix matching."
            )

    terms = _TEXT_SEARCH_TERM_RE.findall(normalized_query)
    if not terms:
        raise ValueError("text_query must contain at least one letter or number.")
    if len(terms) > MAX_TEXT_SEARCH_TERMS:
        raise ValueError(
            f"text_query may contain at most {MAX_TEXT_SEARCH_TERMS} terms."
        )

    prefix_terms = [term for term in terms if term.endswith("*")]
    if len(prefix_terms) > MAX_TEXT_PREFIX_TERMS:
        raise ValueError(
            f"text_query may contain at most {MAX_TEXT_PREFIX_TERMS} prefix terms."
        )
    if any(len(term[:-1]) < MIN_TEXT_PREFIX_CHARS for term in prefix_terms):
        raise ValueError(
            f"Prefix terms must contain at least {MIN_TEXT_PREFIX_CHARS} characters before `*`."
        )
    return terms


def validate_text_query_syntax(text_query: str) -> None:
    _ = parse_text_search_terms(text_query)


def _indexed_part(term: str) -> str | None:
    # InnoDB splits at apostrophes. Keep one indexed part per term so the
    # candidate query stays bounded. REGEXP checks the complete spelling.
    parts = term.replace("’", "'").split("'")
    return max(
        (
            part
            for part in parts
            if len(part.removesuffix("*")) >= MIN_TEXT_PREFIX_CHARS
            and part not in DEFAULT_INNODB_STOPWORDS
        ),
        key=len,
        default=None,
    )


def compile_boolean_text_query(text_query: str, match_mode: str) -> str:
    """Compile user text into bounded MariaDB BOOLEAN MODE candidate syntax."""
    if match_mode not in TEXT_SEARCH_MODES:
        raise ValueError(
            "text_match_mode must be one of: phrase, all_terms, any_terms."
        )
    terms = parse_text_search_terms(text_query)
    if match_mode == "any_terms" and len(terms) > MAX_ANY_TEXT_SEARCH_TERMS:
        raise ValueError(
            f"any_terms queries may contain at most {MAX_ANY_TEXT_SEARCH_TERMS} terms."
        )
    candidates: list[str] = []
    for term in terms:
        part = _indexed_part(term)
        if part is not None:
            candidates.append(part)
        elif match_mode != "phrase":
            raise ValueError(
                "all_terms and any_terms require an indexed part in each term. Use phrase mode for short or stop words."
            )
    if not candidates:
        raise ValueError(
            "Phrase queries must contain at least one indexed word or word prefix."
        )
    # Native InnoDB phrase evaluation is slow for common legal phrases and
    # mishandles prefix terms. The ordered REGEXP checks the candidates instead.
    marker = "" if match_mode == "any_terms" else "+"
    return " ".join(f"{marker}{part}" for part in dict.fromkeys(candidates))


def _term_pattern(term: str) -> str:
    escaped = re.escape(term.removesuffix("*"))
    return escaped + "[[:alnum:]_]*" if term.endswith("*") else escaped


def compile_term_text_patterns(text_query: str, match_mode: str) -> list[str]:
    """Literal checks required after MATCH for an unordered term query."""
    terms = dict.fromkeys(parse_text_search_terms(text_query))
    apostrophe_terms = [term for term in terms if "'" in term or "’" in term]
    if not apostrophe_terms:
        return []
    if match_mode == "any_terms":
        # MATCH does not say which candidate was found. A plain alternative
        # can satisfy the query even if every apostrophe term is absent.
        alternatives = "|".join(_term_pattern(term) for term in terms)
        return [f"[[:<:]](?:{alternatives})[[:>:]]"]
    return [f"[[:<:]]{_term_pattern(term)}[[:>:]]" for term in apostrophe_terms]


def compile_phrase_text_pattern(text_query: str) -> str:
    """Compile a phrase into a parameterized MariaDB REGEXP token-order filter."""
    terms = parse_text_search_terms(text_query)
    _ = compile_boolean_text_query(text_query, "phrase")
    phrase_body = "[^[:alnum:]_]+".join(_term_pattern(term) for term in terms)
    # MariaDB REGEXP searches for a matching substring. Its native word-boundary
    # classes avoid suffix matches (for example, `no` inside `piano`) without the
    # severe scan penalty caused by boundary alternations around the expression.
    return f"[[:<:]]{phrase_body}[[:>:]]"
