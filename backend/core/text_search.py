from __future__ import annotations

import re
import unicodedata
from collections.abc import Iterable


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
# MATCH compares words with the collation of the text column (utf8mb4_unicode_ci),
# which ignores accents: "societe" finds "société", and "oe" finds "œ". It keeps
# letters such as ø, ł and æ apart. The REGEXP checks and the excerpts follow the
# same rule through the tables below, which hold each accented Latin and Greek letter.
_ACCENTED_LETTER_RANGES = (range(0xC0, 0x250), range(0x370, 0x400), range(0x1E00, 0x2000))
_COMBINING_MARKS = "\u0300-\u036f"


def _accented_letters() -> dict[str, str]:
    """Each accented letter with its base letter."""
    letters: dict[str, str] = {}
    for code_points in _ACCENTED_LETTER_RANGES:
        for char in map(chr, code_points):
            lower = char.casefold()
            # Text is stored in lower case, so a letter that lowers to plain ASCII
            # (ſ, for example) needs no entry.
            if not char.isalpha() or len(lower) != 1 or lower.isascii():
                continue
            decomposed = unicodedata.normalize("NFD", lower)
            base = "".join(part for part in decomposed if not unicodedata.combining(part))
            if base != lower:
                letters[char] = base
    return letters


def _character_ranges(chars: Iterable[str]) -> str:
    """The characters as the inside of a REGEXP character class."""
    ranges: list[list[int]] = []
    for code_point in sorted(map(ord, chars)):
        if ranges and code_point == ranges[-1][1] + 1:
            ranges[-1][1] = code_point
        else:
            ranges.append([code_point, code_point])
    return "".join(
        chr(first) if first == last else f"{chr(first)}-{chr(last)}" for first, last in ranges
    )


# Filings print curly quotes, and keyboards type straight ones. The same characters are
# in QUOTES in frontend/client/lib/normalized-matches.ts, which also has ″: NFKC turns
# that into two primes here. InnoDB splits a word at each apostrophe but U+02BC, which it
# reads as a letter, so MATCH can miss the few words printed with it.
_CURLY_APOSTROPHES = "\u2018\u2019\u201b\u2032\u02bc"
_CURLY_DOUBLE_QUOTES = "\u201c\u201d\u201e\u201f"
_ACCENTED_LETTERS = _accented_letters()
_ACCENT_VARIANTS = {
    base: _character_ranges(char for char, char_base in _ACCENTED_LETTERS.items() if char_base == base)
    for base in set(_ACCENTED_LETTERS.values())
}
_ACCENT_VARIANTS["'"] = _CURLY_APOSTROPHES
_ACCENT_FOLDS: dict[int, str] = {
    **{ord(char): base for char, base in _ACCENTED_LETTERS.items()},
    **{code_point: "" for code_point in range(0x300, 0x370)},
    ord("œ"): "oe",
    **dict.fromkeys(map(ord, _CURLY_APOSTROPHES), "'"),
    **dict.fromkeys(map(ord, _CURLY_DOUBLE_QUOTES), '"'),
}
_TEXT_SEARCH_TERM_RE = re.compile(r"[^\W_]+(?:'[^\W_]+)*(?:\*)?", re.UNICODE)


def _normalized_query(text_query: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", text_query).casefold().split())


def searchable_form(text: str) -> str:
    """The form in which two spellings of a word compare as equal, as in MATCH.

    Accents go, and each curly quote or apostrophe becomes the straight one.
    """
    return unicodedata.normalize("NFKC", text).casefold().translate(_ACCENT_FOLDS)


def parse_text_search_terms(text_query: str) -> list[str]:
    """The words of the query in lower case, without accents, with straight apostrophes."""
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
            following and (following.isalnum() or following in f"_'{_CURLY_APOSTROPHES}*")
        ):
            raise ValueError(
                "Only a single trailing `*` on a word is supported for prefix matching."
            )

    terms = _TEXT_SEARCH_TERM_RE.findall(searchable_form(normalized_query))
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


def _covered_stop_word(term: str) -> str | None:
    """The stop word that a prefix term also matches: `with` for `wit*`."""
    if not term.endswith("*"):
        return None
    stem = term[:-1].split("'")[-1]
    return min((word for word in DEFAULT_INNODB_STOPWORDS if word.startswith(stem)), default=None)


def _indexed_part(term: str) -> str | None:
    # InnoDB splits at apostrophes. Keep one indexed part per term so the
    # candidate query stays bounded. REGEXP checks the complete spelling.
    # The index holds no stop words, so a prefix that covers one finds only a part
    # of its matches and can never narrow the candidates.
    parts = term.split("'")
    if _covered_stop_word(term) is not None:
        parts.pop()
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
    broad_prefix: tuple[str, str] | None = None
    for term in terms:
        part = _indexed_part(term)
        if part is not None:
            candidates.append(part)
        elif (stop_word := _covered_stop_word(term)) is not None:
            broad_prefix = broad_prefix or (term, stop_word)
        elif match_mode != "phrase":
            raise ValueError(
                "all_terms and any_terms require an indexed part in each term. Use phrase mode for short or stop words."
            )
    # Another required term finds the candidates, and REGEXP then checks the prefix.
    # any_terms has no required term, so nothing would find the stop word.
    if broad_prefix is not None and (match_mode == "any_terms" or not candidates):
        prefix, stop_word = broad_prefix
        raise ValueError(
            f"The prefix `{prefix}` also matches `{stop_word}`, a common word that the index leaves out. "
            + ("Use a longer prefix." if match_mode == "any_terms" else "Use a longer prefix or add another word.")
        )
    if not candidates:
        raise ValueError(
            "Phrase queries must contain at least one indexed word or word prefix."
        )
    # Native InnoDB phrase evaluation is slow for common legal phrases and
    # mishandles prefix terms. The ordered REGEXP checks the candidates instead.
    marker = "" if match_mode == "any_terms" else "+"
    return " ".join(f"{marker}{part}" for part in dict.fromkeys(candidates))


def _accented_letter_pattern(char: str) -> str:
    variants = _ACCENT_VARIANTS.get(char)
    return (f"[{char}{variants}]" if variants else re.escape(char)) + f"[{_COMBINING_MARKS}]*"


def _accented_pattern(text: str) -> str:
    """Match the text with or without accents on its letters."""
    oe = f"(?:{_accented_letter_pattern('o')}{_accented_letter_pattern('e')}|œ)"
    return oe.join("".join(map(_accented_letter_pattern, part)) for part in text.split("oe"))


def _term_pattern(term: str) -> str:
    pattern = _accented_pattern(term.removesuffix("*"))
    return pattern + "[[:alnum:]_]*" if term.endswith("*") else pattern


def _whole_words(pattern: str) -> str:
    # MariaDB REGEXP searches for a matching substring. These boundaries avoid suffix
    # matches (for example, `no` inside `piano`). Every term starts with a letter or a
    # number, so `\b` means the same as `[[:<:]]` here. Before a character class,
    # `[[:<:]]` makes the scan of a text about ten times slower.
    return rf"\b{pattern}[[:>:]]"


def compile_term_text_patterns(text_query: str, match_mode: str) -> list[str]:
    """Literal checks required after MATCH for an unordered term query."""
    terms = dict.fromkeys(parse_text_search_terms(text_query))
    # MATCH sees one part of a term with an apostrophe, and nothing of a prefix that
    # covers a stop word.
    unchecked_terms = [
        term for term in terms if "'" in term or _covered_stop_word(term) is not None
    ]
    if not unchecked_terms:
        return []
    if match_mode == "any_terms":
        # MATCH does not say which candidate was found. A plain alternative
        # can satisfy the query even if every apostrophe term is absent.
        alternatives = "|".join(map(_term_pattern, terms))
        return [_whole_words(f"(?:{alternatives})")]
    return [_whole_words(_term_pattern(term)) for term in unchecked_terms]


def compile_phrase_text_pattern(text_query: str) -> str:
    """Compile a phrase into a parameterized MariaDB REGEXP token-order filter."""
    terms = parse_text_search_terms(text_query)
    _ = compile_boolean_text_query(text_query, "phrase")
    return _whole_words("[^[:alnum:]_]+".join(map(_term_pattern, terms)))
