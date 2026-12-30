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
            # MariaDB's REGEXP ignores case, so a letter that lowers to plain ASCII
            # (ſ, for example) would make the check for any accent match every text.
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


_ACCENTED_LETTERS = _accented_letters()
_ACCENT_VARIANTS = {
    base: _character_ranges(char for char, char_base in _ACCENTED_LETTERS.items() if char_base == base)
    for base in set(_ACCENTED_LETTERS.values())
}
_ACCENT_FOLDS: dict[int, str] = {
    **{ord(char): base for char, base in _ACCENTED_LETTERS.items()},
    **{code_point: "" for code_point in range(0x300, 0x370)},
    ord("œ"): "oe",
}
_TEXT_SEARCH_TERM_RE = re.compile(r"[^\W_]+(?:['’][^\W_]+)*(?:\*)?", re.UNICODE)


def _normalized_query(text_query: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", text_query).casefold().split())


def searchable_form(text: str) -> str:
    """The form in which two spellings of a word compare as equal, as in MATCH."""
    return unicodedata.normalize("NFKC", text).casefold().translate(_ACCENT_FOLDS)


def parse_text_search_terms(text_query: str) -> list[str]:
    """The words of the query in lower case, without accents."""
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


def _accented_letter_pattern(char: str) -> str:
    variants = _ACCENT_VARIANTS.get(char)
    return (f"[{char}{variants}]" if variants else re.escape(char)) + f"[{_COMBINING_MARKS}]*"


def _accented_pattern(text: str) -> str:
    """Match the text with or without accents on its letters."""
    oe = f"(?:{_accented_letter_pattern('o')}{_accented_letter_pattern('e')}|œ)"
    return oe.join("".join(map(_accented_letter_pattern, part)) for part in text.split("oe"))


def _term_pattern(term: str, *, accents: bool) -> str:
    stem = term.removesuffix("*")
    pattern = _accented_pattern(stem) if accents else re.escape(stem)
    return pattern + "[[:alnum:]_]*" if term.endswith("*") else pattern


def compile_accent_check_pattern(text_query: str) -> str:
    """Match a text that holds an accented form of any letter in the query.

    Few sections do, so this check keeps the slow accent patterns away from the others.
    """
    letters = sorted(set("".join(parse_text_search_terms(text_query))))
    variants = "".join(_ACCENT_VARIANTS.get(letter, "") for letter in letters)
    return f"[{variants}{_COMBINING_MARKS}œ]"


def compile_term_text_patterns(text_query: str, match_mode: str, *, accents: bool = False) -> list[str]:
    """Literal checks required after MATCH for an unordered term query.

    With ``accents``, the patterns also match accented spellings. They are slow, so
    use them only on a text that matches ``compile_accent_check_pattern``.
    """
    terms = dict.fromkeys(parse_text_search_terms(text_query))
    apostrophe_terms = [term for term in terms if "'" in term or "’" in term]
    if not apostrophe_terms:
        return []
    if match_mode == "any_terms":
        # MATCH does not say which candidate was found. A plain alternative
        # can satisfy the query even if every apostrophe term is absent.
        alternatives = "|".join(_term_pattern(term, accents=accents) for term in terms)
        return [f"[[:<:]](?:{alternatives})[[:>:]]"]
    return [f"[[:<:]]{_term_pattern(term, accents=accents)}[[:>:]]" for term in apostrophe_terms]


def compile_phrase_text_pattern(text_query: str, *, accents: bool = False) -> str:
    """Compile a phrase into a parameterized MariaDB REGEXP token-order filter.

    ``accents`` works as in ``compile_term_text_patterns``.
    """
    terms = parse_text_search_terms(text_query)
    _ = compile_boolean_text_query(text_query, "phrase")
    phrase_body = "[^[:alnum:]_]+".join(_term_pattern(term, accents=accents) for term in terms)
    # MariaDB REGEXP searches for a matching substring. Its native word-boundary
    # classes avoid suffix matches (for example, `no` inside `piano`) without the
    # severe scan penalty caused by boundary alternations around the expression.
    return f"[[:<:]]{phrase_body}[[:>:]]"
