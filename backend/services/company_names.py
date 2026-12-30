"""Company names as people type them, matched against the names in the data.

The Target and Acquirer pickers (``GET /v1/filter-options/<field>``) and the MCP
``search_agreements`` query share this match, so both find "The Kroger Co." for
"Kroger". The names come from ``agreement_filter_option_summary``, which holds the
names of the served agreements and changes only with a release.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Literal, cast

from sqlalchemy import text

from backend.core.caching import ttl_cached
from backend.core.deps import AgreementsDeps
from backend.core.text_search import searchable_form
from backend.models.main_db import database_cache_scope

COMPANY_NAMES_TTL_SECONDS = 21600

# Every one of these matches every other: people type "The Boeing Company" for "The Boeing Co."
_LEGAL_FORMS = frozenset(
    {
        "co", "company", "cos", "companies", "corp", "corporation", "inc", "incorporated", "ltd", "limited",
        "llc", "lp", "llp", "lllp", "pllc", "plc", "sa", "ag", "nv", "bv", "se",
    }
)
_LEGAL_FORM = "~"
# A shorter query must match with its spaces: "S & Co" is not "Sco".
_MIN_JOINED_CHARS = 4


def name_words(name: str) -> list[str]:
    """The words of a name as people type it: no accents, punctuation, or "and"."""
    plain = re.sub(r"['.]", "", searchable_form(name))
    return [word for word in re.findall(r"[^\W_]+", plain) if word != "and"]


def _company_words(name: str) -> list[str]:
    """``name_words`` with one mark for the legal forms after the first word."""
    words: list[str] = []
    for word in name_words(name):
        if not words or word not in _LEGAL_FORMS:
            words.append(word)
        elif words[-1] != _LEGAL_FORM:
            words.append(_LEGAL_FORM)
    return words


@dataclass(frozen=True, slots=True)
class _CompanyName:
    name: str
    spelling: str
    # One space before each word.
    words: str
    joined: str
    # Where each word of ``joined`` starts, and where the last one ends.
    bounds: tuple[int, ...]


def _company_name(name: str) -> _CompanyName:
    # A list of buyers has a semicolon between two names. Each name ends in a legal form or as if in one.
    words: list[str] = []
    for part in name.split(";"):
        part_words = _company_words(part)
        words += part_words if part_words[-1:] == [_LEGAL_FORM] else [*part_words, _LEGAL_FORM]
    bounds = [0]
    for word in words:
        bounds.append(bounds[-1] + len(word))
    return _CompanyName(name, searchable_form(name), "".join(f" {word}" for word in words), "".join(words), tuple(bounds))


def _company_names_key(_deps: AgreementsDeps, /) -> tuple[str, str, str]:
    return database_cache_scope()


@ttl_cached(COMPANY_NAMES_TTL_SECONDS, key=_company_names_key, max_keys=2, require_dump=True)
def _company_names(deps: AgreementsDeps) -> dict[str, tuple[_CompanyName, ...]]:
    """The target and the acquirer names, each in alphabetical order.

    Sorted here, because the database reads every row a second time to sort a text column.
    """
    rows = deps.db.session.execute(
        text(
            f"""
            SELECT field_name, option_value
            FROM {deps._schema_prefix()}agreement_filter_option_summary
            WHERE field_name IN ('targets', 'acquirers')
            """
        )
    ).all()
    names: dict[str, list[_CompanyName]] = {"targets": [], "acquirers": []}
    for field, value in rows:
        if isinstance(value, str) and value.strip():
            names[cast(str, field)].append(_company_name(value))
    return {field: tuple(sorted(values, key=lambda company: (company.spelling, company.name))) for field, values in names.items()}


def matching_company_names(deps: AgreementsDeps, field: Literal["targets", "acquirers"], query: str) -> list[str]:
    """The names in which ``query`` starts the name or a later word.

    Names that start with the query come first. Case, accents, spaces, punctuation, "and",
    and the kind of legal form do not matter.
    """
    names = _company_names(deps)[field]
    words = _company_words(query)
    found = _names_with(names, words)
    if not found and len(words) > 1 and any(form.startswith(words[-1]) for form in _LEGAL_FORMS):
        # The last word can be a legal form that is still being typed, as in "Kroger Compa".
        found = _names_with(names, [*words[:-1], _LEGAL_FORM])

    spelling, start = searchable_form(query), "".join(f" {word}" for word in words)
    first: list[str] = []
    later: list[str] = []
    for company in names:
        if company.spelling.startswith(spelling) or (words and company.name in found and company.words.startswith(start)):
            first.append(company.name)
        elif company.name in found:
            later.append(company.name)
    return first + later


def _names_with(names: tuple[_CompanyName, ...], words: list[str]) -> set[str]:
    """The names that have ``words`` in this order, from the start of a word."""
    if words[:1] == ["the"] and words[1:2] not in ([], [_LEGAL_FORM]):
        # "The Procter & Gamble Company" is stored without "The".
        words = words[1:]
    # Most names have a legal form, so alone it matches only the start of a name.
    if not words or (len(words) == 1 and words[0] in _LEGAL_FORMS):
        return set()
    wanted, joined = "".join(f" {word}" for word in words), "".join(words)
    return {
        company.name
        for company in names
        if wanted in company.words
        or (len(joined) >= _MIN_JOINED_CHARS and _has_joined(company, joined, whole_words=len(words) > 1))
    }


def _has_joined(company: _CompanyName, joined: str, *, whole_words: bool) -> bool:
    """Whether ``joined`` starts at a word with the spaces left out, as "ExxonMobil" does in "Exxon Mobil Corp."

    A query of several words must also end with a word: "Sun Co" is not "Suncor".
    """
    start = company.joined.find(joined)
    while start >= 0:
        if start in company.bounds and (not whole_words or start + len(joined) in company.bounds):
            return True
        start = company.joined.find(joined, start + 1)
    return False


__all__ = ["matching_company_names", "name_words"]
