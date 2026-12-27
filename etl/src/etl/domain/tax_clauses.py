"""Cut the served tax clauses out of a section from its `tax.*` taxonomy labels.

The site's tax clause search reads `clauses` and `tax_clause_assignments`. A
tax label is a quote from the section, so the clause it stands for is the
printed paragraph (`<text>` element) that holds the quote. All tax ids whose
quotes fall in one paragraph go to one clause. A quote that no single
paragraph holds (for example, one that runs over a page break) becomes a
clause of its own, with the quote as its text.
"""

from __future__ import annotations

import re
import uuid
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from html import unescape

MODULE = "tax"
SOURCE_PARAGRAPH = "taxonomy_paragraph"
SOURCE_QUOTE = "taxonomy_quote"
CONTEXT_REP = "rep_warranty"
CONTEXT_OPERATIVE = "operative"

_TAG_RE = re.compile(r"<[^>]+>")
_SPACE_RE = re.compile(r"\s+")
_TEXT_BLOCK_RE = re.compile(r"<text>(.*?)</text>", re.DOTALL)
_ENUMERATOR_RE = re.compile(r"^\(\s*([a-z])\s*\)\s*", re.IGNORECASE)
_REP_ARTICLE_RE = re.compile(r"representations|warranties", re.IGNORECASE)
_REMEDY_ARTICLE_RE = re.compile(r"surviv|indemn", re.IGNORECASE)
# A tax representation: the branch, its groups and its provisions.
_REP_ID_RE = re.compile(r"tax\.(?:rep\.|nav\.reps(?:\.|$))")
# Quotes were copied by a model, so they can differ from the print in the shape of a quote mark or a dash.
_PUNCTUATION = str.maketrans(
    {"\u2018": "'", "\u2019": "'", "\u201c": '"', "\u201d": '"', "\u2013": "-", "\u2014": "-", "\u2011": "-"}
)


@dataclass(frozen=True)
class TaxQuote:
    concept_id: str
    quote: str


@dataclass(frozen=True)
class TaxClause:
    clause_uuid: str
    clause_order: int
    anchor_label: str | None
    start_char: int
    end_char: int
    clause_text: str
    source_method: str
    context_type: str
    standard_ids: tuple[str, ...]


@dataclass(frozen=True)
class _Paragraph:
    start_char: int
    end_char: int
    text: str
    key: str


def plain_text(xml_fragment: str) -> str:
    return _SPACE_RE.sub(" ", unescape(_TAG_RE.sub(" ", xml_fragment))).strip()


def match_key(value: str) -> str:
    """The form in which a quote and a paragraph are compared."""
    return _SPACE_RE.sub(" ", value.translate(_PUNCTUATION)).strip().casefold()


def context_type_for(article_title: str | None, standard_ids: Iterable[str]) -> str:
    """`rep_warranty` in a representations article, or when every id is a tax representation.

    The title of a survival or indemnification article often names the representations too
    ("Survival of Representations and Warranties; Indemnification"), so there only the ids decide.
    """
    title = article_title or ""
    if _REP_ARTICLE_RE.search(title) and not _REMEDY_ARTICLE_RE.search(title):
        return CONTEXT_REP
    ids = tuple(standard_ids)
    return CONTEXT_REP if ids and all(_REP_ID_RE.match(i) for i in ids) else CONTEXT_OPERATIVE


def _paragraphs(xml_content: str) -> list[_Paragraph]:
    found: list[_Paragraph] = []
    for match in _TEXT_BLOCK_RE.finditer(xml_content):
        text = plain_text(match.group(1))
        if text:
            found.append(_Paragraph(match.start(), match.end(), text, match_key(text)))
    return found


def _clause_uuid(agreement_uuid: str, section_uuid: str, place: str, clause_text: str) -> str:
    """The same clause keeps its uuid when labels are added or the XML version changes."""
    seed = f"tax-taxonomy|{agreement_uuid}|{section_uuid}|{place}|{clause_text}"
    return str(uuid.uuid5(uuid.NAMESPACE_URL, seed))


def build_tax_clauses(
    *,
    agreement_uuid: str,
    section_uuid: str,
    article_title: str | None,
    xml_content: str,
    quotes: Sequence[TaxQuote],
) -> list[TaxClause]:
    """The tax clauses of one section, in reading order. Quotes that no paragraph holds come last."""
    paragraphs = _paragraphs(xml_content)
    in_paragraph: dict[int, list[str]] = {}
    alone: dict[str, tuple[str, list[str]]] = {}
    for item in quotes:
        key = match_key(item.quote)
        if not key:
            continue
        index = next((i for i, paragraph in enumerate(paragraphs) if key in paragraph.key), None)
        if index is None:
            alone.setdefault(key, (_SPACE_RE.sub(" ", item.quote).strip(), []))[1].append(item.concept_id)
        else:
            in_paragraph.setdefault(index, []).append(item.concept_id)

    clauses: list[TaxClause] = []
    for index in sorted(in_paragraph):
        paragraph = paragraphs[index]
        enumerator = _ENUMERATOR_RE.match(paragraph.text)
        clauses.append(
            TaxClause(
                clause_uuid=_clause_uuid(agreement_uuid, section_uuid, str(paragraph.start_char), paragraph.text),
                clause_order=len(clauses) + 1,
                anchor_label=f"({enumerator.group(1).lower()})" if enumerator else None,
                start_char=paragraph.start_char,
                end_char=paragraph.end_char,
                clause_text=paragraph.text,
                source_method=SOURCE_PARAGRAPH,
                context_type=context_type_for(article_title, in_paragraph[index]),
                standard_ids=_distinct(in_paragraph[index]),
            )
        )
    for quote, concept_ids in alone.values():
        clauses.append(
            TaxClause(
                clause_uuid=_clause_uuid(agreement_uuid, section_uuid, "quote", quote),
                clause_order=len(clauses) + 1,
                anchor_label=None,
                start_char=0,
                end_char=len(xml_content),
                clause_text=quote,
                source_method=SOURCE_QUOTE,
                context_type=context_type_for(article_title, concept_ids),
                standard_ids=_distinct(concept_ids),
            )
        )
    return clauses


def _distinct(values: Iterable[str]) -> tuple[str, ...]:
    return tuple(sorted(set(values)))
