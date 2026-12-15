# pyright: reportPrivateUsage=false
"""Reader index: outline, defined terms and cross-references for one agreement XML.

Pure package, no DB code: an XML string goes in and a JSON-ready payload comes
out. See docs/plans/smart-reader.md (Section 6) for the design and the anchor
contract. In short:

- An anchor is ``{"s": container, "t": ordinal}``. ``container`` is the uuid of
  the nearest enclosing ``<section>`` or ``<article>``, or the region tag
  (``frontMatter``, ``body``, ``backMatter``, ...) for text outside them.
  ``t`` counts every ``<text>`` element in that container in document order,
  including text inside ``<definition>``.
- Spans are ``[start, end)`` in UTF-16 code units over the entity-decoded text
  of that ``<text>`` element, the string the React reader renders.

Rule of thumb throughout: a wrong link is worse than no link.

Modules, each importing only the ones above it:

- ``numbering``: Roman numerals and printed section numbers.
- ``texts``: the anchor walk over ``<text>`` elements and the text hash.
- ``outline``: articles, sections, paragraphs and attachments.
- ``definitions``: defined-term declarations and the forms of their uses.
- ``xrefs``: finding cross-references and resolving them.
- ``payload``: ``build_reader_index``, ``reader_index_row`` and ``ENRICHER_VERSION``.

The modules share underscore names with each other. This file re-exports the
names that code outside the package imports.
"""

from etl.domain.reader_index.definitions import _term_forms
from etl.domain.reader_index.numbering import SECTION_NUM, _norm_num, _roman_to_int
from etl.domain.reader_index.outline import ARTICLE_NUM
from etl.domain.reader_index.payload import (
    ENRICHER_VERSION,
    OWN_NUMBER,
    PAYLOAD_SCHEMA,
    _glossary_exhibit_texts,
    _index_pairs,
    build_reader_index,
    reader_index_row,
)
from etl.domain.reader_index.texts import _collect_texts, _Text, text_hash
from etl.domain.reader_index.xrefs import _find_refs

__all__ = [
    "ARTICLE_NUM",
    "ENRICHER_VERSION",
    "OWN_NUMBER",
    "PAYLOAD_SCHEMA",
    "SECTION_NUM",
    "_Text",
    "_collect_texts",
    "_find_refs",
    "_glossary_exhibit_texts",
    "_index_pairs",
    "_norm_num",
    "_roman_to_int",
    "_term_forms",
    "build_reader_index",
    "reader_index_row",
    "text_hash",
]
