"""Compare the quote of a citation with the saved text of its source.

A citation's `excerpt` is copied from its source word for word. `missing_pieces`
finds the parts of an excerpt that the saved text does not contain, character
for character. Only these count as equal:

- white space: a table cell or a tag can put a space where the reader sees none,
  and the saved pages hold no tags, so all white space is left out on both sides;
- straight and curly quotation marks, and the kinds of dash;
- HTML entities and tags, and characters that nobody sees (a soft hyphen);
- a period at the end of a piece.

" ... " joins the pieces of an excerpt. Upper and lower case differ.
"""

from __future__ import annotations

import html
import re
from functools import lru_cache

# A tag has a name and, at most, attributes: "<no indication of a fund>" is words, not a tag.
_TAG_RE = re.compile(r"</?[a-zA-Z][\w:-]*(?:\s[^<>]*=[^<>]*)?\s*/?>|<!--.*?-->", re.DOTALL)
_ELLIPSIS_RE = re.compile(r"\[\s*(?:\u2026|(?:\.\s*){3,})\]|\u2026|(?:\.\s*){3,}")
_SAME_CHARACTER = str.maketrans(
    {
        **dict.fromkeys("\u201c\u201d\u201e\u201f\u0093\u0094", '"'),
        **dict.fromkeys("\u2018\u2019\u201a\u201b\u0091\u0092", "'"),
        **dict.fromkeys("\u2010\u2011\u2012\u2013\u2014\u2015\u2212\u0096\u0097", "-"),
        **dict.fromkeys("\u00ad\u200b\u2060\ufeff"),
    }
)

# Words that a comment has and a quote does not. The remark in brackets must end the excerpt.
_COMMENT_RE = re.compile(
    r"no indication|indicating that|consistent with"
    + r"|[\[(][^\[\]()]*(?:NAICS|private equity|indicat)[^\[\]()]*[\])]\W*$",
    re.IGNORECASE,
)


def _plain(text: str) -> str:
    return html.unescape(_TAG_RE.sub(" ", text)).translate(_SAME_CHARACTER)


@lru_cache(maxsize=4)
def _searchable(source_text: str) -> str:
    return "".join(_plain(source_text).split())


def missing_pieces(excerpt: str, source_text: str) -> list[str]:
    """The pieces of `excerpt` that `source_text` does not contain; [] when it holds them all.

    An excerpt without any words to compare is returned whole.
    """
    source = _searchable(source_text)
    pieces = [piece.strip() for piece in _ELLIPSIS_RE.split(_plain(excerpt))]
    pieces = [piece for piece in pieces if any(ch.isalnum() for ch in piece)]
    if not pieces:
        return [excerpt]
    return [piece for piece in pieces if "".join(piece.removesuffix(".").split()) not in source]


def reads_like_a_comment(excerpt: str) -> bool:
    """Whether `excerpt` has the words of a judge's own remark instead of a quote."""
    return _COMMENT_RE.search(excerpt) is not None
