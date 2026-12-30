"""Compare the quote of a citation with the saved text of its source.

A citation's `excerpt` is copied from its source word for word. `missing_pieces`
finds the parts of an excerpt that the saved text does not contain, character
for character. Only these count as equal:

- white space: a table cell or a tag can put a space where the reader sees none,
  and the saved pages hold no tags, so all white space is left out on both sides;
- straight and curly quotation marks, and the kinds of dash;
- HTML entities and tags, and characters that nobody sees (a soft hyphen);
- two forms of one character (Unicode NFKC): a ligature and its letters, or the
  Greek question mark that some filings print for a semicolon;
- a period at the end of a piece.

" ... " joins the pieces of an excerpt. Upper and lower case differ. A piece must
hold whole numbers: "$1,250,000" is not a quote of "$1,250,000,000". Words have no
such rule, because the saved text joins some of them.
"""

from __future__ import annotations

import html
import re
import unicodedata
from functools import lru_cache

# A tag has an HTML name, or a name from an old EDGAR text table (<CAPTION>, <S>, <C>), and at most
# attributes: "<no fund>" is words, not a tag. The lengths have limits, so that a long broken tag does not
# make the search slow.
_TAG_RE = re.compile(
    r"</?(?:a|b|big|br|c|caption|center|div|em|fn|font|h[1-6]|hr|i|li|ol|p|page|pre|s|small|span|strike|strong|sub|sup|table|tbody"
    + r"|td|tfoot|th|thead|tr|u|ul)(?:\s[^<>=]{0,200}=[^<>]{0,1000})?\s{0,9}/?>",
    re.IGNORECASE,
)
# A comma belongs to a number only before a group of three digits: "May 5,2026" holds two numbers.
_NUMBER_RE = re.compile(r"\d+(?:,\d{3}(?!\d)|\.\d+)*")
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
    return unicodedata.normalize("NFKC", html.unescape(_TAG_RE.sub(" ", text))).translate(_SAME_CHARACTER)


@lru_cache(maxsize=4)
def _searchable(source_text: str) -> tuple[str, frozenset[int]]:
    """The text without white space, and the positions in it that are inside a number."""
    words = _plain(source_text).split()
    inside: set[int] = set()
    start = 0
    for word in words:
        for number in _NUMBER_RE.finditer(word):
            inside.update(range(start + number.start() + 1, start + number.end()))
        start += len(word)
    return "".join(words), frozenset(inside)


def _holds(source_text: str, piece: str) -> bool:
    """Whether the source holds the piece at a place where it cuts no number."""
    source, inside_number = _searchable(source_text)
    wanted = "".join(piece.removesuffix(".").split())
    at = source.find(wanted)
    while at >= 0:
        if at not in inside_number and at + len(wanted) not in inside_number:
            return True
        at = source.find(wanted, at + 1)
    return False


def missing_pieces(excerpt: str, source_text: str) -> list[str]:
    """The pieces of `excerpt` that `source_text` does not contain; [] when it holds them all.

    An excerpt without any words to compare is returned whole.
    """
    pieces = [piece.strip() for piece in _ELLIPSIS_RE.split(_plain(excerpt))]
    pieces = [piece for piece in pieces if any(ch.isalnum() for ch in piece)]
    if not pieces:
        return [excerpt]
    return [piece for piece in pieces if not _holds(source_text, piece)]


def reads_like_a_comment(excerpt: str) -> bool:
    """Whether `excerpt` has the words of a judge's own remark instead of a quote."""
    return _COMMENT_RE.search(excerpt) is not None
