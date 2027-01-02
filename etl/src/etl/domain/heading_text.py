"""Word helpers for reading heading titles, shared by the heading tag repairs."""

from __future__ import annotations

import re

TITLE_WORD_RE = re.compile(r"[A-Za-z][A-Za-z'\u2019-]*")
TITLE_SMALL_WORDS = frozenset(
    "a an and as at by for from in of on or the to under upon with".split()
)

# Words that open a body sentence; a heading's Title Case run ends right before
# one of them ("Number and Gender In this Agreement ...").
SENTENCE_OPENERS = frozenset(
    """
    a after all an any as at before during each except for from if in it no
    notwithstanding on prior save such subject the there this unless upon where
    whereas when with without
    """.split()
)


def strip_word(word: str) -> str:
    return word.strip("\x22\x27\u201c\u201d\u2018\u2019()[],;:.")


def is_title_case(title: str) -> bool:
    words = [w for w in TITLE_WORD_RE.findall(title) if w.lower() not in TITLE_SMALL_WORDS]
    if not words:
        return False
    capitalized = sum(1 for w in words if w[0].isupper())
    return capitalized / len(words) >= 0.8
