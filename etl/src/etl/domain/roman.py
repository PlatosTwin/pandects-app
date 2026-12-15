"""Roman numeral conversion shared by the XML heading and page-number rules.

``roman_to_int`` reads any run of Roman letters and does not check that the
numeral is well formed ("IIII" reads as 4, "IC" as 99). Each caller checks its
own input first: a strict pattern (heading_titles), an alphabet, a limit and a
round trip (page_furniture.nonbody). reader_index keeps its own parser: it reads
lowercase article numbers and a smaller alphabet.
"""

from __future__ import annotations

_ROMAN_VALUES = {"I": 1, "V": 5, "X": 10, "L": 50, "C": 100, "D": 500, "M": 1000}
_INT_TO_ROMAN = (
    (1000, "M"),
    (900, "CM"),
    (500, "D"),
    (400, "CD"),
    (100, "C"),
    (90, "XC"),
    (50, "L"),
    (40, "XL"),
    (10, "X"),
    (9, "IX"),
    (5, "V"),
    (4, "IV"),
    (1, "I"),
)


def roman_to_int(value: str) -> int | None:
    """The value of a Roman numeral in either case, or None for an empty value or any other letter.

    Leading and trailing whitespace is ignored.
    """
    roman = value.strip().upper()
    if not roman:
        return None
    total = 0
    prev = 0
    for char in reversed(roman):
        if char not in _ROMAN_VALUES:
            return None
        current = _ROMAN_VALUES[char]
        if current < prev:
            total -= current
        else:
            total += current
            prev = current
    return total


def int_to_roman(value: int) -> str:
    """The standard uppercase Roman numeral for ``value`` ("" for 0 or less)."""
    out = ""
    for number, letters in _INT_TO_ROMAN:
        while value >= number:
            out += letters
            value -= number
    return out
