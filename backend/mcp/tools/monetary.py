"""Find the money amounts in the text of a section."""

from __future__ import annotations

import re


_AMOUNT_SCALE = r"(?i:billion|million|trillion|thousand|bn|mn|tn|mm|bln|mln|trn|[bmtk])\b"
# XML wraps and list separators both become spaces. Before appending a
# nonzero three-digit group, look past its thousands, cents, and scale.
# If the number introduces a noun phrase, treat it as a new quantity by
# default. Enumerating every possible share class or asset is unreliable.
_HYPHEN = r"[-‐‑‒–]"
_SCALE_SUFFIX = rf"(?:\s*{_AMOUNT_SCALE}|{_HYPHEN}(?i:thousand|million|billion|trillion)\b)"
_DOLLAR_UNIT = r"(?:U\.?S\.?\s+)?dollars?"
_DOLLAR_SUFFIX = rf"\s+(?i:(?:billion|million|trillion|thousand)\s+{_DOLLAR_UNIT})\b"
# Payment terms can follow the amount directly or after an adverb.
# Keep option modifiers such as "at the money" out of both cases.
_PAYMENT_CLAUSE = rf"""
    (?: (?:in|at|within)(?!\s+the\s+money\b)
        | (?:after|before)(?!\s+tax\b) | during | following | upon | on | by
        | to | into | (?:prior|pursuant|subsequent|subject|equal)\s+to
        | (?:net|inclusive|exclusive|free|in\s+respect|in\s+lieu)\s+of
        | (?:together|along)\s+with | without | including | excluding
        | of\s+(?:the\s+)?(?:total\s+|aggregate\s+)?(?:consideration|price|amount|payment|proceeds|cash|debt|indebtedness)
        | worth\s+of | (?:multiplied|divided|reduced|increased)\s+by
        | adjusted\s+(?:for|by|pursuant\s+to|in\s+accordance\s+with)
        | (?:set\s+forth|specified|described)\s+in
        | held\s+by | outstanding\s+(?:as\s+of|at|under|on)
        | except\s+as | regardless\s+of
        | (?:no|not)\s+later\s+than
    ) \b (?!{_HYPHEN})
"""
# A qualifier can end a payment or introduce another limit. "Immediately
# exercisable" and "individually numbered" describe a separate quantity.
_PAYMENT_QUALIFIER = rf"""
    (?:(?:either|both)\s+)?
    (?:individually|immediately|promptly|initially|concurrently|simultaneously|subsequently
       |annually|semiannually|quarterly|monthly|weekly|daily|yearly|hourly)
    (?=\s*(?: $ | [.,;:]
        | {_PAYMENT_CLAUSE} | (?:payable|due) \b (?!{_HYPHEN})
        | (?:and|or) \s+ (?:[A-Z]{{0,3}}\$|\d|in\s+the\s+aggregate\b)
    ))
"""
_AFTER_AMOUNT = rf"""
    (?:
        # "solely in cash" continues the amount, "fully vested shares" does not.
        (?:[a-z]{{2,24}}ly\s+)? {_PAYMENT_CLAUSE}
        | as | for | from | with | under | plus | less | minus
        | and | or | but | if | when | unless | which | that | per(?!\s+cent\b)
        # "each" can end a price, but "100 each of Class A and B" is a quantity.
        | each(?!\s+of\b)
        | otherwise\s+(?:due|payable) | aggregate\s+amount
        | is | are | was | were | has | have | shall | will | may | must | would | can
        | value | paid(?!\s+up\b) | payable | received | due | deposited
        | (?:representing|constituting|equall?ing)
          (?=\s+(?:approximately\s+)?\d+(?:\.\d+)?\s*(?:%|percent\b))
        | {_PAYMENT_QUALIFIER}
        # Keep a wrapped amount before "reverse break-up fee", but don't
        # read across a preposition in a separate quantity like "shares as payment".
        | (?:(?!(?:of|as|for|and|or|in|to|by|on|with|from)\b)[^\W\d_]++(?:{_HYPHEN}[^\W\d_]++)*+\s+){{0,3}}
          (?:fees?|price|deposit|premium|deductible|threshold|balance|cap|fine|penalty|budget|limit|
             consideration|reimbursement|bonus|allowance|installment|loan|payment|principal\s+amount)
        | {_DOLLAR_UNIT} | USD | CAD | AUD
    )
"""
# "Cash" can end an amount or describe a counted noun. "500,000 cash at closing"
# continues the amount, "100 cash awards" is a separate quantity.
_MONEY_CONTINUATION = rf"""
    (?i:
        {_AFTER_AMOUNT}
        | cash (?= \s*(?:$|[^\w\s]) | \s+{_AFTER_AMOUNT}\b(?!{_HYPHEN}) )
    )\b(?!{_HYPHEN}[^\W\d_])
"""
_POSSIBLE_QUANTITY = r"[1-9]\d{2}(?:,\d{3}|[,\s]+0\d{2})*+(?:\.\d+)?+"
_OTHER_QUANTITY = rf"""
    {_POSSIBLE_QUANTITY} {_SCALE_SUFFIX}?+
    # A quoted class or a hyphenated modifier starts a separate quantity.
    (?:\s*% | {_HYPHEN}[^\W\d_]
        # A per-unit price follows the number of securities.
        | \s+\$\s*[\d.]+\s+(?i:par\s+value|shares?|units?|notes?|warrants?)\b
        | \s+(?:\([^()]{{1,160}}\)\s+)?(?!{_MONEY_CONTINUATION})["'“‘]?[^\W\d_])
"""
_COUPON_SUFFIX = rf"{_SCALE_SUFFIX}?+\s+\d+(?:\.\d+)?\s*(?:%|(?i:percent)\b)"
_MONEY_GROUP = rf"""
    (?: ,\d{{3}}
        # Require a complete thousands group before splitting off a second
        # dollar amount or security count. Keep "$1, 250,000,000 6% notes" intact.
        | (?! (?<=[,\s]\d{{3}}) \s*,\s+ {_POSSIBLE_QUANTITY} (?:{_DOLLAR_SUFFIX}|{_COUPON_SUFFIX}) )
          (?:\s*,\s+|\s+,?) (?!{_OTHER_QUANTITY}) \d{{3}} (?!\d)
    )
"""
# A four-digit year cannot start a grouped number. Possessive repeats
# prevent a bad suffix from turning "$1 500xyz" into "$1".
_MONEY_NUMBER = rf"(?:(?:\d{{4,}}+|\d{{1,3}}+(?:{_MONEY_GROUP})*+)(?:\.\d+)?|\.\d+)"
# In "$20–30 million" the scale belongs to both numbers. A second dollar sign after
# the dash often marks a subtraction, so those stay two amounts.
_RANGE_END = rf"(?:[-‐‑‒–—]\s*{_MONEY_NUMBER}(?={_SCALE_SUFFIX}))?"
_MONEY_RE = re.compile(
    rf"""
    # Keep "pay us $5" and "A $5 payment" distinct from US$5 and A$5.
    (?: \b (?: [ARS] | (?: U\.S\. | USD? | C | CAD? | (?:CDN|Cdn)\.?
                           | AUD? | NZD? | HKD? | SGD? | NT | MXN? ) \s* ) )?
    \$ \s* {_MONEY_NUMBER} {_RANGE_END}
    {_SCALE_SUFFIX}?
    (?!\w|[.,]\d)
    |
    # Consume a calendar day before looking for a bare amount. In
    # "March 30, 150 million dollars" the number starts after the comma.
    (?P<calendar_day>
        \b (?i:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|jul(?:y)?|
              aug(?:ust)?|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)
        \.? \s+ (?:0?[1-9]|[12]\d|3[01]) \s* , \s+
    )
    |
    # Do not retry long runs of grouped digits from every internal space.
    (?<![\w.,]) (?! (?<=\d\s) \d{{3}} (?!\d) ) {_MONEY_NUMBER} {_RANGE_END}
    {_DOLLAR_SUFFIX}
    """,
    re.VERBOSE,
)


_MONETARY_VALUE_LIMIT = 20


def _extract_monetary_values_with_truncation(text: str) -> tuple[list[str], bool]:
    """Extract distinct monetary values, reporting whether the cap dropped any.

    The cap bounds the payload, but a caller reading the list as "the amounts in this
    clause" cannot see that it stopped early -- the same partial-result-reads-as-complete
    failure the unresolved-id and section-truncation signals exist to prevent. The flag
    is what makes the list safe to read as a complete set when it is one.
    """
    seen: set[str] = set()
    out: list[str] = []
    truncated = False
    for m in _MONEY_RE.finditer(text):
        if m.lastgroup == "calendar_day":
            continue
        val = m.group(0).strip()
        norm = val.lower()
        if norm in seen:
            continue
        if len(out) >= _MONETARY_VALUE_LIMIT:
            truncated = True
            break
        seen.add(norm)
        out.append(val)
    return out, truncated
