"""Tag an untagged section heading whose printed number fills a numbering gap."""

from __future__ import annotations

import re
from collections.abc import Iterable

from etl.domain.heading_text import (
    SENTENCE_OPENERS,
    TITLE_SMALL_WORDS,
    TITLE_WORD_RE,
    is_title_case,
    strip_word,
)
from etl.domain.xml_tag_repairs import (
    SECTION_TAG_RE,
    SectionGap,
    XMLTagRepairStats,
    section_heading_pattern,
)


# Text allowed between the start of a line and an inserted section heading:
# whitespace, page markers, heading tags, and a bare page number ("12", "- 12 -").
# Text extracted from HTML often runs a whole article onto one line, so the end
# of a sentence (". ", "; ", ": ") or of a heading tag also counts as a line start.
MISSING_HEADING_SENTENCE_START_RE = re.compile(
    r"(?:[.;:]|</(?:section|article)>)[ \t\u00a0]+$",
    re.IGNORECASE,
)
MISSING_HEADING_LINE_PREFIX_RE = re.compile(
    r"^(?:\s|<pageUUID>[^<]*</pageUUID>|<page>[^<]*</page>|</?(?:section|article)>)*"
    r"(?:[-\u2013\u2014]?[ \t]*\d{1,3}[ \t]*[-\u2013\u2014]?[ \t]+)?$",
    re.IGNORECASE,
)
# End of a heading's title sentence on a line that also carries body text:
# a period (or colon) followed by whitespace and an uppercase-led sentence. A
# single capital letter before the period ("U.S.") and common abbreviations do
# not end the title.
MISSING_HEADING_TITLE_END_RE = re.compile(
    r"(?<![\s.][A-Z])(?<!\bInc)(?<!\bNo)(?<!\bCo)(?<!\bLtd)(?<!\bCorp)[.:]"
    r"(?=[ \t\u00a0]+[A-Z\x22\u201c(])"
)
MISSING_HEADING_TITLE_MAX_CHARS = 250
# A title sentence longer than this is body text, not a heading, unless it is
# Title Case and no longer than MISSING_HEADING_TITLE_CASE_SENTENCE_MAX_CHARS.
MISSING_HEADING_SENTENCE_MAX_CHARS = 120
MISSING_HEADING_TITLE_CASE_SENTENCE_MAX_CHARS = 200
_QUOTED_TERM = r"[\x22\u201c\u201d][^\x22\u201c\u201d\n<]{1,120}[\x22\u201c\u201d]"
_HSPACE = r"[^\S\r\n]"
# Quoted defined term(s) ("1.70 “UCC” means ...", "“Party” and “Parties” shall
# have ...", "“U.S. GAAP” or “GAAP” means ..."): the title is the term(s), with
# a period or colon printed right after them ("“Knowledge”. As used ...").
MISSING_HEADING_DEFINED_TERM_RE = re.compile(
    _QUOTED_TERM
    + rf"(?:{_HSPACE}*(?:,{_HSPACE}*(?:(?:or|and){_HSPACE}+)?|(?:and/or|or|and){_HSPACE}+){_QUOTED_TERM})*"
    + rf"(?:{_HSPACE}?[.:](?!\d))?"
)
_DEFINING_VERB_RE = re.compile(
    rf"{_HSPACE}*[.:]?{_HSPACE}+(?:means|has the meaning|shall have the meaning|shall mean)\b"
)
# Unquoted defined term ("1.27 IT Systems has the meaning set out in ...",
# "1.2 2014 Option Rights has the meaning ..."): the title is the Title Case
# term before the defining verb.
MISSING_HEADING_UNQUOTED_TERM_RE = re.compile(
    r"(?P<term>[A-Z0-9][^\n<.;:]{0,78}?)"
    r"(?=[ \t\u00a0]+(?:means|has the meaning|shall have the meaning|shall mean)\b)"
)
MISSING_HEADING_PROSE_OPENING_RE = re.compile(r"In this\b")
_RUN_WORD_RE = re.compile(r"\S+")
_RUN_MAX_WORDS = 12
_RUN_MAX_CHARS = 80


def _leading_title_run_end(tagged_text: str, title_from: int, line_end: int) -> int | None:
    """End of a heading printed without a period before its body text, or None.

    "Merger Without a Stockholders’ Meeting As promptly as ..." -> the run before
    "As"; "Coeur’s indemnity Coeur agrees ..." -> the run before the repeated
    "Coeur". The run ends right before a capitalized sentence opener (or a
    repeat of a run word) that is followed by a lowercase word. Anything
    ambiguous returns None (the caller then uses a number-only title).
    """
    words = list(_RUN_WORD_RE.finditer(tagged_text, title_from, line_end))
    if len(words) < 3:
        return None
    first = strip_word(words[0].group())
    if not first or not first[0].isupper() or first.lower() in SENTENCE_OPENERS:
        return None
    for i in range(1, min(len(words) - 1, _RUN_MAX_WORDS + 1)):
        word = strip_word(words[i].group())
        following = strip_word(words[i + 1].group())
        if not word or not word[0].isupper() or not following or not following[0].islower():
            continue
        if following.lower() in TITLE_SMALL_WORDS:
            continue
        run_words = [strip_word(w.group()) for w in words[:i]]
        stems = {w.lower().removesuffix("\u2019s").removesuffix("'s") for w in run_words}
        if word.lower() not in SENTENCE_OPENERS and word.lower() not in stems:
            return None  # "Kabel BW Holdings is ...": a proper-noun subject, ambiguous
        run = tagged_text[title_from : words[i - 1].end()]
        lowercase = [w for w in run_words if w and w[0].islower() and w.lower() not in TITLE_SMALL_WORDS]
        if (
            len(lowercase) > 1
            or run_words[-1].lower() in TITLE_SMALL_WORDS
            or len(run) > _RUN_MAX_CHARS
            or re.search(r"[.;,]", run.rstrip(".:"))
        ):
            return None
        return words[i - 1].end()
    return None


def _looks_like_prose(title: str) -> bool:
    """True for the start of a body sentence rather than a heading.

    Headings are short or Title Case ("Merger Consideration; Conversion of
    Shares"); an untitled clause reads as a sentence ("All references in this
    Agreement to ...").
    """
    stripped = title.strip()
    if MISSING_HEADING_PROSE_OPENING_RE.match(stripped):
        return True  # "In this Agreement, unless the context otherwise requires"
    if stripped[-1:] in {":", "-", "\u2013", "\u2014"}:
        return True  # lead-in to a list: "If to Buyer:", "... requires –"
    if len(title) <= 60:
        return False
    letters = [c for c in title if c.isalpha()]
    if len(title) > 80 and letters and sum(c.isupper() for c in letters) / len(letters) > 0.9:
        return True  # a long all-caps line is a clause ("EACH OF THE PARTIES HERETO WAIVES ...")
    words = [w for w in TITLE_WORD_RE.findall(title) if w.lower() not in TITLE_SMALL_WORDS]
    if not words:
        return False
    capitalized = sum(1 for w in words if w[0].isupper())
    return capitalized / len(words) < 0.5


# Mid-line, a heading may follow a table cell or a reference ("... Section
# 10.4(d) 1.2 Other Capitalized Terms. For all ...") but never a lowercase word
# ("aware on the 1.40 date", "thereunder 1.40 IFRS").
MISSING_HEADING_AFTER_LOWERCASE_WORD_RE = re.compile(r"[a-z][\w'\u2019]*[,]?[ \t\u00a0]+$")
MISSING_HEADING_MID_LINE_TITLE_MAX_CHARS = 100


def _unquoted_defined_term_end(tagged_text: str, title_from: int, line_end: int) -> int | None:
    """End of a Title Case defined term followed by "means" / "has the meaning", or None."""
    match = MISSING_HEADING_UNQUOTED_TERM_RE.match(tagged_text, title_from, line_end)
    if match is None or not is_title_case(match.group("term")):
        return None
    return match.end()


def _defines_term_at(tagged_text: str, number_end: int) -> bool:
    """True when the section number is followed by a defined term and "means"."""
    after = re.compile(r"[ \t\u00a0]*\.?[ \t\u00a0]*").match(tagged_text, number_end)
    start = after.end() if after else number_end
    line_end = tagged_text.find("\n", start)
    tag = tagged_text.find("<", start)
    limit = min(x for x in (line_end, tag, len(tagged_text)) if x >= 0)
    quoted = MISSING_HEADING_DEFINED_TERM_RE.match(tagged_text, start, limit)
    if quoted is not None:
        # The match may have absorbed a trailing ":" ("“X”: shall mean").
        verb_from = quoted.end() - 1 if tagged_text[quoted.end() - 1] in ".:" else quoted.end()
        return _DEFINING_VERB_RE.match(tagged_text[verb_from:limit]) is not None
    return _unquoted_defined_term_end(tagged_text, start, limit) is not None


# Words that make a following number a cross-reference, not a heading.
MISSING_HEADING_XREF_PREFIX_RE = re.compile(
    r"(?:\b(?:[Ss]ections?|SECTIONS?|[Cc]lauses?|[Aa]rticles?|[Ss]chedules?|[Pp]aragraphs?|"
    r"pursuant to|of|in|under|to|and|or|with|by|see|per|than|at|on|from|this|that|such|said)"
    r"|[\u00a7(,])[^\S\r\n]*$"
)
# A paragraph that stops on one of these runs on into the next line, so a number
# opening that line sits mid-sentence: "... described in\n\nSection 8.11 Section 8.9 ...".
MISSING_HEADING_UNFINISHED_LINE_RE = re.compile(
    r"(?:\b(?:pursuant to|of|in|under|to|and|or|with|by|see|per|than|at|on|from|this|that|such|said)|,)$"
)
_PAGE_MARKERS_TAIL_RE = re.compile(
    r"(?:\s|<pageUUID>[^<]*</pageUUID>|<page>[^<]*</page>|(?<=\n)[ \t]*[-\u2013\u2014]?[ \t]*\d{1,3}[ \t]*[-\u2013\u2014]?(?=\s))+$"
)
# A clause label after the number that cannot open a section: "1.2 (b) Northwest shall ...".
# A section can open with its first label: "3.2 (a) The authorized capital stock ...".
MISSING_HEADING_LATER_CLAUSE_LABEL_RE = re.compile(
    r"[^\S\r\n]*\.?[^\S\r\n]*\((?![aAiI1]\))[A-Za-z0-9]{1,4}\)"
)
# A second section number right after the first: "Section 8.11 Section 8.9 in addition".
MISSING_HEADING_NEXT_NUMBER_RE = re.compile(r"[^\S\r\n]*\.?[^\S\r\n]*(?:(?:Sections?|SECTIONS?)[^\S\r\n]+)?\d{1,3}\.\d{1,3}\b")
_CAPS_TERM_RE = re.compile(r"(?P<term>[A-Z][A-Z0-9&\-]{1,15})(?=[^\S\r\n]+[A-Z][a-z])")
_DEFINITION_FOLLOWER_RE = re.compile(
    r"[^\S\r\n]*[.:]?[^\S\r\n]*(?:means|has the meaning|shall have the meaning|shall mean)\b"
)


def _caps_term_end(tagged_text: str, number_end: int) -> int | None:
    """End of an all-caps term right after the number ("1.40 IFRS International ...")."""
    after = re.compile(rf"{_HSPACE}+").match(tagged_text, number_end)
    if after is None:
        return None
    match = _CAPS_TERM_RE.match(tagged_text, after.end())
    return match.end() if match else None


def _in_definitions_run(tagged_text: str, pos: int) -> bool:
    """True when the nearest heading before pos is a definition ("<section>1.39 X</section> means")."""
    open_at = tagged_text.rfind("<section>", 0, pos)
    if open_at < 0:
        return False
    close_at = tagged_text.find("</section>", open_at, pos)
    if close_at < 0:
        return False
    inner = tagged_text[open_at + len("<section>") : close_at]
    if re.search(r"[\x22\u201c\u201d]", inner):
        return True
    return _DEFINITION_FOLLOWER_RE.match(tagged_text, close_at + len("</section>"), pos) is not None


def _is_stray_section_number(tagged_text: str, start: int, number_end: int) -> bool:
    """True for a printed number that fills a gap but cannot be a heading.

    Word auto-numbers and cross-references get left inside a clause, so a number
    can stand at the start of a line and still sit mid-sentence: the paragraph
    before it runs on, or a later clause label or another number follows it.
    """
    if (
        MISSING_HEADING_LATER_CLAUSE_LABEL_RE.match(tagged_text, number_end)
        or MISSING_HEADING_NEXT_NUMBER_RE.match(tagged_text, number_end)
    ):
        return True
    before = _PAGE_MARKERS_TAIL_RE.sub("", tagged_text[max(0, start - 200) : start])
    return MISSING_HEADING_UNFINISHED_LINE_RE.search(before) is not None


def toc_section_title(toc_text: str, article_num: int, section_num: int) -> str | None:
    """The title printed after a section number in the TOC, or None."""
    match = re.search(
        rf"(?<![\d.])(?:(?:Section|SECTION)\s+)?{article_num}\s*\.\s*0*{section_num}(?![\d])\.?[ \t\u00a0]+(?P<title>[^\n]{{1,160}})",
        toc_text,
    )
    if match is None:
        return None
    title = re.split(r"\.{2,}|\s{2,}|\s\d{1,3}(?:\s|$)", match.group("title"), maxsplit=1)[0]
    return title.strip(" .") or None


def _letters(text: str) -> str:
    return re.sub(r"[^a-z0-9]", "", text.lower())


def _next_heading_holds_toc_title(tagged_text: str, end: int, gap: SectionGap) -> bool:
    """True when the next heading on the page prints the title the TOC gives the gap's number.

    "6.6. As of the Execution Date ... <section>6.7. No Brokers.</section>" with a TOC line
    "6.6. No Brokers 44": Word numbered a stray paragraph, so the printed numbers run one
    ahead of the TOC, and 6.6 is not a heading. If the TOC gives the next heading's own
    number the same title, the two really share it ("6.6 Reserved", "6.7 Reserved").
    """
    toc_title = toc_section_title(gap.toc_text or "", gap.article_num, gap.expected)
    heading = SECTION_TAG_RE.search(tagged_text, end)
    if toc_title is None or heading is None or len(_letters(toc_title)) < 4:
        return False
    printed = re.match(r"\s*(?:(?:Section|SECTION)\s+)?(\d+)\s*\.\s*(\d+)\.?", heading.group(1))
    if printed is None or _letters(heading.group(1)[printed.end() :]) != _letters(toc_title):
        return False
    own_title = toc_section_title(gap.toc_text or "", int(printed.group(1)), int(printed.group(2)))
    return own_title is None or _letters(own_title) != _letters(toc_title)


def _missing_heading_title_end(tagged_text: str, start: int, number_end: int) -> tuple[int, str] | None:
    """Return where an inserted section heading tag should close, or None.

    The title is the heading line: from the number to the end of its line (or
    the next tag); a number printed alone on its line takes the next non-empty
    line. Then:
    - a defined term ("1.70 “UCC” means ...") ends the title after the term;
    - a short first sentence ("2.2 Merger Consideration. At the ...") ends it;
    - a line that reads as prose, or is longer than
      MISSING_HEADING_TITLE_MAX_CHARS, keeps a leading Title Case run printed
      without a period ("Number and Gender In this ..."); otherwise it is an
      untitled clause: the title is the number alone and the line stays body
      text.
    Returns (end, kind) with kind "term", "sentence", "line", "run" or "number".
    """
    limit = tagged_text.find("<", number_end)
    if limit < 0:
        limit = len(tagged_text)
    after_number = re.compile(r"[ \t\u00a0]*[.:]?[ \t\u00a0]*(?:[-\u2013\u2014][ \t\u00a0]*)?").match(
        tagged_text, number_end
    )
    title_from = after_number.end() if after_number else number_end
    number_only_end = title_from
    while number_only_end > number_end and tagged_text[number_only_end - 1] in " \t\u00a0-\u2013\u2014":
        number_only_end -= 1
    line_end = tagged_text.find("\n", title_from, limit)
    if line_end < 0:
        line_end = limit
    if not tagged_text[title_from:line_end].strip():
        # Number printed alone: the title is the next non-empty line.
        next_line = re.compile(r"\s*").match(tagged_text, line_end, limit)
        title_from = next_line.end() if next_line else line_end
        if title_from >= limit:
            return None
        line_end = tagged_text.find("\n", title_from, limit)
        if line_end < 0:
            line_end = limit
    term = MISSING_HEADING_DEFINED_TERM_RE.match(tagged_text, title_from, line_end)
    if term is not None:
        return term.end(), "term"
    unquoted_term = _unquoted_defined_term_end(tagged_text, title_from, line_end)
    if unquoted_term is not None:
        return unquoted_term, "term"
    kind = "line"
    end = line_end
    sentence_end = MISSING_HEADING_TITLE_END_RE.search(tagged_text, title_from, line_end)
    if sentence_end is not None:
        sentence_chars = sentence_end.end() - title_from
        if sentence_chars <= MISSING_HEADING_SENTENCE_MAX_CHARS or (
            sentence_chars <= MISSING_HEADING_TITLE_CASE_SENTENCE_MAX_CHARS
            and is_title_case(tagged_text[title_from : sentence_end.end()])
        ):
            end = sentence_end.end()
            kind = "sentence"
    while end > start and tagged_text[end - 1].isspace():
        end -= 1
    title = tagged_text[title_from:end]
    if end - start > MISSING_HEADING_TITLE_MAX_CHARS or _looks_like_prose(title):
        run_end = _leading_title_run_end(tagged_text, title_from, line_end)
        if run_end is not None:
            return run_end, "run"
        return number_only_end, "number"
    return end, kind


def insert_missing_section_heading_tags(
    tagged_text: str,
    gaps: Iterable[SectionGap],
) -> tuple[str, XMLTagRepairStats]:
    """Tag an untagged section heading whose number fills a numbering gap.

    A heading qualifies at the start of a line (after whitespace, page markers
    or a bare page number) or right after the end of a sentence; elsewhere on a
    line only a short Title Case heading sentence that does not follow a
    lowercase word qualifies ("... 10.4(d) 1.2 Other Capitalized Terms. For").
    The number must also be followed by a heading-like token (see
    section_heading_pattern), so mid-sentence
    cross-references ("Subject to Section 2.2, ...") are never promoted, and it
    must not be stray (see _is_stray_section_number). The
    inserted tag closes at the end of the heading's title (see
    _missing_heading_title_end); the rest stays body text.
    """
    stats = XMLTagRepairStats()
    candidates: list[tuple[int, int]] = []
    lowered = tagged_text.lower()
    for gap in gaps:
        if gap.found <= gap.expected:
            continue
        pattern = section_heading_pattern(gap.article_num, gap.expected)
        for match in pattern.finditer(tagged_text):
            stats.attempts["insert_missing_section_heading_tags"] += 1
            before = lowered[: match.start()]
            if before.rfind("<section>") > before.rfind("</section>"):
                continue
            if before.rfind("<article>") > before.rfind("</article>"):
                continue
            line_start = tagged_text.rfind("\n", 0, match.start()) + 1
            line_prefix = tagged_text[line_start : match.start()]
            at_real_line_start = MISSING_HEADING_LINE_PREFIX_RE.match(line_prefix) is not None
            at_line_start = (
                at_real_line_start or MISSING_HEADING_SENTENCE_START_RE.search(line_prefix) is not None
            )
            if not at_real_line_start and MISSING_HEADING_XREF_PREFIX_RE.search(line_prefix):
                continue  # "pursuant to Section 5.11 ...", "in 2.2 ...", "(see 4.3 ...)"
            if _is_stray_section_number(tagged_text, match.start(), match.end()):
                continue
            if _next_heading_holds_toc_title(tagged_text, match.end(), gap):
                continue
            # A defined term ("1.42 Existing Debt Facilities means ...") is a heading
            # wherever it sits in flattened definitions text.
            is_definition = _defines_term_at(tagged_text, match.end())
            if (
                not at_line_start
                and not is_definition
                and MISSING_HEADING_AFTER_LOWERCASE_WORD_RE.search(line_prefix)
            ):
                # Inside a run of definitions, an all-caps term opens a definition
                # even after a lowercase word: "... promulgated thereunder 1.40 IFRS
                # International Financial Reporting Standards, as in effect ...".
                caps_term_end = _caps_term_end(tagged_text, match.end())
                if caps_term_end is None or not _in_definitions_run(tagged_text, match.start()):
                    continue
                candidates.append((match.start(), caps_term_end))
                continue
            result = _missing_heading_title_end(tagged_text, match.start(), match.end())
            if result is None:
                continue
            end, kind = result
            if end < match.end():
                continue
            title = tagged_text[match.end() : end].strip(" \t .:-–—")
            if not at_real_line_start and kind in {"sentence", "line"} and not is_title_case(title):
                # Away from a real line start only a Title Case heading counts:
                # "... this Agreement. Section 5.11 Disclosure Schedule sets forth ..." does not.
                continue
            if not at_line_start and not is_definition:
                # Mid-line: only a short Title Case heading sentence qualifies.
                if (
                    not tagged_text[:end].endswith(".")
                    or not title
                    or end - match.start() > MISSING_HEADING_MID_LINE_TITLE_MAX_CHARS
                    or not is_title_case(title)
                ):
                    continue
            candidates.append((match.start(), end))

    if not candidates:
        return tagged_text, stats

    merged: list[tuple[int, int]] = []
    for start, end in sorted(set(candidates)):
        if merged and start < merged[-1][1]:
            continue
        merged.append((start, end))

    pieces: list[str] = []
    last = 0
    for start, end in merged:
        pieces.append(tagged_text[last:start])
        pieces.append("<section>")
        pieces.append(tagged_text[start:end])
        pieces.append("</section>")
        last = end
        stats.applied["insert_missing_section_heading_tags"] += 1
    pieces.append(tagged_text[last:])
    return "".join(pieces), stats
