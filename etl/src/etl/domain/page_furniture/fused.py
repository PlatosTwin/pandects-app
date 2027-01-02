# The page_furniture modules share private names with each other by design.
# pyright: reportPrivateUsage=false
"""Furniture fused into a body line (run after the line rules, on their output):

- A furniture line the line rules confirmed on this agreement (a document ID, a
  repeated line, a running title with a page number) is cut from the very start
  or end of an edge-window line, its page number tagged or bare. A copy that is
  a whole line is removed only when its page number is bare (the line rules
  could not match it); other whole-line copies were kept on purpose. A
  template needs a page-number slot or a document ID: words alone ("Classified
  as Secret") can also end a body sentence.
- A document-management ID token (6+ digits with a version, all-caps letters or
  a \\ / : separator before 6+ digits, or ####-####-####; never "Loan-1234567")
  at the start or end of edge lines on at least half of the body pages and on 5
  pages. The page number beside it goes only when it fits the agreement's page
  sequence and at least half of the ID's copies carry a fitting number on that
  side. The ID also takes the rest of its footer, read away from the body text:
  tokens printed beside it on at least 80% of those copies ("WA", "DB1/",
  "CAN_DMS:", "(c) King & Wood Mallesons Share Sale Agreement") and page
  numbers there that fit the sequence. A word that ends a clause ("Parties.")
  stops it, and the footer words must occur nowhere else in the body pages.
- Both are skipped for the whole agreement when the text also occurs anywhere
  else in the body pages (mid-line, or on a non-edge line), and a confirmed
  line shorter than ``MIN_FUSED_CHARS`` is never cut unless it is a document ID.
  Bare running titles are never cut: "this Agreement and Plan of Merger" ends
  body lines.
- An untagged page number that is the first word of a page's first line (or
  last word of its last line), on a page with no page number of its own, when
  the nearest tagged pages before and after give that exact number. Not when
  the page already shows that number in its edge window (a bare line, or the
  word at the other edge), when a unit follows it at the top ("12 months",
  "12 Business Days", "12 shares", "12%"), or when a reference word precedes it
  at the bottom ("shall not exceed 12", "Section 12", "$ 12").

Only the furniture substring goes; the whitespace it leaves is collapsed.

Known limitations (each needs a coincidence the rules cannot see through):

- A body number right before a fused document ID is cut with it when it happens
  to fit the page sequence ("... within 4 NAI-5005005981v11" on printed page 4).
- On a page that lost its own page number, a first or last word that happens to
  equal that number is cut as the page number ("13 directors ...", "... an
  aggregate of 13", "... Rule 13"), unless a unit or reference word guard
  applies.
"""

import re

from etl.domain.page_furniture._common import (
    EDGE_LINE_WINDOW,
    FurnitureStripResult,
    MIN_TITLE_PAGES,
    MIN_TITLE_PAGE_SHARE,
    RemovedFurnitureLine,
    _CLEAN_PAGE_TAG_RE,
    _Candidate,
    _HEADING_CLOSE_RE,
    _HEADING_OPEN_RE,
    _countable_indexes,
)


# --- Furniture fused into a body line -------------------------------------------
#
# Some extractions glue the running header or footer onto the first or last body
# line of a page ("NAI-5005005981v11 69 closing of the Merger ..."), or print the
# page number untagged as the first word of a one-line page. The rules below only
# remove text the line rules already confirmed as furniture on the same
# agreement (or a document ID repeated at the edges of most pages), only at the
# very start or end of an edge-window line, and only when the same text never
# appears anywhere else in the body pages.

MIN_FUSED_CHARS = 8
MIN_FUSED_REST_CHARS = 40
_NUMBER_SLOT = "\x00"
_SLOT_RE = r"(?:<page>\s*\d{1,4}\s*</page>|\d{1,4})"
_LEADING_TAGS_RE = re.compile(r"^(?:\s*<page>\s*\d{1,4}\s*</page>)*\s*", re.IGNORECASE)
_TRAILING_TAGS_RE = re.compile(r"\s*(?:<page>\s*\d{1,4}\s*</page>\s*)*$", re.IGNORECASE)
_KEPT_TAG_RE = re.compile(r"<page>\s*\d{1,4}\s*</page>", re.IGNORECASE)
# A document-management ID as one token: NAI-5005005981v11, 1002446029v14,
# EAST\1234567.2, US-DOCS\137120358.19, 4848-1716-0445.2, 4897-9174-6440.v17.
# Bare digit runs never count.
_FUSED_DOC_ID_RE = re.compile(
    r"(?:[A-Za-z][A-Za-z0-9_-]{0,11}[-\\/:_])?\d{6,}(?:\.?v\.?\d{1,4}|[._]\d{1,4}){1,2}"
    # Letters then 6+ digits and no version: all-caps letters, or a \ / : separator
    # (NAI-5005005981, EAST\1234567), never a word like "Loan-1234567".
    r"|[A-Z][A-Z0-9_-]{0,11}[-_]\d{6,}|[A-Za-z][A-Za-z0-9_-]{0,11}[\\/:]\d{6,}"
    r"|\d{4}-\d{4}-\d{4}(?:\.?v?\.?\d{1,4})?"
)


def _template_from_removed_line(candidate: _Candidate) -> tuple[re.Pattern[str], str, bool] | None:
    """A confirmed furniture line as a pattern whose page number may be tagged or bare."""
    text = " ".join(_CLEAN_PAGE_TAG_RE.sub(f" {_NUMBER_SLOT} ", candidate.text).split())
    tokens = text.split(" ")
    if candidate.kind in ("running_title", "doc_id"):
        tokens = [_NUMBER_SLOT if re.fullmatch(r"\d{1,3}", t) else t for t in tokens]
        if candidate.kind == "running_title" and _NUMBER_SLOT not in tokens:
            return None  # a bare title also reads as body text ("... this Agreement and Plan of Merger")
    literal = " ".join(t for t in tokens if t != _NUMBER_SLOT)
    is_doc_id = candidate.kind == "doc_id" or any(_FUSED_DOC_ID_RE.fullmatch(t) for t in tokens)
    if _NUMBER_SLOT not in tokens and not is_doc_id:
        return None  # words alone ("Classified as Secret") can also end a body sentence
    if len(literal.replace(" ", "")) < MIN_FUSED_CHARS and not is_doc_id:
        return None
    if not any(ch.isalpha() for ch in literal) and not is_doc_id:
        return None
    parts = [_SLOT_RE if token == _NUMBER_SLOT else re.escape(token) for token in tokens]
    pattern = ""
    for index, part in enumerate(parts):
        if index:
            pattern += "[ \t]+" if part != _SLOT_RE and parts[index - 1] != _SLOT_RE else "[ \t]*"
        pattern += part
    return re.compile(pattern), literal, is_doc_id


def _edge_line_indexes(lines: list[str]) -> set[int]:
    countable = _countable_indexes(lines)
    return set(countable[:EDGE_LINE_WINDOW]) | set(countable[-EDGE_LINE_WINDOW:])


def _heading_depths(lines: list[str]) -> list[tuple[int, int]]:
    """(depth before, depth after) of the open <article>/<section> tags per line."""
    depths: list[tuple[int, int]] = []
    depth = 0
    for line in lines:
        before = depth
        depth = max(depth + len(_HEADING_OPEN_RE.findall(line)) - len(_HEADING_CLOSE_RE.findall(line)), 0)
        depths.append((before, depth))
    return depths


def _anchored_spans(pattern: re.Pattern[str], line: str, before: int, after: int) -> list[tuple[int, int]]:
    """Spans where the pattern is the whole line, its start, or its end (outside any heading)."""
    spans: list[tuple[int, int]] = []
    lead = _LEADING_TAGS_RE.match(line)
    start = lead.end() if lead else 0
    trail = _TRAILING_TAGS_RE.search(line)
    end = trail.start() if trail else len(line)
    if start >= end:
        return spans
    # A match may run on over the trailing page tags (its number slot can be one).
    prefix = pattern.match(line, start)
    if prefix is not None and before == 0 and (prefix.end() >= end or line[prefix.end()].isspace()):
        spans.append(prefix.span())
    for match in pattern.finditer(line, start):
        if match.end() < end or after != 0 or (match.start() > start and not line[match.start() - 1].isspace()):
            continue
        if match.span() not in spans:
            spans.append(match.span())
    return spans


def _cut(line: str, spans: list[tuple[int, int]]) -> tuple[str, list[str]]:
    """The line without the spans (their page tags kept in place), and the removed texts."""
    removed: list[str] = []
    out = line
    for start, end in sorted(spans, reverse=True):
        piece = out[start:end]
        removed.append(" ".join(piece.split()))
        tags = " ".join(_KEPT_TAG_RE.findall(piece))
        out = out[:start] + (f" {tags} " if tags else " ") + out[end:]
    return " ".join(out.split()), removed


def _apply_fused(result: FurnitureStripResult, found: dict[tuple[int, int], list[tuple[int, int]]], kind: str) -> None:
    by_page: dict[int, dict[int, list[tuple[int, int]]]] = {}
    for (page_index, line_index), spans in found.items():
        by_page.setdefault(page_index, {})[line_index] = spans
    for page_index, page_found in by_page.items():
        lines = result.page_texts[page_index].split("\n")
        emptied: set[int] = set()
        for line_index, spans in page_found.items():
            new_line, removed = _cut(lines[line_index], spans)
            lines[line_index] = new_line
            if not new_line:
                emptied.add(line_index)  # the whole line was furniture: drop it like the line rules do
            for text in removed:
                result.removed.append(RemovedFurnitureLine(page_index=page_index, line=text, kind=kind))
        result.page_texts[page_index] = "\n".join(line for i, line in enumerate(lines) if i not in emptied)


def _fused_matches(
    page_texts: list[str], pattern: re.Pattern[str]
) -> dict[tuple[int, int], list[tuple[int, int]]] | None:
    """Anchored edge-line matches of the pattern, or None when it also occurs anywhere else."""
    found: dict[tuple[int, int], list[tuple[int, int]]] = {}
    for page_index, text in enumerate(page_texts):
        lines = text.split("\n")
        edges = _edge_line_indexes(lines)
        depths = _heading_depths(lines)
        for line_index, line in enumerate(lines):
            occurrences = [m.span() for m in pattern.finditer(line)]
            if not occurrences:
                continue
            anchored = _anchored_spans(pattern, line, *depths[line_index]) if line_index in edges else []
            if any(span not in anchored for span in occurrences):
                return None  # the text also occurs inside the page or mid-line: it may be body text
            # A whole edge line the line rules left in place (a residue's kept
            # first copy, say) stays, unless its page number is untagged: the
            # line rules cannot match that variant.
            lead = _LEADING_TAGS_RE.match(line)
            trail = _TRAILING_TAGS_RE.search(line)
            core = (lead.end() if lead else 0, trail.start() if trail else len(line))
            anchored = [
                span for span in anchored
                if not (span[0] <= core[0] and span[1] >= core[1])
                or (_SLOT_RE in pattern.pattern and not _KEPT_TAG_RE.search(line[span[0]:span[1]]))
            ]
            if anchored:
                found[(page_index, line_index)] = anchored
    return found


def _strip_fused_furniture(result: FurnitureStripResult, accepted: list[_Candidate], tagged: dict[int, int]) -> None:  # pyright: ignore[reportUnusedFunction]
    # 1. Residues the line rules confirmed on this agreement, fused into an edge line.
    seen: set[str] = set()
    for candidate in accepted:
        if candidate.kind not in ("doc_id", "repeated_line", "running_title"):
            continue
        template = _template_from_removed_line(candidate)
        if template is None or template[0].pattern in seen:
            continue
        seen.add(template[0].pattern)
        found = _fused_matches(result.page_texts, template[0])
        if found:
            # Fused into body text the rest of the line is long. A short rest
            # ("Membership Interest Purchase and Sale Agreement" before
            # "(Project Dome II)") is a footer variant the line rules declined:
            # cutting part of it would leave the other part.
            found = {
                key: spans for key, spans in found.items()
                if not 0 < len(_cut(result.page_texts[key[0]].split("\n")[key[1]], spans)[0]) < MIN_FUSED_REST_CHARS
            }
        if found:
            _apply_fused(result, found, "fused_residue")

    # 2. A document ID fused with its page number at the start or end of edge lines.
    _strip_fused_doc_ids(result)

    # 3. An untagged page number as the first or last word of a page whose
    #    neighbors carry tagged numbers in the same sequence.
    _strip_fused_page_numbers(result, tagged)


def _strip_fused_doc_ids(result: FurnitureStripResult) -> None:
    page_texts = result.page_texts
    needed = max(MIN_TITLE_PAGES, MIN_TITLE_PAGE_SHARE * len(page_texts))
    pages_by_id: dict[str, set[int]] = {}
    for page_index, text in enumerate(page_texts):
        lines = text.split("\n")
        for line_index in _edge_line_indexes(lines):
            line = lines[line_index]
            lead = _LEADING_TAGS_RE.match(line)
            trail = _TRAILING_TAGS_RE.search(line)
            body = line[lead.end() if lead else 0:trail.start() if trail else len(line)].split()
            for token in (body[:2] + body[-2:]) if body else []:
                if _FUSED_DOC_ID_RE.fullmatch(token):
                    pages_by_id.setdefault(token, set()).add(page_index)
    for doc_id, pages in pages_by_id.items():
        if len(pages) < needed:
            continue
        escaped = re.escape(doc_id)
        pattern = re.compile(rf"(?<!\S)(?:\d{{1,3}}[ \t]+)?{escaped}(?:[ \t]+\d{{1,3}})?(?!\S)")
        found = _fused_matches(page_texts, pattern)
        if not found:
            continue
        # A page number beside the ID goes only when it fits one page sequence,
        # and only on a side where at least half of the ID's copies carry a
        # fitting number ("NAI-... 69", "33 WA ..."); otherwise the ID goes alone.
        copies: list[tuple[tuple[int, int], int, int, int, str, str]] = []
        offsets: dict[int, int] = {}
        for (page_index, line_index), spans in found.items():
            line = page_texts[page_index].split("\n")[line_index]
            for start, end in spans:
                text = line[start:end]
                id_abs = start + text.index(doc_id)
                head, tail = line[start:id_abs].strip(), line[id_abs + len(doc_id):end].strip()
                copies.append(((page_index, line_index), start, end, id_abs, head, tail))
                for number in (head, tail):
                    if number:
                        offsets[int(number) - page_index] = offsets.get(int(number) - page_index, 0) + 1
        best = max(offsets.items(), key=lambda item: item[1])[0] if offsets else None

        def fits(number: str, page_index: int) -> bool:
            return bool(number) and best is not None and int(number) - page_index == best

        # Pages that print their number in a <page> tag need no bare number.
        untagged = [c for c in copies if not _CLEAN_PAGE_TAG_RE.search(page_texts[c[0][0]])]
        share = MIN_TITLE_PAGE_SHARE * len(untagged)
        head_side = bool(untagged) and sum(1 for c in untagged if fits(c[4], c[0][0])) >= share
        tail_side = bool(untagged) and sum(1 for c in untagged if fits(c[5], c[0][0])) >= share
        trimmed: dict[tuple[int, int], list[tuple[int, int]]] = {}
        for key, start, end, id_abs, head, tail in copies:
            new_start = start if head_side and fits(head, key[0]) else id_abs
            new_end = end if tail_side and fits(tail, key[0]) else id_abs + len(doc_id)
            trimmed.setdefault(key, []).append((new_start, new_end))
        _apply_fused(result, _with_footer_prefix(page_texts, trimmed, best), "fused_doc_id")


# A token printed before a document ID in a footer: "WA", "Active", "DB1/", "Dok.nr.".
_FOOTER_TOKEN_RE = re.compile(r"(?=\S*[A-Z0-9/:\\{}&|©–—-])\S{1,24}")
MAX_FOOTER_PREFIX_TOKENS = 12


def _token_before(line: str, start: int) -> tuple[str, int] | None:
    match = re.search(r"(\S+)[ \t]+$", line[:start])
    return (match.group(1), match.start(1)) if match else None


def _token_after(line: str, end: int) -> tuple[str, int] | None:
    match = re.match(r"[ \t]+(\S+)", line[end:])
    return (match.group(1), end + match.end(1)) if match else None


# A page number printed in a footer: 12, -12-, - 12 -.
_FOOTER_NUMBER_RE = re.compile(r"[-–—]?(?P<n>\d{1,3})[-–—]?")


def _with_footer_prefix(
    page_texts: list[str], spans_by_line: dict[tuple[int, int], list[tuple[int, int]]], offset: int | None
) -> dict[tuple[int, int], list[tuple[int, int]]]:
    """Extend a fused ID over the rest of its footer.

    An ID at the end of a line grows backward and one at the start grows
    forward, token by token: a token goes when the same token sits there on at
    least 80% of those copies ("WA", "Active", "DB1/", "(c) King & Wood
    Mallesons", "CAN_DMS:"), or when the tokens there are page numbers ("12",
    "-12-") that fit one page sequence on at least half of them. Extension stops
    at the first token that is neither, so the body text the footer was glued to
    stays.
    """
    out = {key: list(spans) for key, spans in spans_by_line.items()}
    for direction in ("back", "forward"):
        copies: list[tuple[tuple[int, int], int, str]] = []  # (line key, span index, line)
        for key, spans in out.items():
            line = page_texts[key[0]].split("\n")[key[1]]
            for index, (start, end) in enumerate(spans):
                at_end = _TRAILING_TAGS_RE.fullmatch(line[end:]) is not None
                lead = _LEADING_TAGS_RE.match(line)
                at_start = start <= (lead.end() if lead else 0)
                if (direction == "back" and at_end and not at_start) or (direction == "forward" and at_start and not at_end):
                    copies.append((key, index, line))
        if len(copies) < MIN_TITLE_PAGES:
            continue
        snapshots = [{key: list(spans) for key, spans in out.items()}]
        steps: list[str | None] = []  # the shared tokens taken, None for a page-number step
        active = {(key, index) for key, index, _ in copies}
        for _ in range(MAX_FOOTER_PREFIX_TOKENS):
            tokens: dict[tuple[tuple[int, int], int], tuple[str, int]] = {}
            for key, index, line in copies:
                if (key, index) not in active:
                    continue
                start, end = out[key][index]
                found = _token_before(line, start) if direction == "back" else _token_after(line, end)
                if found is not None:
                    tokens[(key, index)] = found
            counts: dict[str, int] = {}
            offsets: dict[int, int] = {}
            for (key, _), (token, _) in tokens.items():
                counts[token] = counts.get(token, 0) + 1
                number = _FOOTER_NUMBER_RE.fullmatch(token)
                if number is not None:
                    value = int(number.group("n")) - key[0]
                    offsets[value] = offsets.get(value, 0) + 1
            token, count = max(counts.items(), key=lambda item: item[1]) if counts else ("", 0)
            if count >= 0.8 * len(copies) and _is_footer_token(token):
                take = {k for k, (t, _) in tokens.items() if t == token}
                steps.append(token)
            elif offsets and max(offsets.values()) >= MIN_TITLE_PAGE_SHARE * len(copies):
                best = max(offsets.items(), key=lambda item: item[1])[0]
                take = set()
                for k, (t, _) in tokens.items():
                    number = _FOOTER_NUMBER_RE.fullmatch(t)
                    if number is not None and int(number.group("n")) - k[0][0] == best:
                        take.add(k)
                steps.append(None)
            else:
                break
            for key, index in take:
                start, end = out[key][index]
                position = tokens[(key, index)][1]
                out[key][index] = (position, end) if direction == "back" else (start, position)
            active = take
            snapshots.append({key: list(spans) for key, spans in out.items()})
        # Keep the longest extension whose footer words occur nowhere else.
        kept = len(steps)
        while kept and not _footer_text_is_unique(page_texts, snapshots[kept], steps[:kept], direction):
            kept -= 1
        out = snapshots[kept]
    return out


def _is_footer_token(token: str) -> bool:
    """A shared token that may belong to a footer, never a word that ends a clause
    ("Parties.", "Company,"); "Dok.nr.", "CAN_DMS:" and "DB1/" still qualify."""
    if not _FOOTER_TOKEN_RE.fullmatch(token) or _FOOTER_NUMBER_RE.fullmatch(token):
        return False
    return not (token[-1] in ".;," and token[:-1].isalpha())


def _footer_text_is_unique(
    page_texts: list[str],
    spans_by_line: dict[tuple[int, int], list[tuple[int, int]]],
    steps: list[str | None],
    direction: str,
) -> bool:
    """The footer words taken beside the ID (between page numbers) occur nowhere
    in the body pages except as part of a footer: on a line that carries the ID,
    an occurrence counts as footer only when nothing but page numbers and the
    footer's own tokens separate it from the ID (one-line pages hold their whole
    page text on that line)."""
    step_tokens = {step for step in steps if step is not None}

    def beside_the_id(line: str, start: int, end: int, spans: list[tuple[int, int]]) -> bool:
        for span_start, span_end in spans:
            if start < span_end and end > span_start:
                return True
            gap = line[end:span_start] if end <= span_start else line[span_end:start]
            gap = _KEPT_TAG_RE.sub(" ", gap)  # a tagged page number is a page number too
            if all(_FOOTER_NUMBER_RE.fullmatch(token) or token in step_tokens for token in gap.split()):
                return True
        return False

    ordered = steps[::-1] if direction == "back" else steps
    phrases: list[str] = []
    current: list[str] = []
    for step in ordered + [None]:
        if step is None:
            if current:
                phrases.append(" ".join(current))
            current = []
        else:
            current.append(step)
    for phrase in phrases:
        pattern = re.compile(r"(?<!\S)" + r"\s+".join(re.escape(word) for word in phrase.split(" ")) + r"(?!\S)")
        for page_index, text in enumerate(page_texts):
            for line_index, line in enumerate(text.split("\n")):
                spans = spans_by_line.get((page_index, line_index), [])
                for match in pattern.finditer(line):
                    if not beside_the_id(line, match.start(), match.end(), spans):
                        return False
    return True


# A number that opens a page and is followed by one of these words is a quantity
# ("12 months after ..."); one that ends a page after one of these is a reference
# or amount ("... shall not exceed 12", "... Section 12").
_FUSED_NUMBER_UNIT_RE = re.compile(
    r"(?:months?|days?|years?|weeks?|hours?|business|calendar|trading|percent|%|shares?|million|billion)\W*",
    re.IGNORECASE,
)
_FUSED_NUMBER_LEAD_RE = re.compile(r"(?:exceeds?|than|within|least|approximately|sections?|article|\$)", re.IGNORECASE)


def _strip_fused_page_numbers(result: FurnitureStripResult, tagged: dict[int, int]) -> None:
    numbered = {r.page_index for r in result.removed if r.kind in ("page_number", "fused_doc_id")}
    for page_index, text in enumerate(result.page_texts):
        if page_index in tagged or page_index in numbered or _CLEAN_PAGE_TAG_RE.search(text):
            continue
        before = [tagged[i] - i for i in (page_index - 1, page_index - 2) if i in tagged][:1]
        after = [tagged[i] - i for i in (page_index + 1, page_index + 2) if i in tagged][:1]
        if not before or not after or before[0] != after[0]:
            continue
        expected = str(page_index + before[0])
        lines = text.split("\n")
        countable = _countable_indexes(lines)
        if not countable:
            continue
        depths = _heading_depths(lines)
        first, last = countable[0], countable[-1]
        top, bottom = lines[first].split(), lines[last].split()
        # The page's number already printed elsewhere in its edge window (a bare
        # line, or the word at the other edge): the fused word is text.
        if any(lines[i].strip() == expected for i in _edge_line_indexes(lines)):
            continue
        if top and bottom and top[0] == expected and bottom[-1] == expected:
            continue
        top_hit = len(top) > 3 and top[0] == expected and depths[first][0] == 0
        bottom_hit = len(bottom) > 3 and bottom[-1] == expected and depths[last][1] == 0
        if top_hit and not _FUSED_NUMBER_UNIT_RE.fullmatch(top[1]):
            lines[first] = " ".join(top[1:])
        elif bottom_hit and not _FUSED_NUMBER_LEAD_RE.fullmatch(bottom[-2]):
            lines[last] = " ".join(bottom[:-1])
        else:
            continue
        result.page_texts[page_index] = "\n".join(lines)
        result.removed.append(RemovedFurnitureLine(page_index=page_index, line=expected, kind="fused_page_number"))
