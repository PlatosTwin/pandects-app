"""Review contract `xml-repair`: settle an agreement whose latest XML failed the hard rules or holds a reported defect.

The judge reads every page of the agreement and the hard-rule violations of a
fresh simulated build. It then chooses one action: fix the source (page labels
or tag text) so that the rebuilt XML passes, hand-accept the XML as printed, or
leave it invalid.

`prepare --reopen` with a uuid list also takes agreements whose latest XML is
verified: the hard rules miss some defects, and `etl.agent.scans` reports them.
Their case file lists the scan findings. Such an XML is served, so only `fix`
and `leave` are allowed for it, with the same checks and limits as for an
invalid XML. The simulation may pass before the fix too: a new scan after the
rebuild shows whether the defect is gone. An XML that was hand-accepted with odd
numbering can still fail the rules after a correct fix: apply refuses such a fix,
so the judge chooses `leave`.

Input   in/<uuid>.md          the case: deal header, latest XML status and stored
                              reasons, the violations of a fresh simulated build,
                              and every page with its uuid, order and label (body
                              pages show the tagged text the XML builder reads)
        in/<uuid>.pages.json  page uuid -> {order, label, text, text_if_relabeled}:
                              the full text the builder reads, so a text fix can
                              quote an exact substring
        in/<uuid>.build.json  the page rows the builder reads, so `validate` can build
                              the XML before and after the fixes without a database
Output  out/<uuid>.json       {"action": "fix" | "hand_accept" | "leave",
                               "confidence": "high" | "medium" | "low",
                               "category": "...", "explanation": "...",
                               "label_fixes": [{"page_uuid", "label"}],
                               "text_fixes": [{"page_uuid", "old", "new"}]}
Apply   only high confidence, and only while the latest XML is the version that
        was reviewed and no tag changed since it was built.
        Never allowed: a text fix that changes a `<pageUUID>` marker or adds
          or moves an invisible character, and fixes after which a heading
          title is over-long (it holds body text) or holds a page marker (a
          heading tagged across a page break).
        Second review: a repair over one of the limits below is written only
          when a second reviewer approved it. `validate` writes the request
          `second/<uuid>.md` (the reasons and the page texts before and after
          the fixes); the reviewer, an agent that did not write the repair,
          answers in `second/<uuid>.json` with the SHA-256 of the output file,
          so the approval holds for that file only. Apply logs the approval
          with its reasons (`second_review` in `agent_review_log`). Without
          the approval, apply skips the agreement as "needs a second review".
          The limits: a text fix changes only the heading tags the builder
          reads and a few characters (no other tag-like text, no `<page>`
          marker), and leaves no heading tag without its partner on the page
          (unless the page had that same unpaired tag); the current pages
          build an XML that parses; compared word by word with the XML built
          before the fixes, the XML built after them changes no more than the
          named limits of text outside heading titles and page markers (body
          text a label fix moves in or out of the body counts in full, and so
          does every earlier apply of the agreement, from the
          `body_text_change` row each apply writes to `agent_review_log`) and
          holds no new long `<page>` marker (`measure_body_text_change`); a
          body page that leaves the body is short and has no heading tag.
        fix: the simulated rebuild must pass the hard rules. Label fixes set
          `pages.gold_label`. Text fixes go to the column the builder reads: a
          body page's `tagged_outputs.tagged_text_gold` when set, else its
          `tagged_text_corrected`; another page's `pages.processed_page_content`.
          An untagged page that becomes body gets a `tagged_outputs` row. The
          changed body tag rows get `updated_date = UTC_TIMESTAMP()`, so the
          scoped `xml_build` step takes the agreement.
        hand_accept: the latest XML becomes `status='verified'`,
          `status_source='manual'`, with the reason columns cleared. It is
          refused when that XML has an over-long heading title or a page marker in a title, and needs a
          second review when it has an over-long `<page>` marker. The
          `xml_status_reasons` rows stay as the record of why it failed, as for
          the earlier hand-accepts. With fixes, the fixes are written as for
          `fix`; the agreement is then rebuilt and accepted in a second round.
        leave: nothing is written.

Not taken: an invalid XML that a person set by hand (`status_source='manual'`,
for example `superseded_version` or `duplicate_of_served_*`). Those hold an
agreement back on purpose; a hand-accept would serve it.

Next steps: `sections`, `xml_build`, `xml_verify`, `sections`. The first
`sections` cuts the sections of a hand-accepted XML. It must run before
`xml_build`, because the build queue takes a verified XML with no sections and
would rebuild the accepted XML as invalid. A fixed agreement is not in the
sections queue yet, so the first `sections` passes over it.

There is no billed provider. The pipeline's billed route for this step is the
Dagster AI repair cycle (`d_ai_repair_asset`, `f_xml_repair_cycle_asset`)
behind the billed switch. It retags whole pages or excerpts with OpenAI and
records source-text bypass verdicts; it has no fix / hand_accept / leave
decision that maps onto this output format.

Simulation reuses the pipeline's own builder: `apply_safe_xml_tag_repairs_to_df`,
`generate_xml` and `find_hard_rule_violations`. `PAGE_SQL` copies the page query
of `f_xml_asset._run_xml_build_for_agreements`; keep the two in step.
"""
# pyright: reportAny=false, reportExplicitAny=false

from __future__ import annotations

import difflib
import hashlib
import json
import re
import unicodedata
import xml.etree.ElementTree as ET
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, cast

from sqlalchemy import bindparam, text
from sqlalchemy.engine import Connection

from etl.agent.review.base import (
    REVIEW_LOG_TABLE,
    Contract,
    Printer,
    ReviewDir,
    ReviewLog,
    SkipApply,
    problems,
    write_json,
)
from etl.agent.runtime import Runtime
from etl.agent.scans import SCANS, AgreementDoc, PageRow
from etl.agent.state import AgreementState, fetch_states, not_in_pipeline_reason
from etl.agent.status import position_of

GATE_POSITION = "gate:invalid_xml"
ACTIONS = ("fix", "hand_accept", "leave")
CONFIDENCES = ("high", "medium", "low")
LABELS = ("front_matter", "toc", "body", "sig", "back_matter")
OUTPUT_KEYS = frozenset({"action", "confidence", "category", "explanation", "label_fixes", "text_fixes"})
LABEL_FIX_KEYS = frozenset({"page_uuid", "label"})
TEXT_FIX_KEYS = frozenset({"page_uuid", "old", "new"})
NON_BODY_PREVIEW_CHARS = 1500
MAX_REASONS_SHOWN = 3
# A text fix may change at most this many characters of the text without heading tags:
# heading numbers and a few words. Adding, removing or moving heading tags changes none.
# Any other tag-like text counts as text, because the builder serves it as text.
MAX_TEXT_FIX_UNTAGGED_CHANGE = 80
# All text fixes of one page together. Without it, many small fixes could delete a paragraph.
MAX_PAGE_UNTAGGED_CHANGE = 160
# All text fixes of the agreement together: stops small swaps spread over many pages.
MAX_AGREEMENT_UNTAGGED_CHANGE = 400
# A label fix may move a body page out of body without a second review only when the
# page has no heading tag and at most this many words. Anything more removes served
# text: a second reviewer must approve it.
MAX_WORDS_RELABELED_OUT_OF_BODY = 300
# The caps above count characters of the fix text, so a fix that only moves a heading
# tag counts 0. Yet a closing tag moved past a paragraph puts that paragraph in a
# heading title, and the hard rules do not see it. The limits below are measured on
# the XML built before and after the fixes. Body text is the served text outside
# article and section titles and outside `<page>` markers (the reader never shows
# those), without whitespace and Unicode format characters. The two texts are
# compared word by word, and every deleted, replaced or inserted character counts:
# a gain never pays for a loss. A legit fix (a missing heading tag, a tag moved
# around a heading, a heading number) changes at most a heading's worth of text, and
# served headings stay under about 250 characters.
# A fix over one of these limits is not refused: it needs a second review (see
# `SECOND_DIR`). The owner's ruling of 2026-12-14: agents fix and accept edge cases
# themselves; a second agent, not the owner, checks the large ones.
# Body text the fixes may change around one page: the page and its two neighbors,
# because the builder moves a paragraph cut by a page break onto the earlier page.
MAX_PAGE_BODY_TEXT_CHANGE = 600
# Body text the fixes may change in the whole agreement, summed over every earlier
# xml-repair apply of the agreement (read from `agent_review_log`).
MAX_AGREEMENT_BODY_TEXT_CHANGE = 3000
# No served heading title was longer than 257 characters (local sections table,
# 2026-12-14, 1.2 million rows). A longer title holds body text.
MAX_HEADING_TITLE_CHARS = 300
# A `<page>` marker holds a printed page number ("12", "A-3", "- 12 -") or a piece of
# a document id the tagger split ("4893-"). The page-furniture code takes a page
# number as at most 4 digits. 20 characters leaves room for those; longer marker
# text is body text the tagger or a fix hid from the reader.
MAX_PAGE_MARKER_TEXT_CHARS = 20
# The action of the log row that records what one apply changed in the body text.
BODY_TEXT_LOG_ACTION = "body_text_change"
# The actions of the log rows that write fixes (not a plain hand-accept).
FIX_LOG_ACTIONS = ("gold_label", "text_fix", "insert_tags", "mark_stale")
BUILD_INPUT_SUFFIX = ".build.json"
# The folder of the second reviews, next to `in/` and `out/`. `validate` writes
# `second/<uuid>.md` (the request: the reasons and the text before and after the
# fixes); the second reviewer writes `second/<uuid>.json` (the answer).
SECOND_DIR = "second"
SECOND_REVIEW_KEYS = frozenset({"approve", "judgment_sha256", "request_sha256", "reviewer", "explanation"})
# What `request_sha256` holds when `validate` wrote no request: only the database shows the reason.
NO_REQUEST = "none"
# The action of the log row that records an approved second review.
SECOND_REVIEW_LOG_ACTION = "second_review"
PARSE_FAILURE = "xml_parse_failure"
NO_SECTIONS_REASON = (
    "the XML to accept yields no section rows: the build queue would rebuild an accepted XML "
    + "without sections as invalid"
)
_TAG_RE = re.compile(r"</?[A-Za-z][^<>]*>")
_HEADING_TAG_RE = re.compile(r"<(?:section|article)\b", re.IGNORECASE)
# The heading tags the builder reads (`f_xml.convert_to_xml`): exact, lower case, no attributes.
_BUILDER_HEADING_TAG_RE = re.compile(r"</?(?:section|article)>")
# The page markers the builder takes out of the text (`f_xml.INLINE_MARKER_RE`).
_PAGE_MARKER_RE = re.compile(r"<pageUUID>.*?</pageUUID>|<page>.*?</page>", re.DOTALL)
# Any piece of a page marker tag, complete or not.
_PAGE_TOKEN_RE = re.compile(r"</?page(?:uuid)?\b[^<>]*>?", re.IGNORECASE)
# The `<pageUUID>` markers alone: the builder and the body text measure key pages on them.
_PAGE_UUID_MARKER_RE = re.compile(r"<pageUUID>.*?</pageUUID>", re.DOTALL)
_PAGE_UUID_TOKEN_RE = re.compile(r"</?pageuuid\b[^<>]*>?", re.IGNORECASE)


def strip_tags(value: str) -> str:
    return _TAG_RE.sub("", value)


def strip_heading_tags(value: str) -> str:
    """The text without the heading tags the builder reads; any other tag-like text stays."""
    return _BUILDER_HEADING_TAG_RE.sub("", value)


# Code points that print nothing but are not in category Cf (Unicode default-ignorable
# and blank letters): combining grapheme joiner, Hangul fillers, Khmer inherent vowels,
# Mongolian and other variation selectors, the blank Braille pattern.
_INVISIBLE_RANGES = (
    (0x034F, 0x034F), (0x115F, 0x1160), (0x17B4, 0x17B5), (0x180B, 0x180F), (0x2800, 0x2800),
    (0x3164, 0x3164), (0xFE00, 0xFE0F), (0xFFA0, 0xFFA0), (0xE0100, 0xE01EF),
)


def _invisible(ch: str) -> bool:
    """A character the reader does not show: Unicode format characters and the other blank code points."""
    return unicodedata.category(ch) == "Cf" or any(low <= ord(ch) <= high for low, high in _INVISIBLE_RANGES)


def _invisible_in_place(value: str) -> Counter[tuple[str, str, str]]:
    """Each invisible character with the visible characters next to it, counted."""
    visible_before = ""
    found: list[tuple[str, str]] = []
    out: Counter[tuple[str, str, str]] = Counter()
    for ch in value:
        if _invisible(ch):
            found.append((visible_before, ch))
        else:
            for before, invisible in found:
                out[(before, invisible, ch)] += 1
            found = []
            visible_before = ch
    for before, invisible in found:
        out[(before, invisible, "")] += 1
    return out


def _format_chars(value: str) -> int:
    """Invisible characters (`_invisible`), such as zero-width spaces."""
    return sum(1 for ch in value if _invisible(ch))


# A heading tag the builder does not read: upper case, or with attributes.
_LOOSE_HEADING_TAG_RE = re.compile(r"</?(?:section|article)\b[^<>]*>", re.IGNORECASE)


def _other_tags(value: str) -> list[str]:
    """Tag-like text that is not a heading tag the builder reads, in order."""
    return [tag for tag in re.findall(r"<[^<>]*>?", strip_heading_tags(value))]


def _without_loose_heading_tags(value: str) -> str:
    """The text without heading tags of any spelling (`<SECTION>`, `<section id=1>`)."""
    return _LOOSE_HEADING_TAG_RE.sub("", value)


def untagged_change(old: str, new: str) -> int:
    """How many characters a replacement changes outside heading tags (the longer side of the changed middle)."""
    a, b = strip_heading_tags(old), strip_heading_tags(new)
    prefix = 0
    limit = min(len(a), len(b))
    while prefix < limit and a[prefix] == b[prefix]:
        prefix += 1
    suffix = 0
    while suffix < limit - prefix and a[len(a) - 1 - suffix] == b[len(b) - 1 - suffix]:
        suffix += 1
    return max(len(a), len(b)) - prefix - suffix


def text_fix_problem(old: str, new: str) -> str | None:
    """Why a text fix is never allowed, or None.

    No fix may add, remove or change a piece of a `<pageUUID>` marker, and no
    fix may add an invisible character (a zero-width space, for example) or
    move one to another place. Removing one is fine.
    """
    if _PAGE_UUID_TOKEN_RE.findall(old) != _PAGE_UUID_TOKEN_RE.findall(new) or (
        _PAGE_UUID_MARKER_RE.findall(old) != _PAGE_UUID_MARKER_RE.findall(new)
    ):
        return "adds, removes or changes a <pageUUID> marker; those markers must stay as they are"
    if _format_chars(new) > _format_chars(old) or _invisible_in_place(new) - _invisible_in_place(old):
        return "adds Unicode format characters (such as zero-width spaces) or moves one"
    return None


def text_fix_review_reason(old: str, new: str) -> str | None:
    """Why a text fix needs a second review, or None.

    Without one, a fix may add, remove or move only the heading tags the
    builder reads. Any other tag-like text (`<page>`, stray HTML such as `<u>`,
    an invented tag, a stray `<` or `>`) is served as text or hides text, so a
    change to it needs a second reviewer. One exception: a heading tag in a
    spelling the builder does not read (`<SECTION>`, `<section id=1>`) may be
    removed or rewritten as the exact tag.
    """
    # A heading tag in a spelling the builder does not read may be removed or rewritten
    # as the exact tag: that takes only tag text out. It may not be added.
    if _other_tags(strip_heading_tags(new)) != _other_tags(_without_loose_heading_tags(new)):
        return "adds a heading tag in a spelling the builder does not read (upper case or with attributes)"
    a, b = _without_loose_heading_tags(old), new
    if _other_tags(a) != _other_tags(b) or (
        strip_heading_tags(a).count("<"), strip_heading_tags(a).count(">")
    ) != (strip_heading_tags(b).count("<"), strip_heading_tags(b).count(">")):
        return "adds, removes or changes tag-like text other than <section>, </section>, <article> and </article>"
    return None


def text_fix_review_reasons(text_fixes: Sequence[dict[str, Any]]) -> list[str]:
    """Why the text fixes of one judgment need a second review: other tag-like text, or more than a few characters."""
    found: list[str] = []
    changed_on_page: dict[str, int] = {}
    for n, fix in enumerate(text_fixes, start=1):
        where = f"text_fixes[{n}]"
        old, new = str(fix["old"]), str(fix["new"])
        if (why := text_fix_review_reason(old, new)) is not None:
            found.append(f"{where}: {why}")
        changed = untagged_change(old, new)
        if changed > MAX_TEXT_FIX_UNTAGGED_CHANGE:
            found.append(
                f"{where}: changes {changed} characters of the text without tags; the limit without a second "
                + f"review is {MAX_TEXT_FIX_UNTAGGED_CHANGE} (heading tags, numbers and a few words)"
            )
        page_uuid = str(fix["page_uuid"])
        changed_on_page[page_uuid] = changed_on_page.get(page_uuid, 0) + changed
    for page_uuid, changed in sorted(changed_on_page.items()):
        if changed > MAX_PAGE_UNTAGGED_CHANGE:
            found.append(
                f"text_fixes on page {page_uuid}: together they change {changed} characters of the text "
                + f"without tags; the limit for one page without a second review is {MAX_PAGE_UNTAGGED_CHANGE}"
            )
    if (changed := sum(changed_on_page.values())) > MAX_AGREEMENT_UNTAGGED_CHANGE:
        found.append(
            f"text_fixes: together they change {changed} characters of the text without tags; the limit for "
            + f"the agreement without a second review is {MAX_AGREEMENT_UNTAGGED_CHANGE}"
        )
    return found


def section_count(xml_text: str) -> int:
    """Section rows the sections step would cut from this XML (0 when it does not parse)."""
    from etl.domain.g_sections import extract_sections_from_xml

    try:
        return len(extract_sections_from_xml(xml_text))
    except ET.ParseError:
        return 0


def _words(value: str | None) -> list[str]:
    """The words of a text, without Unicode format characters; empty words dropped."""
    if not value:
        return []
    words = ("".join(ch for ch in word if not _invisible(ch)) for word in value.split())
    return [word for word in words if word]


@dataclass(frozen=True)
class BodyText:
    """The served text of a built XML outside the heading titles and the `<page>` markers."""

    # page uuid -> words; text after the last page marker is under ""
    by_page: dict[str, list[str]]
    # article and section titles longer than MAX_HEADING_TITLE_CHARS
    long_titles: list[str]
    # `<page>` marker texts longer than MAX_PAGE_MARKER_TEXT_CHARS
    long_markers: list[str]
    # article and section titles that hold page marker text (a heading tagged across a page break)
    marker_titles: list[str]


def body_text(xml_text: str) -> BodyText | None:
    """Measure the body text of a built XML, per page. None when the XML does not parse.

    Every zone counts (front matter, TOC, body, sig pages, back matter), so a
    label fix that moves a page to another zone keeps its text. Titles are
    attributes, so the text a heading tag holds does not count; nor does the
    text of a `<page>` marker, which the reader never shows. A page's text is
    the text before its `<pageUUID>` marker.
    """
    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError:
        return None
    by_page: dict[str, list[str]] = {}
    long_titles: list[str] = []
    long_markers: list[str] = []
    marker_titles: list[str] = []
    pending: list[str] = []

    def visit(element: ET.Element) -> None:
        nonlocal pending
        title = element.get("title") or ""
        if element.tag in ("article", "section") and len(title) > MAX_HEADING_TITLE_CHARS:
            long_titles.append(title)
        if element.tag in ("article", "section") and _PAGE_TOKEN_RE.search(title):
            marker_titles.append(title)
        if element.tag == "pageUUID":
            key = (element.text or "").strip()
            by_page[key] = by_page.get(key, []) + pending
            pending = []
        elif element.tag == "page":
            if len((element.text or "").strip()) > MAX_PAGE_MARKER_TEXT_CHARS:
                long_markers.append((element.text or "").strip())
        else:
            pending += _words(element.text)
        for child in element:
            if child.tag != "metadata":
                visit(child)
            pending += _words(child.tail)

    visit(root)
    if pending:
        by_page[""] = by_page.get("", []) + pending
    return BodyText(by_page=by_page, long_titles=long_titles, long_markers=long_markers, marker_titles=marker_titles)


def long_title_problem(titles: Sequence[str]) -> str:
    return (
        f"{len(titles)} heading title(s) longer than {MAX_HEADING_TITLE_CHARS} characters, so they hold body text, "
        + f"for example {titles[0][:80]!r}: fix the tags first"
    )


def marker_title_problem(titles: Sequence[str]) -> str:
    return (
        f"{len(titles)} heading title(s) hold a page marker, for example {titles[0][:80]!r}: a heading that a page "
        + "break splits is tagged on its first page only"
    )


def long_marker_problem(markers: Sequence[str]) -> str:
    return (
        f"{len(markers)} <page> marker(s) with more than {MAX_PAGE_MARKER_TEXT_CHARS} characters of text, which "
        + f"the reader never shows, for example {markers[0][:80]!r}"
    )


# Why a fix needs a second review when the current pages build no XML that parses. The
# builder joins the body pages and moves text across page breaks before it reads
# headings, so a measure on the page texts alone can miss text a fix moves into a title.
UNMEASURABLE_REASON = (
    "the current pages build no XML that parses, so the body text the fixes change "
    + "cannot be measured the way the builder reads it"
)


def _unclosed_headings(page_text: str) -> list[str]:
    """The heading tags of one page text that have no partner on the page, in order.

    A closing tag with no opening tag before it, and an opening tag with no
    closing tag after it, are unclosed: the builder pairs them across pages.
    """
    unmatched: list[str] = []
    open_tags: list[str] = []
    for tag in _BUILDER_HEADING_TAG_RE.findall(page_text):
        if not tag.startswith("</"):
            open_tags.append(tag)
        elif open_tags and open_tags[-1] == tag.replace("/", ""):
            _ = open_tags.pop()
        else:
            unmatched.append(tag)
    return unmatched + open_tags


# A run of changed pages whose changed middle holds more words than this is not diffed
# as one text: the diff takes time that grows with the square of its length. The run
# counts the sum of its pages' own diffs instead, which can only count more.
MAX_DIFF_WORDS = 4000


def _trim(before: Sequence[str], after: Sequence[str]) -> tuple[Sequence[str], Sequence[str]]:
    """The two word lists without their common start and end."""
    prefix = 0
    limit = min(len(before), len(after))
    while prefix < limit and before[prefix] == after[prefix]:
        prefix += 1
    suffix = 0
    while suffix < limit - prefix and before[len(before) - 1 - suffix] == after[len(after) - 1 - suffix]:
        suffix += 1
    return before[prefix : len(before) - suffix], after[prefix : len(after) - suffix]


def changed_chars(before: Sequence[str], after: Sequence[str]) -> int:
    """Characters deleted, replaced or inserted between two word lists. A gain never offsets a loss."""
    before, after = _trim(before, after)
    if not before and not after:
        return 0
    changed = 0
    matcher = difflib.SequenceMatcher(None, before, after, autojunk=False)
    for op, i1, i2, j1, j2 in matcher.get_opcodes():
        if op == "equal":
            continue
        deleted = sum(len(word) for word in before[i1:i2])
        inserted = sum(len(word) for word in after[j1:j2])
        changed += max(deleted, inserted)
    return changed


def _new_items(before: Sequence[str], after: Sequence[str]) -> list[str]:
    """The items of `after` that `before` does not hold (as a multiset)."""
    left = Counter(before)
    out: list[str] = []
    for item in after:
        if left[item] > 0:
            left[item] -= 1
        else:
            out.append(item)
    return out


@dataclass(frozen=True)
class BodyTextChange:
    """How much body text the fixes change: the worst window and the whole agreement."""

    # characters changed around the worst page, its order and uuid
    window: int
    window_page: tuple[Any, str] | None
    total: int
    # what is never allowed (a heading title that holds body text)
    problems: list[str]
    # what needs a second review (a change over a limit, a build that cannot be measured)
    review_reasons: list[str]


def measure_body_text_change(
    before_xml: str | None,
    after_xml: str | None,
    pages: Sequence[dict[str, Any]],
    fixed: Sequence[dict[str, Any]],
    *,
    earlier_total: int = 0,
) -> BodyTextChange:
    """What the fixes change in the served body text, with the problems and the reasons for a second review.

    `before_xml` is the build of the current `pages` and `after_xml` the
    build of the `fixed` pages. An `after_xml` that does not parse gives no
    problem here: the hard rules and the parse check refuse it. When
    `before_xml` does not parse, nothing is measured: the fixes need a second
    review (`UNMEASURABLE_REASON`). `earlier_total` is what earlier applies of
    this contract changed in the agreement; it counts against the agreement
    limit.

    Every zone of the XML counts, so a label fix that moves a page between
    zones changes no text there. Body text that leaves the body zone, or
    enters it, through a label fix counts as changed in full, on that page.
    """
    built_after = None if after_xml is None else body_text(after_xml)
    if built_after is None:
        return BodyTextChange(window=0, window_page=None, total=0, problems=[], review_reasons=[])
    hard = [long_title_problem(built_after.long_titles)] if built_after.long_titles else []
    if built_after.marker_titles:
        built_first = None if before_xml is None else body_text(before_xml)
        already = built_first is not None and bool(built_first.marker_titles)
        hard.append(
            marker_title_problem(built_after.marker_titles)
            + (" (the build before the fixes already has such a title: the repair must retag that heading too)" if already else "")
        )
    found: list[str] = []
    built_before = None if before_xml is None else body_text(before_xml)
    if built_before is None:
        return BodyTextChange(window=0, window_page=None, total=0, problems=hard, review_reasons=[UNMEASURABLE_REASON])
    before, after = built_before, built_after
    if new_markers := _new_items(before.long_markers, after.long_markers):
        found.append(long_marker_problem(new_markers))
    ordered = sorted(pages, key=lambda p: (int(p["page_order"]), str(p["page_uuid"])))
    keys = [str(p["page_uuid"]) for p in ordered]
    keys += [k for k in sorted(set(before.by_page) | set(after.by_page)) if k not in set(keys)]

    def words(text_: BodyText, window: Sequence[str]) -> list[str]:
        return [word for key in window for word in text_.by_page.get(key, [])]

    # Characters that leave or enter the body zone through a label fix, by page.
    was_body = {str(p["page_uuid"]): p["source_page_type"] == "body" for p in pages}
    zone_moved: dict[str, int] = {}
    for page in fixed:
        key = str(page["page_uuid"])
        if key in was_body and was_body[key] != (page["source_page_type"] == "body"):
            moved = before.by_page.get(key, []) if was_body[key] else after.by_page.get(key, [])
            zone_moved[key] = sum(len(word) for word in moved)

    differs = [before.by_page.get(k, []) != after.by_page.get(k, []) for k in keys]
    worst = (0, -1)
    for index, changed in enumerate(differs):
        if not changed and keys[index] not in zone_moved:
            continue
        window = keys[max(0, index - 1) : index + 2]
        in_window = changed_chars(words(before, window), words(after, window)) + sum(
            zone_moved.get(key, 0) for key in window
        )
        worst = max(worst, (in_window, index))
    # Runs of pages that differ: a page whose text did not change bounds a run, so
    # no text moved across it, and each run is compared as one text.
    total = sum(zone_moved.values())
    index = 0
    while index < len(keys):
        if not differs[index]:
            index += 1
            continue
        end = index
        while end < len(keys) and differs[end]:
            end += 1
        run_before, run_after = _trim(words(before, keys[index:end]), words(after, keys[index:end]))
        # Both counts are at least the true change (the diff is not always the smallest one, and
        # text that moves across a page break counts on both pages), so the smaller one is safe.
        per_page = sum(changed_chars(words(before, [key]), words(after, [key])) for key in keys[index:end])
        if max(len(run_before), len(run_after)) <= MAX_DIFF_WORDS:
            total += min(changed_chars(run_before, run_after), per_page)
        else:
            total += per_page
        index = end
    window_page = None
    if worst[1] >= 0:
        key = keys[worst[1]]
        page = next((p for p in ordered if str(p["page_uuid"]) == key), None)
        window_page = (None if page is None else page["page_order"], key)
    if worst[0] > MAX_PAGE_BODY_TEXT_CHANGE and window_page is not None:
        found.append(
            f"the fixes change {worst[0]} characters of body text (text outside heading titles and page markers, "
            + "without spaces, and body text a label fix moves in or out of the body) around page "
            + f"{window_page[0]} ({window_page[1]}); the limit for a page and its two neighbors is "
            + f"{MAX_PAGE_BODY_TEXT_CHANGE}. A tag moved past body text puts that text in a title"
        )
    # A round that changes no body text is never held back by what earlier rounds changed.
    if total and total + earlier_total > MAX_AGREEMENT_BODY_TEXT_CHANGE:
        earlier = f" plus {earlier_total} in earlier xml-repair applies" if earlier_total else ""
        found.append(
            f"the fixes change {total} characters of body text (text outside heading titles and page markers, "
            + f"without spaces){earlier}; the limit for the agreement is {MAX_AGREEMENT_BODY_TEXT_CHANGE}"
        )
    return BodyTextChange(window=worst[0], window_page=window_page, total=total, problems=hard, review_reasons=found)


def body_text_problems(
    before_xml: str | None,
    after_xml: str | None,
    pages: Sequence[dict[str, Any]],
    fixed: Sequence[dict[str, Any]],
) -> list[str]:
    """The problems and review reasons of `measure_body_text_change`, for one round with no earlier applies."""
    change = measure_body_text_change(before_xml, after_xml, pages, fixed)
    return change.problems + change.review_reasons


def marker_problems(
    pages: Sequence[dict[str, Any]], fixed: Sequence[dict[str, Any]], text_fixed: set[str]
) -> tuple[list[str], list[str]]:
    """Pages whose text fixes changed a page marker or left a heading tag without its partner on the page.

    Returns (problems, reasons for a second review). A changed `<pageUUID>`
    marker is a problem: it is never allowed. A changed `<page>` marker and an
    unpaired heading tag need a second review. A changed marker is one whose
    text, number or place among the markers changed. A text fix is compared
    with the text the builder reads for the page under its new label, before
    any text fix.
    """
    hard: list[str] = []
    found: list[str] = []
    after = {str(p["page_uuid"]): p for p in fixed}
    for page in pages:
        page_uuid = str(page["page_uuid"])
        if page_uuid not in text_fixed:
            continue
        fixed_page = after[page_uuid]
        if fixed_page["source_page_type"] == page["source_page_type"]:
            old_text = str(page["tagged_output"] or "")
        elif fixed_page["source_page_type"] == "body":
            old_text = str(page["body_text"] or "")
        else:
            old_text = str(page["processed_page_content"] or "")
        new_text = str(fixed_page["tagged_output"] or "")
        if _PAGE_UUID_MARKER_RE.findall(old_text) != _PAGE_UUID_MARKER_RE.findall(new_text) or (
            _PAGE_UUID_TOKEN_RE.findall(old_text) != _PAGE_UUID_TOKEN_RE.findall(new_text)
        ):
            hard.append(f"text fixes on {page_uuid} change a <pageUUID> marker; those markers must stay as they are")
        elif _PAGE_MARKER_RE.findall(old_text) != _PAGE_MARKER_RE.findall(new_text) or (
            _PAGE_TOKEN_RE.findall(old_text) != _PAGE_TOKEN_RE.findall(new_text)
        ):
            found.append(f"text fixes on {page_uuid} change a <page> marker")
        # Only a tag the fixes leave unpaired: a fix that pairs or removes one is fine.
        if Counter(_unclosed_headings(new_text)) - Counter(_unclosed_headings(old_text)):
            found.append(
                f"text fixes on {page_uuid} leave a <section> or <article> tag without its partner on the page; "
                + "the builder would pair it with a tag on another page"
            )
    return hard, found


# The columns `generate_xml` reads, in the order the XML build query selects them.
BUILD_COLUMNS = (
    "agreement_uuid",
    "page_uuid",
    "page_order",
    "raw_page_content",
    "source_page_type",
    "tagged_output",
    "url",
    "filing_date",
    "source_is_txt",
    "source_is_html",
)
# What `in/<uuid>.build.json` holds per page: the builder's columns and what `apply_fixes` reads.
BUILD_INPUT_KEYS = (*BUILD_COLUMNS, "processed_page_content", "body_text")


def build_input(pages: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """The page rows that `validate` builds the XML from, for `in/<uuid>.build.json`."""
    return [{key: page.get(key) for key in BUILD_INPUT_KEYS} for page in pages]


def read_build_input(path: Path) -> list[dict[str, Any]]:
    """Read `in/<uuid>.build.json` back. JSON holds the filing date as text; the builder needs a date."""
    pages = cast("list[dict[str, Any]]", json.loads(path.read_text()))
    for page in pages:
        value = page.get("filing_date")
        if isinstance(value, str):
            try:
                page["filing_date"] = datetime.fromisoformat(value)
            except ValueError:
                pass
    return pages


def page_sql(schema: str) -> str:
    """Every page of one agreement as the XML builder reads it, plus what the apply step needs.

    `source_page_type` is the effective label (gold label first) and
    `tagged_output` the text the builder reads, as in the build query of
    `f_xml_asset._run_xml_build_for_agreements`. `body_text` is the text the
    builder would read if the page were body.
    """
    return f"""
        SELECT
            p.agreement_uuid,
            p.page_uuid,
            p.page_order,
            p.raw_page_content,
            COALESCE(p.gold_label, p.source_page_type) AS source_page_type,
            CASE
                WHEN COALESCE(p.gold_label, p.source_page_type) = 'body' THEN
                    COALESCE(t.tagged_text_gold, t.tagged_text_corrected, t.tagged_text, p.processed_page_content)
                ELSE p.processed_page_content
            END AS tagged_output,
            a.url,
            a.filing_date,
            p.source_is_txt,
            p.source_is_html,
            p.processed_page_content,
            p.gold_label,
            p.source_page_type AS model_label,
            COALESCE(t.tagged_text_gold, t.tagged_text_corrected, t.tagged_text, p.processed_page_content)
                AS body_text,
            t.page_uuid IS NOT NULL AS has_tags,
            t.tagged_text_gold IS NOT NULL AS has_gold_tags,
            t.tagged_text_gold,
            t.tagged_text_corrected,
            t.updated_date AS tags_updated_date
        FROM {schema}.pages p
        JOIN {schema}.agreements a
          ON a.agreement_uuid = p.agreement_uuid
        LEFT JOIN {schema}.tagged_outputs t
          ON t.page_uuid = p.page_uuid
        WHERE p.agreement_uuid = :agreement_uuid
        ORDER BY p.page_order
    """


def load_pages(conn: Connection, schema: str, agreement_uuid: str) -> list[dict[str, Any]]:
    rows = conn.execute(text(page_sql(schema)), {"agreement_uuid": agreement_uuid}).mappings().fetchall()
    pages = [dict(row) for row in rows]
    for page in pages:
        page["has_tags"] = bool(page["has_tags"])
        page["has_gold_tags"] = bool(page["has_gold_tags"])
    return pages


def apply_fixes(pages: Sequence[dict[str, Any]], fixes: dict[str, Any]) -> tuple[list[dict[str, Any]], list[str]]:
    """Apply label fixes, then text fixes, to copies of the page rows. Returns (pages, problems).

    A label fix sets the effective label. The page's builder text becomes its
    tag text when it becomes body (its plain text when it has no tag row), and
    its plain text otherwise. A text fix replaces `old` in the builder text of
    the page under its new label; `old` must occur there exactly once. A fix
    that cannot apply is skipped and named in the problems.
    """
    out = [dict(page) for page in pages]
    by_uuid = {str(page["page_uuid"]): page for page in out}
    found: list[str] = []
    label_fixes: list[dict[str, Any]] = fixes.get("label_fixes") or []
    text_fixes: list[dict[str, Any]] = fixes.get("text_fixes") or []
    for fix in label_fixes:
        page = by_uuid.get(str(fix["page_uuid"]))
        if page is None:
            found.append(f"label fix: unknown page {fix['page_uuid']}")
            continue
        page["source_page_type"] = fix["label"]
        page["tagged_output"] = page["body_text"] if fix["label"] == "body" else page["processed_page_content"]
    for fix in text_fixes:
        page = by_uuid.get(str(fix["page_uuid"]))
        if page is None:
            found.append(f"text fix: unknown page {fix['page_uuid']}")
            continue
        current = str(page["tagged_output"] or "")
        count = current.count(fix["old"])
        if count != 1:
            found.append(
                f"text fix on {fix['page_uuid']}: 'old' found {count} times (must be exactly once): {fix['old'][:80]!r}"
            )
            continue
        page["tagged_output"] = current.replace(fix["old"], fix["new"], 1)
    return out, found


def _page_ref(page_uuid: str, order_of: dict[str, Any]) -> str:
    order = order_of.get(page_uuid)
    return page_uuid if order is None else f"page {order} {page_uuid}"


def simulate(pages: Sequence[dict[str, Any]]) -> tuple[str | None, list[str]]:
    """Build the XML the pipeline would build from these page rows; run the hard rules.

    Returns (xml text or None, violations as lines). No violations means the
    rebuilt XML would verify. Writes nothing.
    """
    import pandas as pd

    from etl.domain.f_xml import generate_xml
    from etl.domain.xml_df_repairs import apply_safe_xml_tag_repairs_to_df
    from etl.domain.xml_hard_rules import find_hard_rule_violations

    if not pages:
        return None, ["no pages"]
    df = pd.DataFrame([{column: page.get(column) for column in BUILD_COLUMNS} for page in pages])
    repaired = apply_safe_xml_tag_repairs_to_df(df, context=None, log_prefix="xml-repair simulate")
    xml, failures = generate_xml(repaired, {})
    if failures:
        return None, [f"generation failure: {failure.error}" for failure in failures]
    if not xml:
        return None, ["no XML generated (no body pages?)"]
    xml_text = xml[0].xml
    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError as exc:
        return xml_text, [f"{PARSE_FAILURE}: {exc}"]
    order_of = {str(page["page_uuid"]): page.get("page_order") for page in pages}
    violations = [
        f"{v.reason_code}: {v.reason_detail}"
        + (
            f" ({'; '.join(_page_ref(u, order_of) for u in v.page_uuids[:MAX_REASONS_SHOWN])})"
            if v.page_uuids
            else ""
        )
        for v in find_hard_rule_violations(root)
    ]
    return xml_text, violations


def simulate_fix(
    conn: Connection, schema: str, agreement_uuid: str, fixes: dict[str, Any]
) -> tuple[list[str], list[str]]:
    """Read-only: apply proposed fixes in memory and simulate the rebuild.

    `fixes` holds `label_fixes` and `text_fixes` as in an output file.
    Returns (hard-rule violations of the rebuilt XML and what the fixes damage
    in the body text, fixes that did not apply). Both empty means the fix would
    pass. A line that starts with "needs a second review" does not refuse the
    fix: apply writes it once a second reviewer approves.
    """
    pages = load_pages(conn, schema, agreement_uuid)
    if not pages:
        return [], [f"agreement {agreement_uuid} has no pages"]
    trial = try_fixes(pages, fixes)
    reasons = [f"needs a second review: {reason}" for reason in relabel_reasons(pages, fixes) + trial.review_reasons]
    return trial.violations + trial.body_text_problems + reasons, trial.found


@dataclass
class _Trial:
    """The fixed pages, their simulated build and what is wrong with it."""

    fixed: list[dict[str, Any]]
    # fixes that did not apply
    found: list[str]
    xml_text: str | None
    violations: list[str]
    # what is never allowed: a changed `<pageUUID>` marker, body text in a heading title
    body_text_problems: list[str]
    # what needs a second review: changed `<page>` markers, unpaired heading tags, body text over a limit
    review_reasons: list[str]
    # characters of body text the fixes change in the agreement
    body_text_change: int
    # the build of the pages before the fixes (None when nothing was built)
    before_xml: str | None
    # True when the build before the fixes did not parse, so `body_text_change` measures nothing
    unmeasured: bool
    # the reasons of this round alone, as `validate` finds them without the earlier applies
    round_reasons: list[str]


def try_fixes(pages: Sequence[dict[str, Any]], fixes: dict[str, Any], *, earlier_total: int = 0) -> _Trial:
    """Apply fixes in memory, build the XML before and after them, and compare the body text.

    `earlier_total` is the body text earlier applies changed in the agreement.
    """
    fixed, found = apply_fixes(pages, fixes)
    xml_text, violations = simulate(fixed)
    before_xml, _ = simulate(pages)
    text_fixes: list[dict[str, Any]] = fixes.get("text_fixes") or []
    text_fixed = {str(fix["page_uuid"]) for fix in text_fixes}
    change = measure_body_text_change(before_xml, xml_text, pages, fixed, earlier_total=earlier_total)
    marker_hard, marker_reasons = marker_problems(pages, fixed, text_fixed)
    alone = change if not earlier_total else measure_body_text_change(before_xml, xml_text, pages, fixed)
    return _Trial(
        fixed=fixed,
        found=found,
        xml_text=xml_text,
        violations=violations,
        body_text_problems=marker_hard + change.problems,
        review_reasons=marker_reasons + change.review_reasons,
        body_text_change=change.total,
        before_xml=before_xml,
        unmeasured=UNMEASURABLE_REASON in change.review_reasons,
        round_reasons=marker_reasons + alone.review_reasons,
    )


def relabel_reasons(pages: Sequence[dict[str, Any]], fixes: dict[str, Any]) -> list[str]:
    """Label fixes that move a long or tagged body page out of the body: each needs a second review."""
    by_uuid = {str(page["page_uuid"]): page for page in pages}
    found: list[str] = []
    label_fixes: list[dict[str, Any]] = fixes.get("label_fixes") or []
    for fix in label_fixes:
        page = by_uuid.get(str(fix["page_uuid"]))
        if page is None or page["source_page_type"] != "body" or fix["label"] == "body":
            continue
        body = str(page["tagged_output"] or "")
        words = len(strip_tags(body).split())
        if _HEADING_TAG_RE.search(body) or words > MAX_WORDS_RELABELED_OUT_OF_BODY:
            found.append(
                f"the label fix moves body page {page['page_order']} ({fix['page_uuid']}) "
                + f"to {fix['label']}, and it holds {words} words"
                + (" and heading tags" if _HEADING_TAG_RE.search(body) else "")
                + "; without a second review a page may leave body only without heading tags and with at most "
                + f"{MAX_WORDS_RELABELED_OUT_OF_BODY} words"
            )
    return found


DIFF_CONTEXT_WORDS = 12
# Words shown from each end of a page that a label fix moves to another zone.
RELABEL_EXCERPT_WORDS = 60


def fix_diff(pages: Sequence[dict[str, Any]], fixed: Sequence[dict[str, Any]]) -> list[str]:
    """The text the builder reads before and after the fixes: each change with a few words around it.

    Per changed page, each changed run of words is shown as a `-` line (before)
    and a `+` line (after) between two lines of unchanged words. A page is
    often one long line, so a line diff would show the whole page twice.
    """
    after = {str(page["page_uuid"]): page for page in fixed}
    lines: list[str] = []
    for page in sorted(pages, key=lambda p: (int(p["page_order"]), str(p["page_uuid"]))):
        new = after[str(page["page_uuid"])]
        old_text, new_text = str(page["tagged_output"] or ""), str(new["tagged_output"] or "")
        if old_text == new_text and page["source_page_type"] == new["source_page_type"]:
            continue
        lines.append("")
        lines.append(
            f"## page {page['page_order']} | {page['page_uuid']} | label {page['source_page_type']} -> "
            + str(new["source_page_type"])
        )
        old_words, new_words = old_text.split(), new_text.split()
        if page["source_page_type"] != new["source_page_type"]:
            # The reviewer must see what enters or leaves the body without opening `in/`.
            shown_words = new_words if len(new_words) <= 2 * RELABEL_EXCERPT_WORDS else [
                *new_words[:RELABEL_EXCERPT_WORDS], "[...]", *new_words[-RELABEL_EXCERPT_WORDS:]
            ]
            lines.append(f"text of the relabeled page ({len(new_words)} words): " + " ".join(shown_words))
            if len(new_words) > 2 * RELABEL_EXCERPT_WORDS:
                lines.append("(the middle is left out: read the whole page from the database, not from `in/`)")
        if old_words == new_words:
            lines.append(
                f"(the text does not change: {len(old_words)} words)"
                if old_text == new_text
                else f"(only spaces or line breaks change: {len(old_words)} words)"
            )
            continue
        matcher = difflib.SequenceMatcher(None, old_words, new_words, autojunk=False)
        for op, i1, i2, j1, j2 in matcher.get_opcodes():
            if op == "equal":
                continue
            lines.append("  ... " + " ".join(old_words[max(0, i1 - DIFF_CONTEXT_WORDS) : i1]))
            if i2 > i1:
                lines.append("- " + " ".join(old_words[i1:i2]))
            if j2 > j1:
                lines.append("+ " + " ".join(new_words[j1:j2]))
            lines.append("  " + " ".join(old_words[i2 : i2 + DIFF_CONTEXT_WORDS]) + " ...")
    return lines


def _titles(xml_text: str | None) -> list[str]:
    """The article and section titles of a built XML, in order (empty when it does not parse)."""
    if not xml_text:
        return []
    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError:
        return []
    return [f"{element.tag}: {element.get('title') or ''}" for element in root.iter() if element.tag in ("article", "section")]


def heading_diff(before_xml: str | None, after_xml: str | None) -> list[str]:
    """The headings the built XML loses (`-`) and gains (`+`) through the fixes."""
    before, after = _titles(before_xml), _titles(after_xml)
    lines = [f"{len(before)} headings before the fixes, {len(after)} after."]
    for op, i1, i2, j1, j2 in difflib.SequenceMatcher(None, before, after, autojunk=False).get_opcodes():
        if op == "equal":
            continue
        lines += [f"- {title}" for title in before[i1:i2]]
        lines += [f"+ {title}" for title in after[j1:j2]]
    return lines


def second_request_path(rdir: ReviewDir, agreement_uuid: str) -> Path:
    return rdir.root / SECOND_DIR / f"{agreement_uuid}.md"


def second_review_path(rdir: ReviewDir, agreement_uuid: str) -> Path:
    return rdir.root / SECOND_DIR / f"{agreement_uuid}.json"


def read_second_review(
    path: Path, digest: str, request_digest: str = NO_REQUEST
) -> tuple[dict[str, Any] | None, str, list[str]]:
    """Read `second/<uuid>.json`. Returns (the approval or None, why there is none, problems with the file).

    An approval counts only for the output file and the request it was written
    for: its `judgment_sha256` must be the SHA-256 of `out/<uuid>.json` as it is
    now, and its `request_sha256` that of `second/<uuid>.md` as `validate` writes
    it now (`none` when there is no request). The request lists the reasons and
    shows the page texts, so an approval never covers a change the reviewer did
    not see.
    """
    if not path.is_file():
        return None, f"write {SECOND_DIR}/{path.name}", []
    try:
        review: Any = json.loads(path.read_text())
    except json.JSONDecodeError as exc:
        return None, "", [f"{SECOND_DIR}/{path.name}: not valid JSON ({exc})"]
    if not isinstance(review, dict) or frozenset(cast("dict[Any, Any]", review)) != SECOND_REVIEW_KEYS:
        return None, "", [
            f"{SECOND_DIR}/{path.name}: must be an object with exactly the keys {', '.join(sorted(SECOND_REVIEW_KEYS))}"
        ]
    review = cast("dict[str, Any]", review)
    found: list[str] = []
    if not isinstance(review["approve"], bool):
        found.append(f"{SECOND_DIR}/{path.name}: approve must be true or false")
    for key in ("judgment_sha256", "request_sha256", "reviewer", "explanation"):
        if not isinstance(review[key], str) or not review[key].strip():
            found.append(f"{SECOND_DIR}/{path.name}: {key} must be a non-empty string")
    if found:
        return None, "", found
    if review["judgment_sha256"].strip().lower() != digest:
        return None, "the second review was written for another version of the output file: review it again", []
    if review["request_sha256"].strip().lower() != request_digest:
        return None, "the second review was written for another version of the request: review it again", []
    if not review["approve"]:
        return None, f"the second reviewer {review['reviewer'].strip()} declined: {review['explanation'].strip()}", []
    return (
        {
            "reviewer": review["reviewer"].strip(),
            "explanation": review["explanation"].strip(),
            "judgment_sha256": digest,
            "request_sha256": request_digest,
        },
        "",
        [],
    )


def second_request_text(
    agreement_uuid: str,
    digest: str,
    judgment: dict[str, Any],
    reasons: Sequence[str],
    diff: Sequence[str],
    headings: Sequence[str] = (),
) -> str:
    """The request a second reviewer reads: why the repair needs them and what it changes."""
    lines = [
        f"# Second review: {agreement_uuid}",
        "",
        "This repair is larger than a first judge may apply alone. You are the second reviewer: an agent",
        "that did not write the repair. Read the case (`in/` of this folder), the repair",
        f"(`out/{agreement_uuid}.json`) and the changes below. Approve only when every change keeps the",
        "agreement's own text as the filing prints it and the owner's rulings in `BRIEF.md` allow it.",
        "",
        f"Write `{SECOND_DIR}/{agreement_uuid}.json`:",
        "",
        '    {"approve": true | false,',
        f'     "judgment_sha256": "{digest}",',
        '     "request_sha256": "the SHA-256 of this file (shasum -a 256 <this file>)",',
        '     "reviewer": "who you are, for example agent-2",',
        '     "explanation": "one or two plain sentences: what you checked and why you approve or decline"}',
        "",
        "The approval holds only for this exact output file and this exact request. Apply refuses it when",
        "the database holds other page texts than this request shows. The one thing apply may add is what",
        "earlier repairs of this agreement did: one that left no measure, or changes that with this one",
        "pass the limit for the agreement. The approval covers that too.",
        "",
        f"action: {judgment['action']} | confidence: {judgment['confidence']} | category: {judgment['category']}",
        f"explanation: {judgment['explanation']}",
        "",
        "## Why a second review",
        *[f"- {reason}" for reason in reasons],
        "",
        "# The headings of the built XML",
        *(headings or ["(not built in this folder)"]),
        "",
        "# The text the builder reads, before and after the fixes",
        "Each change: the words before it, the removed words (-), the added words (+), the words after it.",
        *(diff or ["", "(no page text to compare in this folder: read the fixes in the output file)"]),
    ]
    return "\n".join(lines) + "\n"


BRIEF = """# Brief: settle agreements whose XML failed the hard rules

You stand in for the pipeline's XML repair step. Each agreement here has a latest XML that failed
the hard rules, so no sections are cut from it and it is not served. You read the case and decide
one of three actions. The owner's rulings below decide which.

One exception: a case file that says `REOPENED`. Its latest XML is verified and served (it passed the
hard rules, or it was accepted as printed), but a defect was reported. The case file lists the scan
findings. Check each one against the page text. Choose `fix` when the defect is real and `leave` when
it is not. `hand_accept` is refused, with or without fixes, also where ruling 3 asks for it. A `fix`
is applied only when the simulated build after it has no violations. An XML accepted as printed
(`status_source manual`) can keep violations that come only from its odd numbering: then no fix can be
applied, so choose `leave` and name the defect in the explanation. The simulated build may pass before
your fix too, so a pass does not prove that the defect is gone: check the headings of the rebuilt XML
yourself.

## Files
- `in/<uuid>.md`: the case. Deal header, the latest XML status and stored reasons, the violations of
  a fresh simulated build, then every page in order with its uuid, order and label. Body pages show
  the tagged text the XML builder reads. Other pages show their plain text, cut at 1,500 characters.
- `in/<uuid>.pages.json`: page uuid -> `order`, `label`, `text` (the full text the builder reads now)
  and `text_if_relabeled` (the text the builder would read after a label fix: the tag text for a page
  that becomes body, the plain text for a body page that stops being body).
- Labels: `body`, `front_matter`, `toc`, `sig`, `back_matter`. Only body pages carry structure tags.
  `<article>...</article>` and `<section>...</section>` mark headings; they decide the XML tree.

## What to write
For each agreement, write `out/<uuid>.json`:

    {"action": "fix" | "hand_accept" | "leave",
     "confidence": "high" | "medium" | "low",
     "category": "short tag, for example ner_tag, page_label, misprint, genuine_structure, garbled",
     "explanation": "one or two plain sentences: what is wrong and what you did",
     "label_fixes": [{"page_uuid": "...", "label": "body"}],
     "text_fixes": [{"page_uuid": "...", "old": "exact text", "new": "replacement"}]}

- `fix` needs at least one label fix or text fix. `hand_accept` and `leave` need an explanation.
  `leave` takes no fixes.
- Label fixes apply first. Each text fix then applies to the text the builder reads for that page
  under its new label. `old` must occur exactly once in that text: copy it from `pages.json` and
  include enough context to make it unique. Several text fixes on one page apply in order.
- Never allowed, whoever reviews: a fix that adds, removes or changes a `<pageUUID>...</pageUUID>`
  marker; a fix that adds or moves invisible characters such as zero-width spaces; a heading title
  that holds a page marker (tag a heading that a page break splits on its first page only); fixes
  after which a
  heading title is longer than {{MAX_TITLE}} characters (moving a closing tag past a paragraph
  puts the paragraph in a title: never do that); a hand-accept of an XML with such a title.
- You may repair an edge case that the parser cannot handle, also when the repair is large. A
  small repair is applied on your word alone. A repair over one of the limits below is applied
  once a second reviewer approves it: make the repair that is right, and do not shrink it or
  choose `leave` to stay under a limit.
- The limits of a small repair:
  - A text fix adds, removes or moves only the heading tags `<section>`, `</section>`, `<article>`
    and `</article>`, written exactly so. Any other tag-like text (`<page>...</page>`, stray HTML
    such as `<u>`, a stray `<` or `>`) stays as it is.
  - Without the heading tags, `old` and `new` differ by at most {{MAX_TEXT}} characters (heading
    numbers and a few words), all fixes on one page by at most {{MAX_PAGE}}, and all fixes of
    the agreement by at most {{MAX_AGREEMENT_TEXT}}.
  - Every heading tag you add or move has its partner on the same page: the builder pairs a tag
    left open on one page with a tag on a later page. A heading that a page break splits is
    tagged on its first page only (`<section>Section 1.13</section>`).
  - A heading tag in a spelling the builder does not read (`<SECTION>`, `<section id=1>`) may be
    removed or rewritten as the exact tag; it may not be added.
  - The body text stays. Validate and apply build the XML before and after your fixes and compare,
    word by word, the text outside article and section titles and outside page markers, without
    spaces. Every deleted, replaced or inserted character counts, and a gain never makes up for a
    loss. The limits are {{MAX_PAGE_LOSS}} characters around one page (the page and its two
    neighbors) and {{MAX_AGREEMENT_LOSS}} in the whole agreement, counting every earlier
    xml-repair apply of the agreement. Body text that a label fix moves out of the body (or into
    it) counts in full.
  - No new `<page>` marker holds more than {{MAX_MARKER}} characters of text, and an XML you
    hand-accept holds no such marker.
  - The current pages build an XML that parses (otherwise the change cannot be measured).
  - A label fix moves a page out of body only when that page has no `<section>` or `<article>` tag
    and at most {{MAX_WORDS}} words. Its text also counts against the body text limit above, so
    in practice a page of more than about 100 words needs the second review.
- The second review: for each repair over a limit, `validate` writes the request
  `second/<uuid>.md` with the reasons and the page texts before and after your fixes. A second
  reviewer, an agent that did not write the repair, reads it and answers in `second/<uuid>.json`
  (the request gives the format). The approval holds only for the exact output file and request
  it names, so a change to `out/<uuid>.json` needs a new review. Never write the second review of your own
  repair. Until it is approved, apply skips the agreement as "needs a second review".
- A page you relabel to body gets no tags: the tagging model does not run on it again. If it holds a
  heading, add the `<article>` or `<section>` tag yourself with a text fix on that page (quote its
  `text_if_relabeled`).
- `hand_accept` is applied only when the accepted XML yields sections; with fixes, the fixed pages
  must also build an XML that parses.
- Only `high` confidence is applied. Use `medium` or `low` to send a case back to a person.
- Test a fix before you write it: `simulate_fix(conn, schema, uuid, fixes)` in
  `etl.agent.review.xml_repair` returns the violations of the rebuilt XML (with any change to the body
  text) and the fixes that did not apply. A `fix` is applied only when both are empty, apart from
  lines that start with "needs a second review": those wait for the second reviewer.
- Work one agreement at a time and write its file before you start the next.
- Check your files with `python -m etl.agent review xml-repair validate --dir <this folder>`.

## The owner's rulings
0. (2026-12-14) Agents settle edge cases themselves: fix an agreement that falls outside what
   the parser handles and get it accepted, with a second reviewer for a large repair. Do not send
   a curable case to the owner.
1. Fix the source when a small, isolated fix corrects it. Never loosen a rule or argue a failure
   away. Small fixes are: a wrong or missing heading tag (a page number, a cross-reference such as
   "Subject to Section 2.2" or a sentence fragment tagged as a heading; a real heading left
   untagged); a wrong page label (body text on a page labeled sig or back_matter, an exhibit
   labeled body); one or two heading numbers for a clear misprint (9.6 inside Article 8, two 4.5 in
   a row); Word field-code junk or separator dashes inside a heading tag.
2. Not fine: renumbering a whole article or document, or adding many numbers the filing does not
   print. A number the filing itself skips (no 4.09) stays as printed.
3. Odd but consistent numbering (duplicates, restarts, IV-A, 3A to 3D, lettered articles, "5A"
   before "5"): tag every real heading exactly as printed and hand-accept. When the tags are already
   right, choose `hand_accept` with no fixes. When tags must change first, choose `hand_accept` with
   the fixes: they are written, the agreement is rebuilt, and a second xml-repair round (a new
   review folder, no approver needed) hand-accepts the new XML.
4. Unnumbered headings: hand-accept only when the filing prints no heading numbers anywhere by
   design. If the table of contents or the cross-references show that one or a few numbers were
   dropped, add them from the table of contents. If all or most were dropped, leave it invalid.
5. Garbled numbering stays invalid: numbers garbled throughout and contradicting the agreement's
   own table of contents and cross-references. Do not serve it as printed and do not renumber it.
6. Incurable cases stay invalid: text missing from the filing, image-only pages, or an order that
   cannot be recovered. Name the specific missing or garbled text in the explanation.
7. Never invent sections. An article that prints no sections (for example Definitions) is served as
   article-level text. Splitting out a heading the filing really prints, even unnumbered, is fine.
8. Core content matters: the body prose and its articles and sections. Printed ids, page numbers
   and page labels matter only where they damage the body or the sections.
9. Passing the rules is not proof of a correct structure. Before you choose `fix`, check that the
   rebuilt XML has no untagged article heading (it folds the whole article into the previous
   section), that a sig page does not hold the last body sections before "IN WITNESS", and that no
   mid-sentence cross-reference became a section.
"""


def brief_text() -> str:
    """The brief with the fix limits filled in."""
    values = {
        "{{MAX_TEXT}}": MAX_TEXT_FIX_UNTAGGED_CHANGE,
        "{{MAX_PAGE}}": MAX_PAGE_UNTAGGED_CHANGE,
        "{{MAX_WORDS}}": MAX_WORDS_RELABELED_OUT_OF_BODY,
        "{{MAX_AGREEMENT_TEXT}}": MAX_AGREEMENT_UNTAGGED_CHANGE,
        "{{MAX_PAGE_LOSS}}": MAX_PAGE_BODY_TEXT_CHANGE,
        "{{MAX_AGREEMENT_LOSS}}": MAX_AGREEMENT_BODY_TEXT_CHANGE,
        "{{MAX_TITLE}}": MAX_HEADING_TITLE_CHARS,
        "{{MAX_MARKER}}": MAX_PAGE_MARKER_TEXT_CHARS,
    }
    brief = BRIEF
    for placeholder, value in values.items():
        brief = brief.replace(placeholder, f"{value:,}")
    return brief


def _latest_invalid_xml(conn: Connection, schema: str) -> list[str]:
    """Every agreement whose latest XML is invalid."""
    rows = conn.execute(
        text(
            f"""
            SELECT agreement_uuid
            FROM {schema}.xml
            WHERE latest = 1
              AND status = 'invalid'
            """
        )
    ).fetchall()
    return sorted({str(row[0]).lower() for row in rows})


def hand_set_invalid(conn: Connection, schema: str, agreement_uuids: Sequence[str] | None) -> dict[str, str | None]:
    """Agreement uuid -> reason code, for agreements with any XML version a person set invalid.

    A person sets `status = 'invalid'` with `status_source = 'manual'` to hold
    an agreement back on purpose (superseded versions, duplicates, side
    agreements). Any version counts: a held agreement may have been rebuilt
    since, and its newer XML failed the rules only by chance.
    """
    query = f"""
        SELECT agreement_uuid, status_reason_code
        FROM {schema}.xml
        WHERE status = 'invalid'
          AND status_source = 'manual'
          {{scope}}
        ORDER BY agreement_uuid, version
    """
    rows: list[Any] = []
    if agreement_uuids is None:
        rows = list(conn.execute(text(query.format(scope=""))).fetchall())
    else:
        statement = text(query.format(scope="AND agreement_uuid IN :auuids")).bindparams(
            bindparam("auuids", expanding=True)
        )
        uuids = sorted({u.lower() for u in agreement_uuids})
        for start in range(0, len(uuids), 1000):
            rows += conn.execute(statement, {"auuids": tuple(uuids[start : start + 1000])}).fetchall()
    held: dict[str, str | None] = {}
    for row in rows:
        _ = held.setdefault(str(row[0]).lower(), None if row[1] is None else str(row[1]))
    return held


def held_by_hand_reason(reason_code: str | None) -> str:
    """Why the contract never takes an agreement that a person held back. A hand-accept would serve it."""
    return (
        f"an XML version of this agreement was set invalid by hand (reason {reason_code}): the agreement is "
        + "held back on purpose, not for a structure failure"
    )


def _skip_reason(state: AgreementState, *, reopen: bool = False) -> str | None:
    """Why the contract does not take an agreement, or None when it does. `reopen` also takes a verified XML."""
    if (reason := not_in_pipeline_reason(state)) is not None:
        return reason
    position = position_of(state)
    if position == GATE_POSITION:
        return None
    if position in ("processed", "waiting:sections"):
        return None if reopen else "latest XML is verified: nothing to repair"
    if position == "waiting:xml_verify":
        return "latest XML is built and waits for xml_verify"
    if position == "waiting:xml_build":
        if state.has_latest_xml and state.has_stale_body_tags:
            return "body tags changed after the latest XML was built: run xml_build and xml_verify first"
        return "no XML yet: run xml_build first"
    return f"not at the invalid-XML gate (position {position})"


@dataclass
class _Plan:
    """What apply would write for one judgment, read from the database."""

    xml_version: int
    pages: list[dict[str, Any]]
    fixed: list[dict[str, Any]]
    # characters of body text the fixes change (0 for a plain hand-accept)
    body_text_change: int = 0
    # True when the build before the fixes did not parse: the change could not be measured
    unmeasured: bool = False
    # the approved second review and the reasons it lifted; None when none was needed
    second_review: dict[str, Any] | None = None


def _guarded(conn: Connection, sql: str, params: dict[str, Any]) -> None:
    """Run an UPDATE whose WHERE holds the old value; refuse the agreement unless exactly one row matched.

    The guard keeps a change made after the pages were read from being
    overwritten, and keeps the logged before value true. `SkipApply` rolls back
    the agreement's transaction, the log rows included.
    """
    if conn.execute(text(sql), params).rowcount != 1:
        raise SkipApply(f"page {params['page_uuid']} changed during apply: prepare this agreement again")


def _scan_lines(agreement_uuid: str, xml_text: str, pages: Sequence[dict[str, Any]]) -> list[str]:
    """What the scans report for the latest XML, one line per finding."""
    rows = [
        PageRow(str(p["page_uuid"]), int(p["page_order"]), str(p["source_page_type"]), str(p["tagged_output"] or ""))
        for p in pages
        if p["source_page_type"] in ("body", "sig")
    ]
    doc = AgreementDoc.from_xml(agreement_uuid, xml_text, rows)
    return [
        f"- {finding['scan']}: {finding['detail']}"
        + (f" ({finding['page_uuid']})" if finding["page_uuid"] else "")
        + (f" Line: {finding['line']!r}" if finding["line"] else "")
        for scan in SCANS.values()
        for finding in scan.run(doc)
    ]


def _has_fixes(judgment: dict[str, Any]) -> bool:
    return bool(judgment["label_fixes"] or judgment["text_fixes"])


class XmlRepairContract(Contract):
    name = "xml-repair"
    summary = (
        "Fix the labels or tags of an agreement whose XML failed the hard rules, or hand-accept it; "
        + "with --reopen, fix a verified XML that a scan reported."
    )
    gate = "invalid_xml"
    next_steps = ("sections", "xml_build", "xml_verify", "sections")
    has_billed_provider = False
    supports_reopen = True

    def backlog(self, conn: Connection, schema: str) -> list[str]:
        """Agreements at the invalid-XML gate that no person held back."""
        held = hand_set_invalid(conn, schema, None)
        candidates = [u for u in _latest_invalid_xml(conn, schema) if u not in held]
        if not candidates:
            return []
        states = fetch_states(conn, schema, candidates)
        return sorted(u for u, state in states.items() if _skip_reason(state) is None)

    def eligible(self, conn: Connection, schema: str, agreement_uuids: Sequence[str] | None) -> dict[str, str]:
        uuids = self.backlog(conn, schema) if agreement_uuids is None else sorted(set(agreement_uuids))
        return self._skipped(conn, schema, uuids, reopen=False)

    def eligible_reopen(self, conn: Connection, schema: str, agreement_uuids: Sequence[str]) -> dict[str, str]:
        """`eligible`, but a verified XML is taken too."""
        return self._skipped(conn, schema, sorted(set(agreement_uuids)), reopen=True)

    @staticmethod
    def _skipped(conn: Connection, schema: str, uuids: Sequence[str], *, reopen: bool) -> dict[str, str]:
        if not uuids:
            return {}
        states = fetch_states(conn, schema, uuids)
        held = hand_set_invalid(conn, schema, uuids)
        skipped: dict[str, str] = {}
        for u in uuids:
            state = states.get(u.lower()) or AgreementState(agreement_uuid=u)
            reason = _skip_reason(state, reopen=reopen)
            if reason is None and u.lower() in held:
                reason = held_by_hand_reason(held[u.lower()])
            if reason is not None:
                skipped[u] = reason
        return skipped

    def prepare(
        self, runtime: Runtime, conn: Connection, agreement_uuids: list[str], rdir: ReviewDir, emit: Printer
    ) -> dict[str, Any]:
        schema = runtime.db.database
        _ = rdir.brief_path.write_text(brief_text())
        items: dict[str, Any] = {}
        total = len(agreement_uuids)
        emit(f"PROGRESS review_{self.name}_prepare 0/{total}")
        for index, agreement_uuid in enumerate(agreement_uuids, start=1):
            case, pages_json, build, item = self._case(conn, schema, agreement_uuid)
            _ = rdir.input_path(agreement_uuid).write_text(case)
            write_json(rdir.input_path(agreement_uuid, ".pages.json"), pages_json)
            write_json(rdir.input_path(agreement_uuid, BUILD_INPUT_SUFFIX), build)
            items[agreement_uuid] = item
            emit(f"PROGRESS review_{self.name}_prepare {index}/{total}")
        return {"items": items}

    def _case(
        self, conn: Connection, schema: str, agreement_uuid: str
    ) -> tuple[str, dict[str, Any], list[dict[str, Any]], dict[str, Any]]:
        """The case file text, the pages file, the build input file and the manifest item of one agreement."""
        deal = conn.execute(
            text(
                f"""
                SELECT target, acquirer, filing_date, announce_date, url, status
                FROM {schema}.agreements
                WHERE agreement_uuid = :agreement_uuid
                """
            ),
            {"agreement_uuid": agreement_uuid},
        ).mappings().first()
        xml_row = conn.execute(
            text(
                f"""
                SELECT version, status, status_source, status_reason_code, ai_repair_attempted, created_date, xml
                FROM {schema}.xml
                WHERE agreement_uuid = :agreement_uuid
                  AND latest = 1
                """
            ),
            {"agreement_uuid": agreement_uuid},
        ).mappings().first()
        if deal is None or xml_row is None:
            raise ValueError(f"{agreement_uuid}: no agreement row or no latest XML")
        version = int(xml_row["version"])
        reasons = conn.execute(
            text(
                f"""
                SELECT reason_code, reason_detail, page_uuid
                FROM {schema}.xml_status_reasons
                WHERE agreement_uuid = :agreement_uuid
                  AND xml_version = :version
                ORDER BY id
                """
            ),
            {"agreement_uuid": agreement_uuid, "version": version},
        ).mappings().fetchall()
        pages = load_pages(conn, schema, agreement_uuid)
        order_of = {str(p["page_uuid"]): p["page_order"] for p in pages}

        lines = [
            f"# {agreement_uuid}",
            f"{deal['target']} / {deal['acquirer']} | filed {deal['filing_date']} | announced "
            + f"{deal['announce_date']} | agreement status {deal['status']}",
            f"source: {deal['url']}",
            "",
            f"latest XML: version {version} | status {xml_row['status']} | status_source "
            + f"{xml_row['status_source']} | reason {xml_row['status_reason_code']} | model repair attempted "
            + f"{bool(xml_row['ai_repair_attempted'])} | built {xml_row['created_date']}",
        ]
        for r in reasons:
            where = f" ({_page_ref(str(r['page_uuid']), order_of)})" if r["page_uuid"] else ""
            lines.append(f"- stored reason {r['reason_code']}: {r['reason_detail']}{where}")
        if xml_row["status"] == "verified":
            found = _scan_lines(agreement_uuid, str(xml_row["xml"]), pages)
            lines.append("")
            lines.append("REOPENED: this XML is verified and served, but a defect was reported.")
            lines.append("scan findings on this XML:" + ("" if found else " none (look for the defect in the pages)"))
            lines += found
        _, violations = simulate(pages)
        lines.append("")
        lines.append("fresh simulated build violations:" + ("" if violations else " none (a rebuild would verify)"))
        lines += [f"- {v}" for v in violations]
        lines.append("")
        lines.append(
            "labels: body / front_matter / toc / sig / back_matter. Body text is NER-tagged; "
            + "<article> and <section> tags drive the XML. Full page texts are in the .pages.json file."
        )
        pages_json: dict[str, Any] = {}
        for p in pages:
            body = p["source_page_type"] == "body"
            gold = f" gold={p['gold_label']}" if p["gold_label"] else ""
            untagged = " | UNTAGGED" if body and not p["has_tags"] else ""
            lines.append("")
            lines.append(
                f"===== page {p['page_order']} | {p['page_uuid']} | label={p['source_page_type']} "
                + f"(model={p['model_label']}{gold}){untagged} ====="
            )
            page_text = str(p["tagged_output"] or "")
            if body or len(page_text) <= NON_BODY_PREVIEW_CHARS:
                lines.append(page_text)
            else:
                lines.append(page_text[:NON_BODY_PREVIEW_CHARS] + " [...]")
            pages_json[str(p["page_uuid"])] = {
                "order": p["page_order"],
                "label": p["source_page_type"],
                "text": page_text,
                "text_if_relabeled": str((p["processed_page_content"] if body else p["body_text"]) or ""),
            }
        item = {
            "xml_version": version,
            "xml_status": xml_row["status"],
            "status_source": xml_row["status_source"],
            "simulated_violations": len(violations),
            "pages": [
                {"page_uuid": str(p["page_uuid"]), "page_order": p["page_order"], "label": p["source_page_type"]}
                for p in pages
            ],
        }
        return "\n".join(lines) + "\n", pages_json, build_input(pages), item

    def validate_one(self, agreement_uuid: str, output: Any, manifest: dict[str, Any]) -> tuple[Any, list[str]]:
        if not isinstance(output, dict):
            raise problems(["the file must hold one JSON object"])
        output = cast("dict[str, Any]", output)
        item = manifest["items"][agreement_uuid]
        labels = {str(p["page_uuid"]): str(p["label"]) for p in item["pages"]}
        errors: list[str] = []
        notes: list[str] = []
        if extra := sorted(set(output) - OUTPUT_KEYS):
            errors.append(f"unknown keys: {', '.join(extra)}")
        action = output.get("action")
        if action not in ACTIONS:
            errors.append(f"action must be one of {', '.join(ACTIONS)}, not {action!r}")
        confidence = output.get("confidence")
        if confidence not in CONFIDENCES:
            errors.append(f"confidence must be one of {', '.join(CONFIDENCES)}, not {confidence!r}")
        category = output.get("category")
        if not isinstance(category, str) or not category.strip():
            errors.append("category must be a non-empty string")
        explanation = output.get("explanation", "")
        if not isinstance(explanation, str):
            errors.append("explanation must be a string")
            explanation = ""
        elif action in ("hand_accept", "leave") and not explanation.strip():
            errors.append(f"{action} needs an explanation")

        label_fixes: list[dict[str, str]] = []
        raw_labels: Any = output.get("label_fixes", [])
        if not isinstance(raw_labels, list):
            errors.append("label_fixes must be a list")
            raw_labels = []
        raw_labels = cast("list[Any]", raw_labels)
        seen: set[str] = set()
        for n, fix in enumerate(raw_labels, start=1):
            where = f"label_fixes[{n}]"
            label_keys: frozenset[Any] = frozenset(cast("dict[Any, Any]", fix)) if isinstance(fix, dict) else frozenset()
            if label_keys != LABEL_FIX_KEYS:
                errors.append(f"{where}: must be an object with exactly the keys page_uuid and label")
                continue
            page_uuid, label = cast("tuple[Any, Any]", (fix["page_uuid"], fix["label"]))
            if not isinstance(page_uuid, str) or page_uuid not in labels:
                errors.append(f"{where}: unknown page {page_uuid!r}")
                continue
            if label not in LABELS:
                errors.append(f"{where}: label must be one of {', '.join(LABELS)}, not {label!r}")
                continue
            if page_uuid in seen:
                errors.append(f"{where}: page {page_uuid} has more than one label fix")
                continue
            seen.add(page_uuid)
            if labels[page_uuid] == label:
                notes.append(f"{where}: page {page_uuid} already has the label {label}")
            label_fixes.append({"page_uuid": page_uuid, "label": str(label)})

        text_fixes: list[dict[str, str]] = []
        raw_texts: Any = output.get("text_fixes", [])
        if not isinstance(raw_texts, list):
            errors.append("text_fixes must be a list")
            raw_texts = []
        raw_texts = cast("list[Any]", raw_texts)
        for n, fix in enumerate(raw_texts, start=1):
            where = f"text_fixes[{n}]"
            text_keys: frozenset[Any] = frozenset(cast("dict[Any, Any]", fix)) if isinstance(fix, dict) else frozenset()
            if text_keys != TEXT_FIX_KEYS:
                errors.append(f"{where}: must be an object with exactly the keys page_uuid, old and new")
                continue
            page_uuid, old, new = cast("tuple[Any, Any, Any]", (fix["page_uuid"], fix["old"], fix["new"]))
            if not isinstance(page_uuid, str) or page_uuid not in labels:
                errors.append(f"{where}: unknown page {page_uuid!r}")
                continue
            if not isinstance(old, str) or not isinstance(new, str):
                errors.append(f"{where}: old and new must be strings")
                continue
            if not old:
                errors.append(f"{where}: old must not be empty")
                continue
            if old == new:
                errors.append(f"{where}: old and new are the same")
                continue
            if (why := text_fix_problem(old, new)) is not None:
                errors.append(f"{where}: {why}")
                continue
            text_fixes.append({"page_uuid": page_uuid, "old": old, "new": new})

        if action == "fix" and not label_fixes and not text_fixes:
            errors.append("fix needs at least one label fix or text fix")
        if action == "leave" and (label_fixes or text_fixes):
            errors.append("leave takes no fixes")
        if action == "hand_accept" and item.get("xml_status") == "verified":
            errors.append(
                "this XML is verified already: choose fix when the defect is real and the fixed pages pass the hard "
                + "rules, else leave (name a real defect in the explanation)"
            )
        if errors:
            raise problems(errors)
        judgment = {
            "action": action,
            "confidence": confidence,
            "category": str(category).strip(),
            "explanation": explanation.strip(),
            "label_fixes": label_fixes,
            "text_fixes": text_fixes,
        }
        notes += [f"needs a second review: {reason}" for reason in text_fix_review_reasons(text_fixes)]
        return judgment, notes

    def validate_inputs(self, agreement_uuid: str, judgment: Any, rdir: ReviewDir, manifest: dict[str, Any]) -> list[str]:
        """Build the XML from `in/<uuid>.build.json` before and after the fixes, and read the second review.

        A fix that does not apply, or that damages the body text in a way no
        review may allow, is a problem. A fix over a limit needs a second
        review: this writes the request `second/<uuid>.md` and reads the answer
        `second/<uuid>.json` into the judgment, for apply. Apply checks the same
        against the database. A folder without the build file (made before it
        existed) gets no build check here.
        """
        _ = manifest
        digest = hashlib.sha256(rdir.output_path(agreement_uuid).read_bytes()).hexdigest()
        reasons = text_fix_review_reasons(judgment["text_fixes"])
        diff: list[str] = []
        headings: list[str] = []
        path = rdir.input_path(agreement_uuid, BUILD_INPUT_SUFFIX)
        if _has_fixes(judgment) and path.is_file():
            pages = read_build_input(path)
            trial = try_fixes(pages, judgment)
            if trial.found or trial.body_text_problems:
                # A rejected repair has no request: one from an earlier version no longer holds.
                second_request_path(rdir, agreement_uuid).unlink(missing_ok=True)
            if trial.found:
                return ["fixes do not apply: " + "; ".join(trial.found[:MAX_REASONS_SHOWN])]
            if trial.body_text_problems:
                return trial.body_text_problems
            reasons += relabel_reasons(pages, judgment) + trial.review_reasons
            diff = fix_diff(pages, trial.fixed)
            headings = heading_diff(trial.before_xml, trial.xml_text)
        request = second_request_path(rdir, agreement_uuid)
        request_digest = NO_REQUEST
        if reasons:
            request_text = second_request_text(agreement_uuid, digest, judgment, reasons, diff, headings)
            request.parent.mkdir(parents=True, exist_ok=True)
            _ = request.write_text(request_text)
            request_digest = hashlib.sha256(request_text.encode()).hexdigest()
        else:
            # A request from an earlier, larger version of the repair no longer holds.
            request.unlink(missing_ok=True)
        review, state, found = read_second_review(second_review_path(rdir, agreement_uuid), digest, request_digest)
        if found:
            return found
        judgment["judgment_sha256"] = digest
        judgment["second_review"] = review
        judgment["second_review_state"] = state
        # What the request showed the reviewer, for apply to compare with the database.
        judgment["second_request_reasons"] = reasons
        return []

    def input_notes(self, agreement_uuid: str, judgment: Any) -> list[str]:
        """Say in the validate result that a repair waits for its second review."""
        if not judgment.get("second_request_reasons") or judgment.get("second_review") is not None:
            return []
        state = judgment.get("second_review_state") or ""
        return [f"needs a second review: read {SECOND_DIR}/{agreement_uuid}.md ({state})"]

    @staticmethod
    def _second_review(
        agreement_uuid: str,
        judgment: Any,
        shown: Sequence[str],
        database_only: Sequence[str] = (),
        *,
        request_text: str | None = None,
    ) -> dict[str, Any] | None:
        """The approved second review when the reasons need one. Raises `SkipApply` when it is missing.

        `shown` are the reasons the request must have shown the reviewer:
        apply finds them again from the database, and any that the request did
        not list means the database differs from what the reviewer saw.
        `database_only` are reasons no request can show (an earlier apply).
        `request_text` is the request built again from the database rows: the
        approval counts only when it names exactly that text, so the reviewer
        saw the page texts that apply writes, not a folder file someone edited.
        """
        reasons = [*shown, *database_only]
        if not reasons:
            return None
        review = judgment.get("second_review")
        if review is None:
            state = judgment.get("second_review_state") or f"write {SECOND_DIR}/{agreement_uuid}.json"
            digest = judgment.get("judgment_sha256") or "the SHA-256 of the output file"
            raise SkipApply(
                f"needs a second review ({state}; keys approve, judgment_sha256 = {digest}, request_sha256 = the "
                + f"SHA-256 of the request {SECOND_DIR}/{agreement_uuid}.md that validate writes, or \"{NO_REQUEST}\" "
                + "when only the database shows the reason and there is no request, reviewer, explanation): "
                + "; ".join(reasons[:MAX_REASONS_SHOWN])
            )
        seen = set(judgment.get("second_request_reasons") or ())
        if unseen := [reason for reason in shown if reason not in seen]:
            raise SkipApply(
                "the database shows a change that the second reviewer's request did not show; prepare this "
                + "agreement again: "
                + "; ".join(unseen[:MAX_REASONS_SHOWN])
            )
        if shown and (
            request_text is None
            or hashlib.sha256(request_text.encode()).hexdigest() != review.get("request_sha256")
        ):
            raise SkipApply(
                "the request the second reviewer approved does not show the page texts the database holds (the "
                + "files in in/ differ from the database); "
                + "prepare this agreement again"
            )
        return {**review, "reasons": reasons}

    def _plan(self, conn: Connection, schema: str, agreement_uuid: str, judgment: Any, manifest: dict[str, Any]) -> _Plan:
        """Check a judgment against the database. Raises `SkipApply` when apply must not write."""
        action = judgment["action"]
        if action == "leave":
            raise SkipApply(f"leave: {judgment['explanation']}")
        if judgment["confidence"] != "high":
            raise SkipApply(f"needs review: {action} at {judgment['confidence']} confidence")
        item = manifest["items"][agreement_uuid]
        reviewed = int(item["xml_version"])
        state = fetch_states(conn, schema, [agreement_uuid]).get(agreement_uuid.lower())
        if state is None or not state.has_latest_xml or state.latest_xml_version != reviewed:
            current = None if state is None else state.latest_xml_version
            raise SkipApply(
                f"latest XML is version {current}, the review saw version {reviewed}: prepare this agreement again"
            )
        if manifest.get("reopen") and item.get("xml_status") == "verified" and action == "fix":
            if state.latest_xml_status != "verified":
                raise SkipApply(
                    f"latest XML is no longer verified (status {state.latest_xml_status!r}): prepare this agreement again"
                )
        elif state.latest_xml_status != "invalid":
            raise SkipApply(f"latest XML is no longer invalid (status {state.latest_xml_status!r}): nothing to repair")
        held = hand_set_invalid(conn, schema, [agreement_uuid])
        if agreement_uuid.lower() in held:
            raise SkipApply(held_by_hand_reason(held[agreement_uuid.lower()]))
        if state.has_stale_body_tags:
            raise SkipApply(
                "body tags changed after the latest XML was built: run xml_build and xml_verify, then prepare again"
            )
        if not _has_fixes(judgment):
            stored = conn.execute(
                text(
                    f"""
                    SELECT xml
                    FROM {schema}.xml
                    WHERE agreement_uuid = :agreement_uuid
                      AND version = :version
                    """
                ),
                {"agreement_uuid": agreement_uuid, "version": reviewed},
            ).scalar()
            if section_count(str(stored or "")) == 0:
                raise SkipApply(NO_SECTIONS_REASON)
            measured = body_text(str(stored))
            if measured is not None and measured.long_titles:
                raise SkipApply("the XML to accept has body text in its titles: " + long_title_problem(measured.long_titles))
            if measured is not None and measured.marker_titles:
                raise SkipApply("the XML to accept has a page marker in a title: " + marker_title_problem(measured.marker_titles))
            reasons = (
                ["the XML to accept hides text: " + long_marker_problem(measured.long_markers)]
                if measured is not None and measured.long_markers
                else []
            )
            return _Plan(
                xml_version=reviewed, pages=[], fixed=[],
                second_review=self._second_review(agreement_uuid, judgment, [], reasons),
            )
        pages = load_pages(conn, schema, agreement_uuid)
        reviewed_labels = {str(p["page_uuid"]): p["label"] for p in item["pages"]}
        current_labels = {str(p["page_uuid"]): p["source_page_type"] for p in pages}
        if current_labels != reviewed_labels:
            raise SkipApply("the pages or their labels changed since prepare: prepare this agreement again")
        for n, fix in enumerate(judgment["text_fixes"], start=1):
            if (why := text_fix_problem(fix["old"], fix["new"])) is not None:
                raise SkipApply(f"text_fixes[{n}]: {why}")
        earlier_total, earlier_reasons = self._earlier_body_text_change(conn, schema, agreement_uuid)
        trial = try_fixes(pages, judgment, earlier_total=earlier_total)
        fixed, found, xml_text, violations = trial.fixed, trial.found, trial.xml_text, trial.violations
        if found:
            raise SkipApply("fixes do not apply: " + "; ".join(found[:MAX_REASONS_SHOWN]))
        if trial.body_text_problems:
            raise SkipApply("the fixes damage the body text: " + "; ".join(trial.body_text_problems))
        if action == "fix":
            if violations:
                raise SkipApply(
                    "simulated rebuild still fails the hard rules: " + "; ".join(violations[:MAX_REASONS_SHOWN])
                )
        else:
            if xml_text is None or any(v.startswith(PARSE_FAILURE) for v in violations):
                raise SkipApply(
                    "the fixed pages do not build an XML that parses: " + "; ".join(violations[:MAX_REASONS_SHOWN])
                )
            if section_count(xml_text) == 0:
                raise SkipApply(NO_SECTIONS_REASON)
        own = [*text_fix_review_reasons(judgment["text_fixes"]), *relabel_reasons(pages, judgment)]
        # The reasons of this round alone must be the ones the request showed. A reason that only
        # the earlier applies bring (the agreement limit) is one no request can show.
        shown = [*own, *trial.round_reasons]
        later = [reason for reason in trial.review_reasons if reason not in trial.round_reasons]
        # The request as `validate` writes it, built here from the database rows.
        request_text = (
            second_request_text(
                agreement_uuid,
                str(judgment.get("judgment_sha256") or ""),
                judgment,
                shown,
                fix_diff(pages, trial.fixed),
                heading_diff(trial.before_xml, trial.xml_text),
            )
            if shown
            else None
        )
        return _Plan(
            xml_version=reviewed, pages=pages, fixed=fixed, body_text_change=trial.body_text_change,
            unmeasured=trial.unmeasured,
            second_review=self._second_review(
                agreement_uuid, judgment, shown, [*later, *earlier_reasons], request_text=request_text
            ),
        )

    def _earlier_body_text_change(self, conn: Connection, schema: str, agreement_uuid: str) -> tuple[int, list[str]]:
        """The body text earlier applies of this contract changed in the agreement, from `agent_review_log`.

        Returns (characters, reasons for a second review). Each apply that
        writes fixes also writes one `body_text_change` log row with the
        characters it changed, in the same transaction. An earlier apply (one
        run tag and folder) with fix rows but no such row cannot be counted:
        the new fixes need a second review. Without the log table nothing was
        applied.
        """
        exists = conn.execute(
            text(
                """
                SELECT COUNT(*)
                FROM information_schema.tables
                WHERE table_schema = :schema
                  AND table_name = :table_name
                """
            ),
            {"schema": schema, "table_name": REVIEW_LOG_TABLE},
        ).scalar()
        if not exists:
            return 0, []
        rows = conn.execute(
            text(
                f"""
                SELECT run_tag, source_dir, action, after_json
                FROM {schema}.{REVIEW_LOG_TABLE}
                WHERE agreement_uuid = :agreement_uuid
                  AND contract = :contract
                  AND action IN :actions
                ORDER BY id
                """
            ).bindparams(bindparam("actions", expanding=True)),
            {
                "agreement_uuid": agreement_uuid,
                "contract": self.name,
                "actions": [*FIX_LOG_ACTIONS, BODY_TEXT_LOG_ACTION],
            },
        ).fetchall()
        measured: dict[tuple[str, str], int] = {}
        fixed_rounds: set[tuple[str, str]] = set()
        # applies whose change could not be measured (the build before them did not parse)
        blind: set[tuple[str, str]] = set()
        for run_tag, source_dir, action, after_json in rows:
            key = (str(run_tag), str(source_dir))
            if action == BODY_TEXT_LOG_ACTION:
                after = cast("dict[str, Any]", json.loads(str(after_json or "{}")))
                measured[key] = measured.get(key, 0) + int(after.get("changed_chars", 0))
                if after.get("unmeasured"):
                    blind.add(key)
            else:
                fixed_rounds.add(key)
        reasons: list[str] = []
        if unmeasured := sorted(fixed_rounds - set(measured)):
            reasons.append(
                f"an earlier xml-repair apply (run {unmeasured[0][0]}) wrote fixes to this agreement "
                + "without a record of the body text it changed, so the agreement limit cannot be checked"
            )
        if blind:
            reasons.append(
                f"an earlier xml-repair apply (run {sorted(blind)[0][0]}) changed this agreement by an amount that "
                + "could not be measured, so the agreement limit cannot be checked"
            )
        return sum(measured.values()), reasons

    def check_one(
        self, runtime: Runtime, conn: Connection, agreement_uuid: str, judgment: Any, manifest: dict[str, Any]
    ) -> str:
        plan = self._plan(conn, runtime.db.database, agreement_uuid, judgment, manifest)
        counts = f"{len(judgment['label_fixes'])} label and {len(judgment['text_fixes'])} text fixes"
        if judgment["action"] == "fix":
            return f"would write {counts}; the simulated rebuild passes the hard rules"
        if _has_fixes(judgment):
            return f"would write {counts}, then the agreement needs a rebuild and a second xml-repair round to accept it"
        return f"would accept XML version {plan.xml_version} as verified (status_source manual)"

    def apply_one(
        self,
        runtime: Runtime,
        conn: Connection,
        agreement_uuid: str,
        judgment: Any,
        manifest: dict[str, Any],
        log: ReviewLog,
    ) -> str:
        schema = runtime.db.database
        plan = self._plan(conn, schema, agreement_uuid, judgment, manifest)
        if plan.second_review is not None:
            # The record of who approved a repair over the limits, and why it needed them.
            log.record(
                agreement_uuid=agreement_uuid,
                target_table="xml",
                target_key=f"{agreement_uuid}:{plan.xml_version}",
                action=SECOND_REVIEW_LOG_ACTION,
                before=None,
                after=plan.second_review,
            )
        if judgment["action"] == "hand_accept" and not _has_fixes(judgment):
            self._accept(conn, schema, agreement_uuid, plan.xml_version, log)
            return (
                f"accepted XML version {plan.xml_version}; run sections (before any xml_build, which would "
                + "rebuild an accepted XML that has no sections)"
            )
        rows = self._write_fixes(conn, schema, agreement_uuid, plan, judgment, log)
        if judgment["action"] == "fix":
            return f"fixed ({rows} rows changed); run xml_build, xml_verify, sections"
        return (
            f"fixes written ({rows} rows changed) for a hand-accept; run xml_build and xml_verify, then prepare "
            + "a second xml-repair review folder and hand-accept the rebuilt XML there"
        )

    def _accept(self, conn: Connection, schema: str, agreement_uuid: str, version: int, log: ReviewLog) -> None:
        before = conn.execute(
            text(
                f"""
                SELECT status, status_source, status_reason_code, status_reason_detail
                FROM {schema}.xml
                WHERE agreement_uuid = :agreement_uuid
                  AND version = :version
                """
            ),
            {"agreement_uuid": agreement_uuid, "version": version},
        ).mappings().first()
        if before is None:
            raise SkipApply(f"XML version {version} is gone: prepare this agreement again")
        after = {"status": "verified", "status_source": "manual", "status_reason_code": None, "status_reason_detail": None}
        log.record(
            agreement_uuid=agreement_uuid,
            target_table="xml",
            target_key=f"{agreement_uuid}:{version}",
            action="hand_accept",
            before=dict(before),
            after=after,
        )
        result = conn.execute(
            text(
                f"""
                UPDATE {schema}.xml
                SET status = 'verified',
                    status_source = 'manual',
                    status_reason_code = NULL,
                    status_reason_detail = NULL
                WHERE agreement_uuid = :agreement_uuid
                  AND version = :version
                  AND latest = 1
                  AND status = 'invalid'
                """
            ),
            {"agreement_uuid": agreement_uuid, "version": version},
        )
        if result.rowcount != 1:
            raise SkipApply(f"XML version {version} changed during apply: prepare this agreement again")

    def _write_fixes(
        self, conn: Connection, schema: str, agreement_uuid: str, plan: _Plan, judgment: Any, log: ReviewLog
    ) -> int:
        """Write the label and text fixes; mark the changed body tags newer than the XML. Returns rows changed."""
        now = conn.execute(text("SELECT UTC_TIMESTAMP()")).scalar()
        old = {str(p["page_uuid"]): p for p in plan.pages}
        new = {str(p["page_uuid"]): p for p in plan.fixed}
        rows = 0

        def record(target_table: str, page_uuid: str, action: str, before: Any, after: Any) -> None:
            nonlocal rows
            log.record(
                agreement_uuid=agreement_uuid,
                target_table=target_table,
                target_key=page_uuid,
                action=action,
                before=before,
                after=after,
            )
            rows += 1

        for fix in judgment["label_fixes"]:
            page_uuid, label = fix["page_uuid"], fix["label"]
            if old[page_uuid]["gold_label"] == label:
                continue
            record("pages", page_uuid, "gold_label", {"gold_label": old[page_uuid]["gold_label"]}, {"gold_label": label})
            _guarded(
                conn,
                f"""
                UPDATE {schema}.pages
                SET gold_label = :label
                WHERE page_uuid = :page_uuid
                  AND agreement_uuid = :agreement_uuid
                  AND gold_label <=> :before
                """,
                {"label": label, "page_uuid": page_uuid, "agreement_uuid": agreement_uuid,
                 "before": old[page_uuid]["gold_label"]},
            )

        text_fixed = {fix["page_uuid"] for fix in judgment["text_fixes"]}
        relabeled = {fix["page_uuid"] for fix in judgment["label_fixes"]}
        marked: set[str] = set()
        for page_uuid in sorted(text_fixed | relabeled, key=lambda u: (old[u]["page_order"], u)):
            before, after = old[page_uuid], new[page_uuid]
            if after["source_page_type"] != "body":
                if page_uuid in text_fixed:
                    record(
                        "pages", page_uuid, "text_fix",
                        {"processed_page_content": before["processed_page_content"]},
                        {"processed_page_content": after["tagged_output"]},
                    )
                    _guarded(
                        conn,
                        f"""
                        UPDATE {schema}.pages
                        SET processed_page_content = :page_text
                        WHERE page_uuid = :page_uuid
                          AND agreement_uuid = :agreement_uuid
                          AND processed_page_content <=> :before
                        """,
                        {"page_text": after["tagged_output"], "page_uuid": page_uuid,
                         "agreement_uuid": agreement_uuid, "before": before["processed_page_content"]},
                    )
                continue
            if not before["has_tags"]:
                values = {
                    "tagged_text": before["processed_page_content"],
                    "tagged_text_corrected": after["tagged_output"],
                    "created_date": now,
                    "updated_date": now,
                }
                record("tagged_outputs", page_uuid, "insert_tags", None, values)
                _ = conn.execute(
                    text(
                        f"""
                        INSERT INTO {schema}.tagged_outputs
                            (page_uuid, tagged_text, tagged_text_corrected, spans, tokens, created_date, updated_date)
                        VALUES
                            (:page_uuid, :tagged_text, :tagged_text_corrected, '[]', '[]', :now, :now)
                        """
                    ),
                    {
                        "page_uuid": page_uuid,
                        "tagged_text": values["tagged_text"],
                        "tagged_text_corrected": values["tagged_text_corrected"],
                        "now": now,
                    },
                )
            elif page_uuid in text_fixed:
                column = "tagged_text_gold" if before["has_gold_tags"] else "tagged_text_corrected"
                record(
                    "tagged_outputs", page_uuid, "text_fix",
                    {column: before[column], "updated_date": before["tags_updated_date"]},
                    {column: after["tagged_output"], "updated_date": now},
                )
                _guarded(
                    conn,
                    f"""
                    UPDATE {schema}.tagged_outputs
                    SET {column} = :page_text, updated_date = :now
                    WHERE page_uuid = :page_uuid
                      AND tagged_text_gold <=> :before_gold
                      AND tagged_text_corrected <=> :before_corrected
                      AND updated_date <=> :before_updated
                    """,
                    {"page_text": after["tagged_output"], "now": now, "page_uuid": page_uuid,
                     "before_gold": before["tagged_text_gold"], "before_corrected": before["tagged_text_corrected"],
                     "before_updated": before["tags_updated_date"]},
                )
            else:
                self._mark_stale(conn, schema, page_uuid, before["tags_updated_date"], now, record)
            marked.add(page_uuid)

        if not marked:
            first_body = next(
                (u for u in sorted(new, key=lambda u: (new[u]["page_order"], u))
                 if new[u]["source_page_type"] == "body" and old[u]["has_tags"]),
                None,
            )
            if first_body is None:
                raise SkipApply("after the fixes no body page has tags: nothing for xml_build to rebuild from")
            self._mark_stale(conn, schema, first_body, old[first_body]["tags_updated_date"], now, record)
        # What this apply changed in the body text, so a later apply counts it against the
        # agreement limit. It records a measure, not a changed row.
        log.record(
            agreement_uuid=agreement_uuid,
            target_table="xml",
            target_key=f"{agreement_uuid}:{plan.xml_version}",
            action=BODY_TEXT_LOG_ACTION,
            before=None,
            after={
                "changed_chars": plan.body_text_change,
                "xml_version": plan.xml_version,
                "unmeasured": plan.unmeasured,
            },
        )
        return rows

    def _mark_stale(self, conn: Connection, schema: str, page_uuid: str, before: Any, now: Any, record: Any) -> None:
        """Set one body tag row's updated_date after the latest XML, so the build queue takes the agreement."""
        record("tagged_outputs", page_uuid, "mark_stale", {"updated_date": before}, {"updated_date": now})
        _guarded(
            conn,
            f"UPDATE {schema}.tagged_outputs SET updated_date = :now "
            + "WHERE page_uuid = :page_uuid AND updated_date <=> :before",
            {"now": now, "page_uuid": page_uuid, "before": before},
        )


CONTRACT = XmlRepairContract()

__all__ = ["BRIEF", "CONTRACT", "XmlRepairContract", "apply_fixes", "load_pages", "page_sql", "simulate", "simulate_fix"]
