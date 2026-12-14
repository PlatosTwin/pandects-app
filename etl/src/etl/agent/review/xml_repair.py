"""Review contract `xml-repair`: settle an agreement whose latest XML failed the hard rules.

The judge reads every page of the agreement and the hard-rule violations of a
fresh simulated build. It then chooses one action: fix the source (page labels
or tag text) so that the rebuilt XML passes, hand-accept the XML as printed, or
leave it invalid.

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
        Fixes must keep the body text: the XML built after them may not lose
          more than the named limits of text outside heading titles, or hold
          an over-long heading title (`body_text_problems`). `validate` runs
          the same check on `in/<uuid>.build.json`.
        fix: the simulated rebuild must pass the hard rules. Label fixes set
          `pages.gold_label`. Text fixes go to the column the builder reads: a
          body page's `tagged_outputs.tagged_text_gold` when set, else its
          `tagged_text_corrected`; another page's `pages.processed_page_content`.
          An untagged page that becomes body gets a `tagged_outputs` row. The
          changed body tag rows get `updated_date = UTC_TIMESTAMP()`, so the
          scoped `xml_build` step takes the agreement.
        hand_accept: the latest XML becomes `status='verified'`,
          `status_source='manual'`, with the reason columns cleared. It is
          refused when a heading title of that XML is over-long. The
          `xml_status_reasons` rows stay as the record of why it failed, as for
          the earlier hand-accepts. With fixes, the fixes are written as for
          `fix`; the agreement is then rebuilt and accepted in a second review.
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

import json
import re
import xml.etree.ElementTree as ET
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, cast

from sqlalchemy import bindparam, text
from sqlalchemy.engine import Connection

from etl.agent.review.base import Contract, Printer, ReviewDir, ReviewLog, SkipApply, problems, write_json
from etl.agent.runtime import Runtime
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
# A text fix may change at most this many characters of the text with tags stripped:
# heading numbers and a few words. Adding or removing tags alone changes none.
MAX_TEXT_FIX_UNTAGGED_CHANGE = 80
# All text fixes of one page together. Without it, many small fixes could delete a paragraph.
MAX_PAGE_UNTAGGED_CHANGE = 160
# A label fix may move a body page out of body only when the page has no heading
# tag and at most this many words. Anything more removes served text: the owner decides.
MAX_WORDS_RELABELED_OUT_OF_BODY = 150
# The caps above count characters of the fix text, so a fix that only moves a tag
# counts 0. Yet a closing tag moved past a paragraph puts that paragraph in a heading
# title, and the hard rules do not see it. The limits below are measured on the XML
# built before and after the fixes. Body text is the served text outside article and
# section titles, counted without whitespace. A legit fix (a missing heading tag, a tag
# moved around a heading, a heading number) moves at most a heading into a title, and
# served headings stay under about 250 characters.
# Body text the fixes may take out around one page: the page and its two neighbors,
# because the builder moves a paragraph cut by a page break onto the earlier page.
MAX_PAGE_BODY_TEXT_LOSS = 300
# Body text the fixes may take out of the whole agreement: stops a loss spread thin.
MAX_AGREEMENT_BODY_TEXT_LOSS = 1000
# No served heading title was longer than 257 characters (local sections table,
# 2026-12-14, 1.2 million rows). A longer title holds body text.
MAX_HEADING_TITLE_CHARS = 300
BUILD_INPUT_SUFFIX = ".build.json"
PARSE_FAILURE = "xml_parse_failure"
NO_SECTIONS_REASON = (
    "the XML to accept yields no section rows: the build queue would rebuild an accepted XML "
    + "without sections as invalid"
)
_TAG_RE = re.compile(r"</?[A-Za-z][^<>]*>")
_HEADING_TAG_RE = re.compile(r"<(?:section|article)\b", re.IGNORECASE)
_HEADING_SPAN_RE = re.compile(r"<(section|article)\b[^<>]*>(.*?)</\1\s*>", re.IGNORECASE | re.DOTALL)


def strip_tags(value: str) -> str:
    return _TAG_RE.sub("", value)


def untagged_change(old: str, new: str) -> int:
    """How many characters of the untagged text a replacement changes (the longer side of the changed middle)."""
    a, b = strip_tags(old), strip_tags(new)
    prefix = 0
    limit = min(len(a), len(b))
    while prefix < limit and a[prefix] == b[prefix]:
        prefix += 1
    suffix = 0
    while suffix < limit - prefix and a[len(a) - 1 - suffix] == b[len(b) - 1 - suffix]:
        suffix += 1
    return max(len(a), len(b)) - prefix - suffix


def section_count(xml_text: str) -> int:
    """Section rows the sections step would cut from this XML (0 when it does not parse)."""
    from etl.domain.g_sections import extract_sections_from_xml

    try:
        return len(extract_sections_from_xml(xml_text))
    except ET.ParseError:
        return 0


def _chars(value: str | None) -> int:
    """Characters of a text without its whitespace."""
    return len("".join(value.split())) if value else 0


@dataclass(frozen=True)
class BodyText:
    """The served text of a built XML outside the heading titles."""

    # page uuid -> characters without whitespace; text after the last page marker is under ""
    by_page: dict[str, int]
    # article and section titles longer than MAX_HEADING_TITLE_CHARS
    long_titles: list[str]

    @property
    def total(self) -> int:
        return sum(self.by_page.values())


def body_text(xml_text: str) -> BodyText | None:
    """Measure the body text of a built XML, per page. None when the XML does not parse.

    Every zone counts (front matter, TOC, body, sig pages, back matter), so a
    label fix that moves a page to another zone keeps its text. Titles are
    attributes, so the text a heading tag holds does not count. A page's text
    is the text before its `<pageUUID>` marker.
    """
    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError:
        return None
    by_page: dict[str, int] = {}
    long_titles: list[str] = []
    pending = 0

    def visit(element: ET.Element) -> None:
        nonlocal pending
        title = element.get("title") or ""
        if element.tag in ("article", "section") and len(title) > MAX_HEADING_TITLE_CHARS:
            long_titles.append(title)
        if element.tag == "pageUUID":
            key = (element.text or "").strip()
            by_page[key] = by_page.get(key, 0) + pending
            pending = 0
        elif element.tag != "page":
            pending += _chars(element.text)
        for child in element:
            if child.tag != "metadata":
                visit(child)
            pending += _chars(child.tail)

    visit(root)
    if pending:
        by_page[""] = by_page.get("", 0) + pending
    return BodyText(by_page=by_page, long_titles=long_titles)


def long_title_problem(titles: Sequence[str]) -> str:
    return (
        f"{len(titles)} heading title(s) longer than {MAX_HEADING_TITLE_CHARS} characters, so they hold body text, "
        + f"for example {titles[0][:80]!r}: fix the tags first"
    )


def source_body_text(pages: Sequence[dict[str, Any]]) -> BodyText:
    """Measure the body text of the page texts the builder reads, per page.

    The fallback when the current pages build no XML that parses (a parse
    failure is a fault a fix may cure). Text inside a closed `<section>` or
    `<article>` tag is a title and does not count; other tags are stripped.
    """
    by_page: dict[str, int] = {}
    long_titles: list[str] = []
    for page in pages:
        page_text = str(page.get("tagged_output") or "")
        for match in _HEADING_SPAN_RE.finditer(page_text):
            title = strip_tags(match.group(2)).strip()
            if len(title) > MAX_HEADING_TITLE_CHARS:
                long_titles.append(title)
        by_page[str(page["page_uuid"])] = _chars(strip_tags(_HEADING_SPAN_RE.sub(" ", page_text)))
    return BodyText(by_page=by_page, long_titles=long_titles)


def body_text_problems(
    before_xml: str | None,
    after_xml: str | None,
    pages: Sequence[dict[str, Any]],
    fixed: Sequence[dict[str, Any]],
) -> list[str]:
    """What the fixes take out of the served body text, as problems. Empty when they keep it.

    `before_xml` is the build of the current `pages` and `after_xml` the
    build of the `fixed` pages. An `after_xml` that does not parse gives no
    problem here: the hard rules and the parse check refuse it. When
    `before_xml` does not parse, both sides are measured on the page texts.
    """
    built_after = None if after_xml is None else body_text(after_xml)
    if built_after is None:
        return []
    found = [long_title_problem(built_after.long_titles)] if built_after.long_titles else []
    built_before = None if before_xml is None else body_text(before_xml)
    if built_before is None:
        before, after = source_body_text(pages), source_body_text(fixed)
    else:
        before, after = built_before, built_after
    ordered = sorted(pages, key=lambda p: (int(p["page_order"]), str(p["page_uuid"])))
    uuids = [str(p["page_uuid"]) for p in ordered]

    def loss(window: Sequence[str]) -> int:
        return sum(before.by_page.get(u, 0) - after.by_page.get(u, 0) for u in window)

    worst: tuple[int, int, int] | None = None
    for index, page_uuid in enumerate(uuids):
        key = (loss(uuids[max(0, index - 1) : index + 2]), loss([page_uuid]), index)
        if worst is None or key[:2] > worst[:2]:
            worst = key
    if worst is not None and worst[0] > MAX_PAGE_BODY_TEXT_LOSS:
        page = ordered[worst[2]]
        found.append(
            f"the fixes take {worst[0]} characters of body text (text outside heading titles, without spaces) "
            + f"out of the XML around page {page['page_order']} ({page['page_uuid']}); the limit for a page and its "
            + f"two neighbors is {MAX_PAGE_BODY_TEXT_LOSS}. A tag moved past body text puts that text in a title"
        )
    if (total := before.total - after.total) > MAX_AGREEMENT_BODY_TEXT_LOSS:
        found.append(
            f"the fixes take {total} characters of body text (text outside heading titles, without spaces) "
            + f"out of the XML; the limit for the agreement is {MAX_AGREEMENT_BODY_TEXT_LOSS}"
        )
    return found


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
    Returns (hard-rule violations of the rebuilt XML and the body text the
    fixes take out, fixes that did not apply). Both empty means the fix would pass.
    """
    pages = load_pages(conn, schema, agreement_uuid)
    if not pages:
        return [], [f"agreement {agreement_uuid} has no pages"]
    trial = try_fixes(pages, fixes)
    return trial.violations + trial.body_text_problems, trial.found


@dataclass
class _Trial:
    """The fixed pages, their simulated build and what is wrong with it."""

    fixed: list[dict[str, Any]]
    # fixes that did not apply
    found: list[str]
    xml_text: str | None
    violations: list[str]
    body_text_problems: list[str]


def try_fixes(pages: Sequence[dict[str, Any]], fixes: dict[str, Any]) -> _Trial:
    """Apply fixes in memory, build the XML before and after them, and compare the body text."""
    fixed, found = apply_fixes(pages, fixes)
    xml_text, violations = simulate(fixed)
    before_xml, _ = simulate(pages)
    return _Trial(
        fixed=fixed,
        found=found,
        xml_text=xml_text,
        violations=violations,
        body_text_problems=body_text_problems(before_xml, xml_text, pages, fixed),
    )


BRIEF = """# Brief: settle agreements whose XML failed the hard rules

You stand in for the pipeline's XML repair step. Each agreement here has a latest XML that failed
the hard rules, so no sections are cut from it and it is not served. You read the case and decide
one of three actions. The owner's rulings below decide which.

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
- Fixes must be small and local. With tags stripped, `old` and `new` may differ by at most
  {{MAX_TEXT}} characters: heading tags, heading numbers and a few words. A larger change is rejected,
  and so are fixes that together change more than {{MAX_PAGE}} characters on one page.
- Fixes must keep the body text. Validate and apply build the XML before and after your fixes and
  count the text outside article and section titles, without spaces. They refuse fixes that take
  more than {{MAX_PAGE_LOSS}} characters out around one page (the page and its two neighbors), more
  than {{MAX_AGREEMENT_LOSS}} out of the whole agreement, or that leave any heading title longer
  than {{MAX_TITLE}} characters. Moving a closing tag past a paragraph puts the paragraph in a
  title: never do that. A hand-accept of an XML with such a title is refused too.
- A label fix may move a page out of body only when that page has no `<section>` or `<article>` tag
  and at most {{MAX_WORDS}} words. Anything more removes served text, and apply refuses it as
  "needs the owner". Write such a case as `leave` with medium confidence and say why.
- A page you relabel to body gets no tags: the tagging model does not run on it again. If it holds a
  heading, add the `<article>` or `<section>` tag yourself with a text fix on that page (quote its
  `text_if_relabeled`).
- `hand_accept` is applied only when the accepted XML yields sections; with fixes, the fixed pages
  must also build an XML that parses.
- Only `high` confidence is applied. Use `medium` or `low` to send a case back to a person.
- Test a fix before you write it: `simulate_fix(conn, schema, uuid, fixes)` in
  `etl.agent.review.xml_repair` returns the violations of the rebuilt XML (with any loss of body
  text) and the fixes that did not apply. A `fix` is applied only when both are empty.
- Work one agreement at a time and write its file before you start the next.
- Check your files with `python -m etl.agent review xml-repair validate --dir <this folder>`.

## The owner's rulings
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
   the fixes: they are written, the agreement is rebuilt, and a second review accepts the new XML.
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
        "{{MAX_PAGE_LOSS}}": MAX_PAGE_BODY_TEXT_LOSS,
        "{{MAX_AGREEMENT_LOSS}}": MAX_AGREEMENT_BODY_TEXT_LOSS,
        "{{MAX_TITLE}}": MAX_HEADING_TITLE_CHARS,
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


def _skip_reason(state: AgreementState) -> str | None:
    """Why the contract does not take an agreement, or None when it does."""
    if (reason := not_in_pipeline_reason(state)) is not None:
        return reason
    position = position_of(state)
    if position == GATE_POSITION:
        return None
    if position in ("processed", "waiting:sections"):
        return "latest XML is verified: nothing to repair"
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


def _guarded(conn: Connection, sql: str, params: dict[str, Any]) -> None:
    """Run an UPDATE whose WHERE holds the old value; refuse the agreement unless exactly one row matched.

    The guard keeps a change made after the pages were read from being
    overwritten, and keeps the logged before value true. `SkipApply` rolls back
    the agreement's transaction, the log rows included.
    """
    if conn.execute(text(sql), params).rowcount != 1:
        raise SkipApply(f"page {params['page_uuid']} changed during apply: prepare this agreement again")


def _has_fixes(judgment: dict[str, Any]) -> bool:
    return bool(judgment["label_fixes"] or judgment["text_fixes"])


class XmlRepairContract(Contract):
    name = "xml-repair"
    summary = "Fix the labels or tags of an agreement whose XML failed the hard rules, or hand-accept it."
    gate = "invalid_xml"
    next_steps = ("sections", "xml_build", "xml_verify", "sections")
    has_billed_provider = False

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
        if not uuids:
            return {}
        states = fetch_states(conn, schema, uuids)
        held = hand_set_invalid(conn, schema, uuids)
        skipped: dict[str, str] = {}
        for u in uuids:
            state = states.get(u.lower()) or AgreementState(agreement_uuid=u)
            reason = _skip_reason(state)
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
                SELECT version, status, status_source, status_reason_code, ai_repair_attempted, created_date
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
        changed_on_page: dict[str, int] = {}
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
            if (changed := untagged_change(old, new)) > MAX_TEXT_FIX_UNTAGGED_CHANGE:
                errors.append(
                    f"{where}: changes {changed} characters of the text without tags; the limit is "
                    + f"{MAX_TEXT_FIX_UNTAGGED_CHANGE} (fix heading tags, numbers and a few words only)"
                )
                continue
            text_fixes.append({"page_uuid": page_uuid, "old": old, "new": new})
            changed_on_page[page_uuid] = changed_on_page.get(page_uuid, 0) + changed

        for page_uuid, changed in sorted(changed_on_page.items()):
            if changed > MAX_PAGE_UNTAGGED_CHANGE:
                errors.append(
                    f"text_fixes on page {page_uuid}: together they change {changed} characters of the text "
                    + f"without tags; the limit for one page is {MAX_PAGE_UNTAGGED_CHANGE}"
                )
        if action == "fix" and not label_fixes and not text_fixes:
            errors.append("fix needs at least one label fix or text fix")
        if action == "leave" and (label_fixes or text_fixes):
            errors.append("leave takes no fixes")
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
        return judgment, notes

    def validate_inputs(self, agreement_uuid: str, judgment: Any, rdir: ReviewDir, manifest: dict[str, Any]) -> list[str]:
        """Build the XML from `in/<uuid>.build.json` before and after the fixes; refuse a loss of body text.

        Apply checks the same against the database. This check shows the agent the
        refusal early. A folder without the file (made before it existed) is not checked here.
        """
        _ = manifest
        path = rdir.input_path(agreement_uuid, BUILD_INPUT_SUFFIX)
        if not _has_fixes(judgment) or not path.is_file():
            return []
        trial = try_fixes(read_build_input(path), judgment)
        if trial.found:
            return ["fixes do not apply: " + "; ".join(trial.found[:MAX_REASONS_SHOWN])]
        return trial.body_text_problems

    def _plan(self, conn: Connection, schema: str, agreement_uuid: str, judgment: Any, manifest: dict[str, Any]) -> _Plan:
        """Check a judgment against the database. Raises `SkipApply` when apply must not write."""
        action = judgment["action"]
        if action == "leave":
            raise SkipApply(f"leave: {judgment['explanation']}")
        if judgment["confidence"] != "high":
            raise SkipApply(f"needs review: {action} at {judgment['confidence']} confidence")
        reviewed = int(manifest["items"][agreement_uuid]["xml_version"])
        state = fetch_states(conn, schema, [agreement_uuid]).get(agreement_uuid.lower())
        if state is None or not state.has_latest_xml or state.latest_xml_version != reviewed:
            current = None if state is None else state.latest_xml_version
            raise SkipApply(
                f"latest XML is version {current}, the review saw version {reviewed}: prepare this agreement again"
            )
        if state.latest_xml_status != "invalid":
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
            return _Plan(xml_version=reviewed, pages=[], fixed=[])
        pages = load_pages(conn, schema, agreement_uuid)
        reviewed_labels = {str(p["page_uuid"]): p["label"] for p in manifest["items"][agreement_uuid]["pages"]}
        current_labels = {str(p["page_uuid"]): p["source_page_type"] for p in pages}
        if current_labels != reviewed_labels:
            raise SkipApply("the pages or their labels changed since prepare: prepare this agreement again")
        by_uuid = {str(p["page_uuid"]): p for p in pages}
        for fix in judgment["label_fixes"]:
            page = by_uuid[fix["page_uuid"]]
            if page["source_page_type"] != "body" or fix["label"] == "body":
                continue
            body = str(page["tagged_output"] or "")
            words = len(strip_tags(body).split())
            if _HEADING_TAG_RE.search(body) or words > MAX_WORDS_RELABELED_OUT_OF_BODY:
                raise SkipApply(
                    f"needs the owner: the label fix moves body page {page['page_order']} ({fix['page_uuid']}) "
                    + f"to {fix['label']}, and it holds {words} words"
                    + (" and heading tags" if _HEADING_TAG_RE.search(body) else "")
                    + "; a page may leave body only without heading tags and with at most "
                    + f"{MAX_WORDS_RELABELED_OUT_OF_BODY} words"
                )
        trial = try_fixes(pages, judgment)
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
        return _Plan(xml_version=reviewed, pages=pages, fixed=fixed)

    def check_one(
        self, runtime: Runtime, conn: Connection, agreement_uuid: str, judgment: Any, manifest: dict[str, Any]
    ) -> str:
        plan = self._plan(conn, runtime.db.database, agreement_uuid, judgment, manifest)
        counts = f"{len(judgment['label_fixes'])} label and {len(judgment['text_fixes'])} text fixes"
        if judgment["action"] == "fix":
            return f"would write {counts}; the simulated rebuild passes the hard rules"
        if _has_fixes(judgment):
            return f"would write {counts}, then the agreement needs a rebuild and a second review to accept it"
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
