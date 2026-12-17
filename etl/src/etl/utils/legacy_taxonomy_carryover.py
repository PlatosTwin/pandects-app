"""Keep the frozen legacy taxonomy labels through a sections rebuild.

The legacy taxonomy (`taxonomy_l1`..`l3`, `sections.section_standard_id*`) is
retired from the ETL: nothing here makes a new legacy label. The site still
reads the frozen labels until a later cutover, so a rebuild must not lose them.
This module is the one ETL path that writes the legacy label columns, and it
only copies a label that already exists.

Two things can lose a label in a rebuild, and the sections step runs one fix
for each, in this order:

1. `carry_legacy_labels_to_rebuilt_sections` runs after `upsert_sections` and
   before `delete_stale_sections`, in the same transaction. A section uuid is
   a hash of the agreement, the titles and the order numbers
   (`domain.f_xml.make_section_uuid`), so a rebuild that fixes a heading or a
   number gives the section a new uuid, and the stale row with the label is
   deleted. Before that delete, this copies the label columns of a stale row
   to the new row of the same agreement, when the new row has no label and the
   match is safe (see `plan_label_carry_over`). With no safe match, the new
   row stays without a label.
2. `carry_legacy_gold_labels_into_xml` runs after the stale delete. A rebuilt
   XML comes back with `standardId="<placeholder>"` on every section. Until
   2026-12-16 the `taxonomy_gold_backfill` step copied the gold labels back into
   the XML; this is the part of that step that is kept.
"""

# pyright: reportAny=false

from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from difflib import SequenceMatcher

from sqlalchemy import bindparam, text
from sqlalchemy.engine import Connection


def _gold_payload(raw: object) -> str | None:
    if raw is None:
        return None
    cleaned = str(raw).strip()
    return None if cleaned in {"", "[]"} else cleaned


def apply_standard_ids_to_xml(xml_str: str, section_uuid_to_label: dict[str, str]) -> str | None:
    """The XML with `standardId` set on the listed sections, or None when nothing changes."""
    if not section_uuid_to_label:
        return None
    root = ET.fromstring(xml_str)
    changed = False
    for elem in root.iter("section"):
        label = section_uuid_to_label.get(elem.get("uuid") or "")
        if label is not None and elem.get("standardId") != label:
            elem.set("standardId", label)
            changed = True
    return ET.tostring(root, encoding="unicode") if changed else None


def carry_legacy_gold_labels_into_xml(conn: Connection, schema: str, agreement_uuids: Sequence[str]) -> int:
    """Copy the frozen gold labels of the served sections into the latest verified XML.

    Returns the number of XML rows rewritten. The XML keeps its version; only
    `standardId` attributes change, so the text and the reader index stay valid.
    """
    if not agreement_uuids:
        return 0
    rows = conn.execute(
        text(
            f"""
            SELECT s.agreement_uuid, s.section_uuid, s.section_standard_id_gold_label
            FROM {schema}.sections s
            JOIN {schema}.xml x
              ON x.agreement_uuid = s.agreement_uuid
             AND x.version = s.xml_version
             AND x.latest = 1
             AND x.status = 'verified'
            WHERE s.agreement_uuid IN :auuids
              AND s.section_standard_id_gold_label IS NOT NULL
            """
        ).bindparams(bindparam("auuids", expanding=True)),
        {"auuids": tuple(sorted(set(agreement_uuids)))},
    ).mappings().fetchall()
    labels: dict[str, dict[str, str]] = defaultdict(dict)
    for row in rows:
        payload = _gold_payload(row["section_standard_id_gold_label"])
        if payload is not None:
            labels[str(row["agreement_uuid"])][str(row["section_uuid"])] = payload
    if not labels:
        return 0
    xml_rows = conn.execute(
        text(
            f"""
            SELECT agreement_uuid, version, xml
            FROM {schema}.xml
            WHERE agreement_uuid IN :auuids
              AND latest = 1
              AND status = 'verified'
            """
        ).bindparams(bindparam("auuids", expanding=True)),
        {"auuids": tuple(sorted(labels))},
    ).mappings().fetchall()
    rewritten = 0
    for row in xml_rows:
        new_xml = apply_standard_ids_to_xml(str(row["xml"]), labels[str(row["agreement_uuid"])])
        if new_xml is None:
            continue
        _ = conn.execute(
            text(f"UPDATE {schema}.xml SET xml = :xml WHERE agreement_uuid = :auuid AND version = :version"),
            {"xml": new_xml, "auuid": row["agreement_uuid"], "version": row["version"]},
        )
        rewritten += 1
    return rewritten


# A match on order numbers alone is never safe: an inserted or removed section
# shifts every later order number. Rule (b) therefore also needs the body text to
# be nearly the same: at least this share of the words, by difflib's ratio over
# the word sequences. A heading fix leaves the body as it was (ratio 1.0); the
# next section after an insertion has a different body (far below this).
BODY_MATCH_MIN_RATIO = 0.97

_TAG_RE = re.compile(r"<[^>]+>")
_WORD_RE = re.compile(r"\w+")


@dataclass(frozen=True)
class SectionLabelRow:
    section_uuid: str
    section_title_normed: str
    article_order: int | None
    section_order: int | None
    xml_content: str
    section_standard_id: str | None
    section_standard_id_gold_label: str | None
    gold_label_model: str | None

    @property
    def has_label(self) -> bool:
        return _gold_payload(self.section_standard_id) is not None or _gold_payload(
            self.section_standard_id_gold_label
        ) is not None

    @property
    def title_key(self) -> str:
        return " ".join(self.section_title_normed.split())


@dataclass(frozen=True)
class LabelCarry:
    stale: SectionLabelRow
    new: SectionLabelRow
    rule: str  # "title" or "order_and_body"


def body_words(xml_content: str) -> list[str]:
    return _WORD_RE.findall(_TAG_RE.sub(" ", xml_content).casefold())


def body_similarity(a: str, b: str) -> float:
    words_a, words_b = body_words(a), body_words(b)
    if not words_a or not words_b:
        return 0.0
    return SequenceMatcher(None, words_a, words_b, autojunk=False).ratio()


def plan_label_carry_over(stale: Sequence[SectionLabelRow], new: Sequence[SectionLabelRow]) -> list[LabelCarry]:
    """Pair stale rows with new rows of one agreement, one to one, and keep the pairs that carry a label.

    (a) Title: the normalized section title is the same, and it is unique among
        the stale rows and among the new rows. Empty titles never match.
    (b) Order and body: of the rows (a) did not pair, the article and section
        order are the same and unique on both sides, and the body text passes
        `BODY_MATCH_MIN_RATIO`.

    A pair carries a label only when the stale row has one and the new row has
    none. A row is used in at most one pair, labeled or not.
    """
    pairs: list[tuple[SectionLabelRow, SectionLabelRow, str]] = []
    stale_titles = Counter(r.title_key for r in stale if r.title_key)
    new_titles = Counter(r.title_key for r in new if r.title_key)
    new_by_title = {r.title_key: r for r in new if r.title_key and new_titles[r.title_key] == 1}
    for row in stale:
        key = row.title_key
        if key and stale_titles[key] == 1 and key in new_by_title:
            pairs.append((row, new_by_title[key], "title"))

    used_stale = {p[0].section_uuid for p in pairs}
    used_new = {p[1].section_uuid for p in pairs}
    rest_stale = [r for r in stale if r.section_uuid not in used_stale and r.section_order is not None]
    rest_new = [r for r in new if r.section_uuid not in used_new and r.section_order is not None]
    stale_orders = Counter((r.article_order, r.section_order) for r in rest_stale)
    new_orders = Counter((r.article_order, r.section_order) for r in rest_new)
    new_by_order = {
        (r.article_order, r.section_order): r for r in rest_new if new_orders[(r.article_order, r.section_order)] == 1
    }
    for row in rest_stale:
        key = (row.article_order, row.section_order)
        if stale_orders[key] != 1 or key not in new_by_order:
            continue
        candidate = new_by_order[key]
        if not row.has_label or candidate.has_label:
            continue  # the text comparison is the slow part; skip pairs that carry nothing
        if body_similarity(row.xml_content, candidate.xml_content) >= BODY_MATCH_MIN_RATIO:
            pairs.append((row, candidate, "order_and_body"))

    return [LabelCarry(s, n, rule) for s, n, rule in pairs if s.has_label and not n.has_label]


def carry_legacy_labels_to_rebuilt_sections(
    conn: Connection, schema: str, agreement_versions: Mapping[str, int]
) -> int:
    """Copy legacy labels from stale section rows to their safe matches among the new rows.

    Call it after `upsert_sections` and before `delete_stale_sections`, in the
    same transaction. Returns the number of new rows that got a label.
    """
    copied = 0
    select_sql = text(
        f"""
        SELECT section_uuid, section_title_normed, article_order, section_order, xml_content,
               section_standard_id, section_standard_id_gold_label, gold_label_model,
               (xml_version IS NOT NULL AND xml_version = :xml_version) AS is_new
        FROM {schema}.sections
        WHERE agreement_uuid = :agreement_uuid
        """
    )
    update_sql = text(
        f"""
        UPDATE {schema}.sections
        SET section_standard_id = :section_standard_id,
            section_standard_id_gold_label = :section_standard_id_gold_label,
            gold_label_model = :gold_label_model
        WHERE agreement_uuid = :agreement_uuid
          AND section_uuid = :section_uuid
          AND xml_version = :xml_version
          AND (section_standard_id IS NULL OR TRIM(section_standard_id) IN ('', '[]'))
          AND (section_standard_id_gold_label IS NULL OR TRIM(section_standard_id_gold_label) IN ('', '[]'))
        """
    )
    for agreement_uuid, xml_version in agreement_versions.items():
        params = {"agreement_uuid": agreement_uuid, "xml_version": xml_version}
        rows = conn.execute(select_sql, params).mappings().fetchall()
        stale: list[SectionLabelRow] = []
        new: list[SectionLabelRow] = []
        for row in rows:
            item = SectionLabelRow(
                section_uuid=str(row["section_uuid"]),
                section_title_normed=str(row["section_title_normed"] or ""),
                article_order=None if row["article_order"] is None else int(row["article_order"]),
                section_order=None if row["section_order"] is None else int(row["section_order"]),
                xml_content=str(row["xml_content"] or ""),
                section_standard_id=None if row["section_standard_id"] is None else str(row["section_standard_id"]),
                section_standard_id_gold_label=None
                if row["section_standard_id_gold_label"] is None
                else str(row["section_standard_id_gold_label"]),
                gold_label_model=None if row["gold_label_model"] is None else str(row["gold_label_model"]),
            )
            (new if row["is_new"] else stale).append(item)
        if not any(r.has_label for r in stale):
            continue
        for carry in plan_label_carry_over(stale, new):
            result = conn.execute(
                update_sql,
                {
                    **params,
                    "section_uuid": carry.new.section_uuid,
                    "section_standard_id": carry.stale.section_standard_id,
                    "section_standard_id_gold_label": carry.stale.section_standard_id_gold_label,
                    "gold_label_model": carry.stale.gold_label_model,
                },
            )
            copied += int(result.rowcount or 0)
    return copied
