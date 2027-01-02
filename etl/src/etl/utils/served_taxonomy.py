"""Fill the tables that the site reads from the taxonomy labels.

The labels live in `section_taxonomy_labels` (loaded by `python -m etl.agent
taxonomy load`). The site, the API and the MCP tools read older tables, whose
names and shapes stay as they were:

- `sections.section_standard_id`: the section's `ma.*` ids, a JSON list;
- `latest_sections_search` and `latest_sections_search_standard_ids`: the same ids;
- the `standardId` attributes in the latest XML: the same ids;
- `clauses` and `tax_clause_assignments`: the paragraphs that the `tax.*` labels quote.

Everything here derives those from the label rows, for a list of agreements,
and changes only rows that differ. Two callers use it: `taxonomy publish`
(all agreements) and the sections step (the agreements it rebuilt), so a rebuild
gets its ids from the same place and an old id cannot come back.

A section uuid is a hash of the agreement, the titles and the order numbers
(`domain.f_xml.make_section_uuid`), so a rebuild that fixes a heading gives the
section a new uuid. `move_labels_to_rebuilt_sections` moves the label rows of
such a section to its safe match among the new rows, before the stale row is
deleted. With no safe match the new section has no labels until the agreement
is labeled again; `status` lists the agreement as owed labels in both cases.

The uuid of an article's own text has no order number, so it can come to name
another article with the same heading. `move_labels_of_reused_article_uuids`
handles those rows before the upsert overwrites the old text.

The callers own the transaction. TEMPORARY tables do not end it.
"""

# pyright: reportAny=false, reportExplicitAny=false

from __future__ import annotations

import html
import json
import re
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from difflib import SequenceMatcher
from typing import Any

from sqlalchemy import bindparam, text
from sqlalchemy.engine import Connection
from sqlalchemy.sql.elements import TextClause

from etl.domain.tax_clauses import MODULE, TaxClause, TaxQuote, build_tax_clauses

PLACEHOLDER = "<placeholder>"
_IDS_TABLE = "tmp_served_taxonomy_ids"
_LISTS_TABLE = "tmp_served_taxonomy_lists"

# The elements that become rows of `sections`: each section, and an article whose text has no
# section of its own (its row carries the article's uuid).
# A start tag, read attribute by attribute, so a ">" inside a title does not end it.
_SECTION_TAG_RE = re.compile(r"""<(?:section|article)(?:\s+[\w:.-]+\s*=\s*(?:"[^"]*"|'[^']*'))*\s*/?>""")
_UUID_RE = re.compile(r"""\suuid\s*=\s*["']([^"']*)["']""")
_STANDARD_ID_RE = re.compile(r"""(\sstandardId\s*=\s*)("[^"]*"|'[^']*')""")


def _for_agreements(sql: str) -> TextClause:
    return text(sql).bindparams(bindparam("auuids", expanding=True))


def _scope(agreement_uuids: Sequence[str]) -> dict[str, tuple[str, ...]]:
    return {"auuids": tuple(sorted({u for u in agreement_uuids if u}))}


# --- sections and the search tables -------------------------------------------------------


@dataclass(frozen=True)
class IdCounts:
    """Rows changed by one refresh. `labeled_sections` counts the sections that hold ids now."""

    labeled_sections: int = 0
    sections_changed: int = 0
    search_rows_changed: int = 0
    search_ids_deleted: int = 0
    search_ids_added: int = 0


def _build_id_tables(conn: Connection, schema: str, scope: dict[str, tuple[str, ...]]) -> int:
    for table in (_IDS_TABLE, _LISTS_TABLE):
        _ = conn.execute(text(f"DROP TEMPORARY TABLE IF EXISTS {table}"))
    _ = conn.execute(
        text(
            f"""
            CREATE TEMPORARY TABLE {_IDS_TABLE} (
                section_uuid CHAR(36) NOT NULL,
                standard_id VARCHAR(128) NOT NULL,
                agreement_uuid CHAR(36) NOT NULL,
                PRIMARY KEY (section_uuid, standard_id)
            ) DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci
            """
        )
    )
    _ = conn.execute(
        _for_agreements(
            f"""
            INSERT INTO {_IDS_TABLE} (section_uuid, standard_id, agreement_uuid)
            SELECT DISTINCT l.section_uuid, n.node_id, l.agreement_uuid
            FROM {schema}.section_taxonomy_labels l
            JOIN {schema}.taxonomy_nodes n
              ON n.node_id = l.concept_id
             AND n.pack = 'ma'
            JOIN {schema}.sections s
              ON s.section_uuid = l.section_uuid
             AND s.agreement_uuid = l.agreement_uuid
            WHERE l.agreement_uuid IN :auuids
              AND l.superseded_by IS NULL
            """
        ),
        scope,
    )
    _ = conn.execute(
        text(
            f"""
            CREATE TEMPORARY TABLE {_LISTS_TABLE} (
                section_uuid CHAR(36) NOT NULL PRIMARY KEY,
                standard_ids LONGTEXT CHARACTER SET utf8mb4 COLLATE utf8mb4_bin NOT NULL
            ) DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci
            """
        )
    )
    result = conn.execute(
        text(
            f"""
            INSERT INTO {_LISTS_TABLE} (section_uuid, standard_ids)
            SELECT section_uuid,
                   CONCAT('[', GROUP_CONCAT(JSON_QUOTE(standard_id)
                                            ORDER BY standard_id SEPARATOR ', '), ']')
            FROM {_IDS_TABLE}
            GROUP BY section_uuid
            """
        )
    )
    return int(result.rowcount or 0)


def _write_section_ids(conn: Connection, schema: str, scope: dict[str, tuple[str, ...]]) -> int:
    result = conn.execute(
        _for_agreements(
            f"""
            UPDATE {schema}.sections s
            LEFT JOIN {_LISTS_TABLE} t
              ON t.section_uuid = s.section_uuid
            SET s.section_standard_id = t.standard_ids,
                s.section_standard_id_gold_label = NULL,
                s.gold_label_model = NULL
            WHERE s.agreement_uuid IN :auuids
              AND NOT (
                  s.section_standard_id <=> t.standard_ids
                  AND s.section_standard_id_gold_label IS NULL
                  AND s.gold_label_model IS NULL
              )
            """
        ),
        scope,
    )
    return int(result.rowcount or 0)


def refresh_section_standard_ids(conn: Connection, schema: str, agreement_uuids: Sequence[str]) -> IdCounts:
    """Set `sections.section_standard_id` from the labels; clear the retired gold columns.

    The sections step calls it before `refresh_latest_sections_search`, which
    copies the ids to the search tables.
    """
    scope = _scope(agreement_uuids)
    if not scope["auuids"]:
        return IdCounts()
    labeled = _build_id_tables(conn, schema, scope)
    return IdCounts(labeled_sections=labeled, sections_changed=_write_section_ids(conn, schema, scope))


def refresh_section_and_search_ids(conn: Connection, schema: str, agreement_uuids: Sequence[str]) -> IdCounts:
    """The section ids and both search tables, with the search rows updated in place.

    The result equals `refresh_section_standard_ids` plus
    `refresh_latest_sections_search`. That one deletes and inserts every search
    row, which is slow for the whole corpus (1.35 million rows, 23 indexes).
    """
    scope = _scope(agreement_uuids)
    if not scope["auuids"]:
        return IdCounts()
    counts = refresh_section_standard_ids(conn, schema, scope["auuids"])
    search = conn.execute(
        _for_agreements(
            f"""
            UPDATE {schema}.latest_sections_search lss
            JOIN {schema}.sections s
              ON s.section_uuid = lss.section_uuid
            SET lss.section_standard_ids = s.section_standard_id
            WHERE lss.agreement_uuid IN :auuids
              AND NOT (lss.section_standard_ids <=> s.section_standard_id)
            """
        ),
        scope,
    )
    deleted = conn.execute(
        _for_agreements(
            f"""
            DELETE i
            FROM {schema}.latest_sections_search_standard_ids i
            LEFT JOIN {_IDS_TABLE} t
              ON t.section_uuid = i.section_uuid
             AND t.standard_id = i.standard_id
            WHERE i.agreement_uuid IN :auuids
              AND t.section_uuid IS NULL
            """
        ),
        scope,
    )
    added = conn.execute(
        text(
            f"""
            INSERT INTO {schema}.latest_sections_search_standard_ids (standard_id, section_uuid, agreement_uuid)
            SELECT t.standard_id, t.section_uuid, t.agreement_uuid
            FROM {_IDS_TABLE} t
            JOIN {schema}.latest_sections_search lss
              ON lss.section_uuid = t.section_uuid
            LEFT JOIN {schema}.latest_sections_search_standard_ids i
              ON i.section_uuid = t.section_uuid
             AND i.standard_id = t.standard_id
            WHERE i.section_uuid IS NULL
            """
        )
    )
    return IdCounts(
        labeled_sections=counts.labeled_sections,
        sections_changed=counts.sections_changed,
        search_rows_changed=int(search.rowcount or 0),
        search_ids_deleted=int(deleted.rowcount or 0),
        search_ids_added=int(added.rowcount or 0),
    )


# --- the XML attributes -------------------------------------------------------------------


def set_section_standard_ids(xml_str: str, labels: Mapping[str, str | None]) -> tuple[str, dict[str, str | None]]:
    """The XML with `standardId` set on every section and article, and the values it held before.

    One that `labels` does not list gets the placeholder that the XML
    builder writes. The returned map leaves out those that held the
    placeholder; None means that the attribute was absent. Only the attribute
    values change: every other byte of the XML stays.
    """
    before: dict[str, str | None] = {}

    def rewrite(match: re.Match[str]) -> str:
        tag = match.group(0)
        uuid_match = _UUID_RE.search(tag)
        section_uuid = html.unescape(uuid_match.group(1)) if uuid_match else ""
        attribute = _STANDARD_ID_RE.search(tag)
        old = html.unescape(attribute.group(2)[1:-1]) if attribute else None
        if old != PLACEHOLDER:
            before[section_uuid] = old
        new = labels.get(section_uuid) or PLACEHOLDER
        if old == new:
            return tag
        value = '"' + html.escape(new, quote=True) + '"'
        if attribute:
            return tag[: attribute.start(2)] + value + tag[attribute.end(2) :]
        end = len(tag) - (2 if tag.endswith("/>") else 1)
        return tag[:end].rstrip() + f" standardId={value}" + tag[end:]

    return _SECTION_TAG_RE.sub(rewrite, xml_str), before


def _latest_xml(conn: Connection, schema: str, scope: dict[str, tuple[str, ...]]) -> list[Mapping[str, Any]]:
    rows = conn.execute(
        _for_agreements(
            f"SELECT agreement_uuid, version, xml FROM {schema}.xml WHERE agreement_uuid IN :auuids AND latest = 1"
        ),
        scope,
    ).mappings().fetchall()
    return [dict(row) for row in rows]


def refresh_xml_standard_ids(conn: Connection, schema: str, agreement_uuids: Sequence[str]) -> int:
    """Set the `standardId` attributes of the latest XML from `sections`. Returns the XML rows rewritten.

    The XML keeps its version. The reader index hashes the text only, so it stays valid.
    """
    scope = _scope(agreement_uuids)
    if not scope["auuids"]:
        return 0
    labels: dict[str, dict[str, str]] = defaultdict(dict)
    for row in conn.execute(
        _for_agreements(
            f"""
            SELECT agreement_uuid, section_uuid, section_standard_id
            FROM {schema}.sections
            WHERE agreement_uuid IN :auuids
              AND section_standard_id IS NOT NULL
            """
        ),
        scope,
    ).mappings().fetchall():
        labels[str(row["agreement_uuid"])][str(row["section_uuid"])] = str(row["section_standard_id"])
    rewritten = 0
    for row in _latest_xml(conn, schema, scope):
        old_xml = str(row["xml"])
        new_xml, _ = set_section_standard_ids(old_xml, labels.get(str(row["agreement_uuid"]), {}))
        if new_xml == old_xml:
            continue
        _ = conn.execute(
            text(f"UPDATE {schema}.xml SET xml = :xml WHERE agreement_uuid = :auuid AND version = :version"),
            {"xml": new_xml, "auuid": row["agreement_uuid"], "version": row["version"]},
        )
        rewritten += 1
    return rewritten


def backup_xml_standard_ids(conn: Connection, schema: str, agreement_uuids: Sequence[str], table: str) -> int:
    """Write one row per latest XML to `table`: a JSON map of section uuid to `standardId`."""
    rows = [
        {
            "agreement_uuid": row["agreement_uuid"],
            "version": row["version"],
            "standard_ids": json.dumps(set_section_standard_ids(str(row["xml"]), {})[1], separators=(",", ":")),
        }
        for row in _latest_xml(conn, schema, _scope(agreement_uuids))
    ]
    if rows:
        _ = conn.execute(
            text(
                f"INSERT INTO {schema}.{table} (agreement_uuid, version, standard_ids) "
                + "VALUES (:agreement_uuid, :version, :standard_ids)"
            ),
            rows,
        )
    return len(rows)


# --- tax clauses --------------------------------------------------------------------------


@dataclass(frozen=True)
class ClauseCounts:
    clauses: int = 0
    assignments: int = 0
    quote_only_clauses: int = 0
    clauses_changed: int = 0
    clauses_deleted: int = 0
    assignments_changed: int = 0


_CLAUSE_FIELDS = ("xml_version", "clause_order", "anchor_label", "start_char", "end_char", "source_method", "context_type")


def _planned_clauses(
    conn: Connection, schema: str, scope: dict[str, tuple[str, ...]]
) -> list[tuple[Mapping[str, Any], TaxClause]]:
    quotes: dict[str, list[TaxQuote]] = defaultdict(list)
    for row in conn.execute(
        _for_agreements(
            f"""
            SELECT l.section_uuid, n.node_id, l.quote
            FROM {schema}.section_taxonomy_labels l
            JOIN {schema}.taxonomy_nodes n
              ON n.node_id = l.concept_id
             AND n.pack = 'tax'
            WHERE l.agreement_uuid IN :auuids
              AND l.superseded_by IS NULL
              AND l.quote IS NOT NULL
            ORDER BY l.agreement_uuid, l.label_seq
            """
        ),
        scope,
    ).mappings().fetchall():
        quotes[str(row["section_uuid"])].append(TaxQuote(str(row["node_id"]), str(row["quote"])))
    if not quotes:
        return []
    sections = conn.execute(
        text(
            f"""
            SELECT s.agreement_uuid, s.section_uuid, s.xml_version, s.article_title, s.xml_content
            FROM {schema}.sections s
            JOIN {schema}.xml x
              ON x.agreement_uuid = s.agreement_uuid
             AND x.version = s.xml_version
             AND x.latest = 1
             AND x.status = 'verified'
            WHERE s.agreement_uuid IN :auuids
              AND s.section_uuid IN :suuids
            """
        ).bindparams(bindparam("auuids", expanding=True), bindparam("suuids", expanding=True)),
        {**scope, "suuids": tuple(sorted(quotes))},
    ).mappings().fetchall()
    return [
        (dict(section), clause)
        for section in sections
        for clause in build_tax_clauses(
            agreement_uuid=str(section["agreement_uuid"]),
            section_uuid=str(section["section_uuid"]),
            article_title=section["article_title"],
            xml_content=str(section["xml_content"]),
            quotes=quotes[str(section["section_uuid"])],
        )
    ]


def refresh_tax_clauses(
    conn: Connection, schema: str, agreement_uuids: Sequence[str], *, write: bool = True
) -> ClauseCounts:
    """Make the tax clauses and their ids equal to what the `tax.*` labels give.

    Only served sections (latest verified XML) have clauses. A clause that
    already exists and is the same is not touched, so a rerun writes nothing.
    """
    scope = _scope(agreement_uuids)
    if not scope["auuids"]:
        return ClauseCounts()
    planned = _planned_clauses(conn, schema, scope)
    wanted = {
        clause.clause_uuid: {
            "clause_uuid": clause.clause_uuid,
            "agreement_uuid": section["agreement_uuid"],
            "section_uuid": section["section_uuid"],
            "module": MODULE,
            "xml_version": section["xml_version"],
            "clause_order": clause.clause_order,
            "anchor_label": clause.anchor_label,
            "start_char": clause.start_char,
            "end_char": clause.end_char,
            "clause_text": clause.clause_text,
            "source_method": clause.source_method,
            "context_type": clause.context_type,
        }
        for section, clause in planned
    }
    wanted_pairs = {(clause.clause_uuid, standard_id) for _, clause in planned for standard_id in clause.standard_ids}
    totals = {
        "clauses": len(wanted),
        "assignments": len(wanted_pairs),
        "quote_only_clauses": sum(1 for row in wanted.values() if row["source_method"] == "taxonomy_quote"),
    }
    if not write:
        return ClauseCounts(**totals)

    stored = {
        str(row["clause_uuid"]): tuple(row[field] for field in _CLAUSE_FIELDS)
        for row in conn.execute(
            _for_agreements(
                f"""
                SELECT clause_uuid, {", ".join(_CLAUSE_FIELDS)}
                FROM {schema}.clauses
                WHERE agreement_uuid IN :auuids
                  AND module = '{MODULE}'
                """
            ),
            scope,
        ).mappings().fetchall()
    }
    stored_pairs = {
        (str(row["clause_uuid"]), str(row["standard_id"]))
        for row in conn.execute(
            _for_agreements(
                f"""
                SELECT a.clause_uuid, a.standard_id
                FROM {schema}.tax_clause_assignments a
                JOIN {schema}.clauses c
                  ON c.clause_uuid = a.clause_uuid
                WHERE c.agreement_uuid IN :auuids
                  AND c.module = '{MODULE}'
                """
            ),
            scope,
        ).mappings().fetchall()
    }
    gone_pairs = sorted(stored_pairs - wanted_pairs)
    if gone_pairs:
        _ = conn.execute(
            text(
                f"DELETE FROM {schema}.tax_clause_assignments "
                + "WHERE clause_uuid = :clause_uuid AND standard_id = :standard_id"
            ),
            [{"clause_uuid": c, "standard_id": s} for c, s in gone_pairs],
        )
    gone = sorted(set(stored) - set(wanted))
    if gone:
        _ = conn.execute(
            text(f"DELETE FROM {schema}.clauses WHERE clause_uuid = :clause_uuid"),
            [{"clause_uuid": c} for c in gone],
        )
    changed = [
        row for uuid, row in wanted.items() if stored.get(uuid) != tuple(row[field] for field in _CLAUSE_FIELDS)
    ]
    if changed:
        updates = ", ".join(f"{field} = VALUES({field})" for field in _CLAUSE_FIELDS)
        _ = conn.execute(
            text(
                f"""
                INSERT INTO {schema}.clauses (
                    clause_uuid, agreement_uuid, section_uuid, module, xml_version, clause_order,
                    anchor_label, start_char, end_char, clause_text, source_method, context_type
                ) VALUES (
                    :clause_uuid, :agreement_uuid, :section_uuid, :module, :xml_version, :clause_order,
                    :anchor_label, :start_char, :end_char, :clause_text, :source_method, :context_type
                )
                ON DUPLICATE KEY UPDATE {updates}
                """
            ),
            changed,
        )
    new_pairs = sorted(wanted_pairs - stored_pairs)
    if new_pairs:
        _ = conn.execute(
            text(
                f"""
                INSERT INTO {schema}.tax_clause_assignments (
                    clause_uuid, standard_id, is_gold_label, model_name, assigned_at
                ) VALUES (:clause_uuid, :standard_id, 0, NULL, UTC_TIMESTAMP())
                """
            ),
            [{"clause_uuid": c, "standard_id": s} for c, s in new_pairs],
        )
    return ClauseCounts(
        **totals,
        clauses_changed=len(changed),
        clauses_deleted=len(gone),
        assignments_changed=len(gone_pairs) + len(new_pairs),
    )


# --- a rebuilt section with a new uuid ----------------------------------------------------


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
    has_label: bool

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


def move_labels_of_reused_article_uuids(
    conn: Connection, schema: str, staged: Sequence[Mapping[str, object]]
) -> tuple[int, int]:
    """Keep the labels of an article's own text with that text when articles share a heading.

    Articles with the same heading once shared one uuid, whose row held the last
    article's text. The uuid now names the first article. Call it before
    `upsert_sections`, while the old text is still stored. The labels move to the
    one new row with the same heading and nearly the same body. If there is no
    such row, the heading repeats and the uuid now names an article in another
    position, they are deleted. Returns the number of article rows whose labels
    moved and the number whose labels were deleted.
    """
    headings: dict[tuple[object, object], list[Mapping[str, object]]] = defaultdict(list)
    for row in staged:
        headings[(row["agreement_uuid"], row["article_title_normed"])].append(row)
    # Only the row of an article's own text has no section order.
    stored = conn.execute(
        _for_agreements(
            f"""
            SELECT s.agreement_uuid, s.section_uuid, s.article_title_normed, s.article_order, s.xml_content
            FROM {schema}.sections s
            WHERE s.agreement_uuid IN :auuids
              AND s.section_order IS NULL
              AND EXISTS (
                  SELECT 1 FROM {schema}.section_taxonomy_labels l
                  WHERE l.section_uuid = s.section_uuid
              )
            """
        ),
        _scope([str(row["agreement_uuid"]) for row in staged]),
    ).mappings().fetchall()
    labeled = {str(row["section_uuid"]) for row in stored}
    moved = deleted = 0
    for old in stored:
        rows = headings[(old["agreement_uuid"], old["article_title_normed"])]
        same_body = {
            str(r["section_uuid"])
            for r in rows
            if r["section_order"] is None
            and body_similarity(str(old["xml_content"] or ""), str(r["xml_content"])) >= BODY_MATCH_MIN_RATIO
        }
        old_uuid = str(old["section_uuid"])
        if old_uuid in same_body:
            continue
        params = {"agreement_uuid": old["agreement_uuid"], "old_uuid": old_uuid}
        targets = same_body - labeled
        if len(targets) == 1:
            (new_uuid,) = targets
            _ = conn.execute(
                text(
                    f"""
                    UPDATE {schema}.section_taxonomy_labels
                    SET section_uuid = :new_uuid
                    WHERE agreement_uuid = :agreement_uuid
                      AND section_uuid = :old_uuid
                    """
                ),
                {**params, "new_uuid": new_uuid},
            )
            labeled.add(new_uuid)
            moved += 1
        elif len({r["article_order"] for r in rows}) > 1 and any(
            r["section_uuid"] == old_uuid and r["article_order"] != old["article_order"] for r in rows
        ):
            _ = conn.execute(
                text(
                    f"""
                    DELETE FROM {schema}.section_taxonomy_labels
                    WHERE agreement_uuid = :agreement_uuid
                      AND section_uuid = :old_uuid
                    """
                ),
                params,
            )
            deleted += 1
    return moved, deleted


def move_labels_to_rebuilt_sections(conn: Connection, schema: str, agreement_versions: Mapping[str, int]) -> int:
    """Point the label rows of renamed sections at their safe matches among the new rows.

    Call it after `upsert_sections` and before `delete_stale_sections`, in the
    same transaction. It moves rows of `section_taxonomy_labels`, never ids from
    `sections`. Returns the number of sections whose labels moved.
    """
    moved = 0
    select_sql = text(
        f"""
        SELECT s.section_uuid, s.section_title_normed, s.article_order, s.section_order, s.xml_content,
               EXISTS (
                   SELECT 1 FROM {schema}.section_taxonomy_labels l
                   WHERE l.section_uuid = s.section_uuid
               ) AS has_label,
               (s.xml_version IS NOT NULL AND s.xml_version = :xml_version) AS is_new
        FROM {schema}.sections s
        WHERE s.agreement_uuid = :agreement_uuid
        """
    )
    update_sql = text(
        f"""
        UPDATE {schema}.section_taxonomy_labels
        SET section_uuid = :new_uuid
        WHERE agreement_uuid = :agreement_uuid
          AND section_uuid = :old_uuid
        """
    )
    for agreement_uuid, xml_version in agreement_versions.items():
        rows = conn.execute(
            select_sql, {"agreement_uuid": agreement_uuid, "xml_version": xml_version}
        ).mappings().fetchall()
        stale: list[SectionLabelRow] = []
        new: list[SectionLabelRow] = []
        for row in rows:
            item = SectionLabelRow(
                section_uuid=str(row["section_uuid"]),
                section_title_normed=str(row["section_title_normed"] or ""),
                article_order=None if row["article_order"] is None else int(row["article_order"]),
                section_order=None if row["section_order"] is None else int(row["section_order"]),
                xml_content=str(row["xml_content"] or ""),
                has_label=bool(row["has_label"]),
            )
            (new if row["is_new"] else stale).append(item)
        if not any(r.has_label for r in stale):
            continue
        for carry in plan_label_carry_over(stale, new):
            _ = conn.execute(
                update_sql,
                {
                    "agreement_uuid": agreement_uuid,
                    "old_uuid": carry.stale.section_uuid,
                    "new_uuid": carry.new.section_uuid,
                },
            )
            moved += 1
    return moved
