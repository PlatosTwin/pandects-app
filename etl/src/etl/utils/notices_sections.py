"""Find the notices section of an agreement, where counsel is named.

Counsel names appear in the notice addresses ("with a copy to"). The counsel
step and the `metadata` review contract both find the notices section here,
in this order, for each agreement:

1. the taxonomy: sections with a current `ma.notices` label in
   `section_taxonomy_labels` (only when that table exists);
2. the frozen legacy taxonomy: sections whose legacy label is the Notices node
   (`latest_sections_search_standard_ids`);
3. a section title that reads as a notices title.

The first source that finds a section for the agreement wins. A new agreement
with no labels at all still gets its notices section from the title.

Measured read-only on the local database on 2026-12-17 against the legacy
label, over the served sections: the title rule finds a notices section in
9,361 of the 9,394 agreements that have a legacy Notices label (99.6%). By
section it matches 92.9% of the legacy Notices sections (9,415 of 10,129), and
78.2% of its matches carry the legacy label. Of the other 2,622 matches, 2,551
have no legacy label at all and 2,462 hold a notice address ("attention",
"copy to", "facsimile" or "e-mail"), so most are real notices sections that
the legacy model missed.
"""
# pyright: reportAny=false, reportExplicitAny=false

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from sqlalchemy import bindparam, text
from sqlalchemy.engine import Connection

NOTICES_CONCEPT_ID = "ma.notices"
# The "Notices" node (level 3) of the legacy section taxonomy (section_v1).
LEGACY_NOTICES_STANDARD_ID = "d75eeddb4839a607"

# The title of a notice-address section: "Notices", "Section 8.7 Notices.", "(d) Notice",
# "Notices; Consents, Etc.", "Notices and Addresses", "Notices and Other Communications",
# "Notices to Sellers". The word must end the title or be followed by one of a short
# list of tails that address sections use. Covenant titles that start with the same
# word do not match: "Notice of Certain Events", "Notices and Consents", "Notice and
# Cure Provisions", "Notice and Opportunity to Defend", "Notice to Stockholders",
# "Communications with Employees", "Communications Regulatory Matters". A bare
# "Communications" title does not match either: on 2026-12-17 only 7 of its 52 served
# sections held an address. The same pattern runs in Python and in MariaDB (PCRE) REGEXP.
_NOTICES_TAILS = (
    r"(?:[\s;,]+(?:and\s+)?(?:other\s+)?(?:etc|addresses|communications|demands|waivers)"
    + r"|[\s;,]+consents,?\s+etc"
    + r"|\s+(?:to|between)\s+the\s+parties"
    + r"|\s+deemed\s+given"
    + r"|\s+to\s+(?:the\s+)?(?:sellers?|purchasers?|buyers?|guarantors?))?"
)
NOTICES_TITLE_PATTERN = (
    r"^\W*(?:(?:section|article)\s+)?(?:\d+(?:\.\d+)*\.?|\(?[a-z]\)|[ivx]+\.)?\s*"
    + r"(?:notices?"
    + _NOTICES_TAILS
    + r"|communications\s+and\s+notices)\W*$"
)
NOTICES_TITLE_RE = re.compile(NOTICES_TITLE_PATTERN, re.IGNORECASE)
# Bind this as `:notices_title_re` in every query that uses `has_notices_section_sql`.
NOTICES_TITLE_SQL_PARAM = "(?i)" + NOTICES_TITLE_PATTERN

TAXONOMY_LABEL_TABLES = ("section_taxonomy_labels", "taxonomy_labeled_agreements")

SOURCE_TAXONOMY = "taxonomy"
SOURCE_LEGACY = "legacy_taxonomy"
SOURCE_TITLE = "title"
_SOURCE_ORDER = (SOURCE_TAXONOMY, SOURCE_LEGACY, SOURCE_TITLE)


def is_notices_title(title: str | None) -> bool:
    return bool(NOTICES_TITLE_RE.match((title or "").strip()))


def taxonomy_label_tables_present(conn: Connection, schema: str) -> bool:
    """True when the migration 20261216_taxonomy_labels.sql has run on `schema`."""
    found = conn.execute(
        text(
            """
            SELECT COUNT(*)
            FROM information_schema.TABLES
            WHERE TABLE_SCHEMA = :schema AND TABLE_NAME IN :names
            """
        ).bindparams(bindparam("names", expanding=True)),
        {"schema": schema, "names": TAXONOMY_LABEL_TABLES},
    ).scalar()
    return int(found or 0) == len(TAXONOMY_LABEL_TABLES)


def _served_sections(schema: str, alias: str) -> str:
    return f"""
        {schema}.sections {alias}
        JOIN {schema}.xml {alias}x
          ON {alias}x.agreement_uuid = {alias}.agreement_uuid
         AND {alias}x.version = {alias}.xml_version
         AND {alias}x.latest = 1
         AND {alias}x.status = 'verified'
    """


def has_notices_section_sql(schema: str, agreement_expr: str, *, taxonomy_tables: bool) -> str:
    """An SQL boolean: the agreement has a notices section by any of the three sources.

    The query must bind `notices_title_re` to NOTICES_TITLE_SQL_PARAM.
    """
    parts: list[str] = []
    if taxonomy_tables:
        parts.append(
            f"""EXISTS (
                SELECT 1
                FROM {schema}.section_taxonomy_labels ntl
                JOIN {schema}.sections nts
                  ON nts.section_uuid = ntl.section_uuid
                JOIN {schema}.xml ntsx
                  ON ntsx.agreement_uuid = nts.agreement_uuid
                 AND ntsx.version = nts.xml_version
                 AND ntsx.latest = 1
                 AND ntsx.status = 'verified'
                WHERE ntl.agreement_uuid = {agreement_expr}
                  AND ntl.concept_id = '{NOTICES_CONCEPT_ID}'
                  AND ntl.superseded_by IS NULL
            )"""
        )
    parts.append(
        f"""EXISTS (
            SELECT 1
            FROM {schema}.latest_sections_search_standard_ids nlssi
            WHERE nlssi.agreement_uuid = {agreement_expr}
              AND nlssi.standard_id = '{LEGACY_NOTICES_STANDARD_ID}'
        )"""
    )
    parts.append(
        f"""EXISTS (
            SELECT 1
            FROM {_served_sections(schema, "nss")}
            WHERE nss.agreement_uuid = {agreement_expr}
              AND TRIM(nss.section_title) REGEXP :notices_title_re
        )"""
    )
    return "(" + " OR ".join(parts) + ")"


@dataclass(frozen=True)
class NoticesSection:
    agreement_uuid: str
    section_uuid: str
    section_title: str
    xml_content: str
    source: str


def fetch_notices_sections(
    conn: Connection, schema: str, agreement_uuids: Sequence[str]
) -> dict[str, list[NoticesSection]]:
    """The notices sections of each agreement's served sections, from the first source that has one.

    Keys are agreement uuids as stored; an agreement with no notices section is absent.
    Sections are in reading order.
    """
    if not agreement_uuids:
        return {}
    taxonomy_tables = taxonomy_label_tables_present(conn, schema)
    taxonomy_flag = (
        f"""EXISTS (
            SELECT 1 FROM {schema}.section_taxonomy_labels ntl
            WHERE ntl.section_uuid = s.section_uuid
              AND ntl.agreement_uuid = s.agreement_uuid
              AND ntl.concept_id = '{NOTICES_CONCEPT_ID}'
              AND ntl.superseded_by IS NULL
        )"""
        if taxonomy_tables
        else "0"
    )
    legacy_flag = f"""EXISTS (
            SELECT 1 FROM {schema}.latest_sections_search_standard_ids nlssi
            WHERE nlssi.section_uuid = s.section_uuid
              AND nlssi.agreement_uuid = s.agreement_uuid
              AND nlssi.standard_id = '{LEGACY_NOTICES_STANDARD_ID}'
        )"""
    query = text(
        f"""
        SELECT * FROM (
            SELECT
                s.agreement_uuid,
                s.section_uuid,
                s.section_title,
                s.xml_content,
                s.article_order,
                s.section_order,
                {taxonomy_flag} AS is_taxonomy,
                {legacy_flag} AS is_legacy,
                (TRIM(s.section_title) REGEXP :notices_title_re) AS is_title
            FROM {_served_sections(schema, "s")}
            WHERE s.agreement_uuid IN :auuids
        ) c
        WHERE c.is_taxonomy OR c.is_legacy OR c.is_title
        ORDER BY c.agreement_uuid, c.article_order, c.section_order, c.section_uuid
        """
    ).bindparams(bindparam("auuids", expanding=True))
    by_source: dict[str, dict[str, list[NoticesSection]]] = {}
    rows = conn.execute(
        query, {"auuids": tuple(sorted(set(agreement_uuids))), "notices_title_re": NOTICES_TITLE_SQL_PARAM}
    ).mappings().fetchall()
    for row in rows:
        flags = {
            SOURCE_TAXONOMY: bool(row["is_taxonomy"]),
            SOURCE_LEGACY: bool(row["is_legacy"]),
            SOURCE_TITLE: bool(row["is_title"]),
        }
        agreement_uuid = str(row["agreement_uuid"])
        for source in _SOURCE_ORDER:
            if flags[source]:
                by_source.setdefault(agreement_uuid, {}).setdefault(source, []).append(
                    NoticesSection(
                        agreement_uuid=agreement_uuid,
                        section_uuid=str(row["section_uuid"]),
                        section_title=str(row["section_title"] or ""),
                        xml_content=str(row["xml_content"] or ""),
                        source=source,
                    )
                )
    return {agreement_uuid: pick_notices_sections(found) for agreement_uuid, found in by_source.items()}


def pick_notices_sections(found: dict[str, list[NoticesSection]]) -> list[NoticesSection]:
    """The sections of the first source, in source order, that found any."""
    for source in _SOURCE_ORDER:
        if found.get(source):
            return found[source]
    return []


def notices_query_params() -> dict[str, Any]:
    return {"notices_title_re": NOTICES_TITLE_SQL_PARAM}
