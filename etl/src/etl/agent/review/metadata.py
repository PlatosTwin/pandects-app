"""Review contract `metadata`: deal parties, deal type, counsel and signing date from the agreement text.

Stands in for the billed offline step of `tx_metadata_asset` (offline mode):
the metadata request (target, acquirer, deal_type) and the counsel request
(target_counsel, acquirer_counsel). The paid web-search mode is the
`deal-details` contract, which Claude agents run in every ingest.

Takes    an agreement whose latest XML is verified and that the offline asset
         would select for at least one of its two requests:
         - metadata: `target`, `acquirer` or `deal_type` IS NULL, `gated = 0`,
           `paginated` is 1 or NULL, and a front_matter or body page has text
           (`_build_offline_metadata_lines`);
         - counsel: `target_counsel` or `acquirer_counsel` IS NULL, the
           taxonomy index (`latest_sections_search_standard_ids`) holds a
           counsel (notices) section, and no body page was re-tagged after the
           latest XML was built (`_build_offline_counsel_lines`). The asset
           also needs `target` and `acquirer` set before it asks for counsel;
           here the judge reads both at once, so that condition is dropped.
         "Empty" means NULL, as in the asset: its COALESCE writers never fill
         a field that holds ''.
Input    in/<uuid>.md      header (uuid, filing date, URL, empty fields), the
                           first page and the first two body pages, and the
                           notices section(s), where counsel is named
Output   out/<uuid>.json   {"target", "acquirer", "deal_type", "target_counsel",
                            "acquirer_counsel", "agreement_date", "notes"};
                           an optional "agreement_uuid" must match the file name
Apply    the asset's own offline UPDATE statements (COALESCE: fill only NULL
         fields, never overwrite), `announce_date` from `agreement_date` when
         it is NULL and the date is 0 to 400 days before the filing date, the
         asset's `latest_sections_search` refresh, and the asset's counsel
         mapping sync (`agreement_counsel`, `counsel`), all in one transaction
         per agreement. Apply rechecks the selection rules against the
         database: it writes target, acquirer, deal_type and announce_date
         only while the agreement qualifies for the metadata request, and the
         counsel fields only while it qualifies for the counsel request.
         `agent_review_log` holds one row per agreement with the old and new
         values of the `agreements` columns that changed. The counsel mapping
         rows (`counsel`, `agreement_counsel`) and the `latest_sections_search`
         refresh are derived writes and are not logged row by row: both are
         rebuilt from `agreements`. Afterwards `python -m etl.agent refresh
         --apply` recomputes the summary tables (a command, not a step, so
         `next_steps` is empty).
"""
# pyright: reportAny=false, reportExplicitAny=false, reportPrivateUsage=false

from __future__ import annotations

import html
import json
import re
from collections.abc import Generator, Mapping, Sequence
from contextlib import contextmanager
from datetime import date, datetime
from typing import Any, cast

from sqlalchemy import bindparam, text
from sqlalchemy.engine import Connection

from etl.agent.review.base import (
    Contract,
    Printer,
    ReviewDir,
    ReviewLog,
    SkipApply,
    problems,
    write_json,
)
from etl.agent.runtime import Runtime
from etl.agent.state import chunked, fetch_states, not_in_pipeline_reason, verified_xml_reason
from etl.domain.counsel import split_counsel_names
from etl.domain.i_tx_metadata_offline import (
    build_offline_counsel_update_params,
    build_offline_update_params,
    parse_offline_counsel_response_text,
    parse_offline_tx_metadata_response_text,
)
from etl.domain.i_tx_metadata_schema import DEAL_TYPE_ALLOWED
from etl.utils.latest_sections_search import refresh_latest_sections_search

METADATA_FIELDS = ("target", "acquirer", "deal_type")
COUNSEL_FIELDS = ("target_counsel", "acquirer_counsel")
FIELDS = METADATA_FIELDS + COUNSEL_FIELDS
OUTPUT_KEYS = (*FIELDS, "agreement_date")
OPTIONAL_KEYS = ("notes", "agreement_uuid")
# counsel.canonical_name is varchar(512); the counsel sync splits a value into firms.
COUNSEL_FIRM_MAX_CHARS = 512
COUNSEL_MAX_FIRMS = 8
# Values that mean "not found". The judge writes null instead.
PLACEHOLDERS = frozenset(
    {"n/a", "na", "none", "null", "unknown", "not stated", "not applicable", "in-house", "-", "tbd"}
)
# agreements.target and agreements.acquirer are varchar(2048).
NAME_MAX_CHARS = 2048
ANNOUNCE_WINDOW_DAYS = 400
PAGE_CHARS = 5000
SECTION_CHARS = 6000
MAX_NOTICE_SECTIONS = 3
PREPARE_CHUNK = 50
_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_TAG_RE = re.compile(r"<[^>]+>")
_WS_RE = re.compile(r"\s+")
# A notices section by its title: "Notices", "Section 8.7 Notices.", "(d) Notice", "Communications".
# Not "Notice of Certain Events" or "... Third-Party Communications", which are covenants.
_NOTICE_TITLE_RE = re.compile(
    r"^\W*(?:(?:section|article)\s+)?(?:\d+(?:\.\d+)*\.?|\(?[a-z]\)|[ivx]+\.)?\s*"
    + r"(?:notices?\b(?!\s+of\b)|communications\b)",
    re.IGNORECASE,
)


BRIEF = """# Brief: extract deal parties, deal type, counsel and signing date from M&A agreement text

You stand in for the pipeline's offline deal-metadata step. Use ONLY the text in the input file:
no web search, no outside knowledge, no database access.

## Files
- `in/<uuid>.md`: one agreement. The header gives the filing date and the fields that are empty now.
  Then come the first page, the first two body pages, and the notices section or sections.
- Write `out/<uuid>.json` for each input file. Work one agreement at a time and write its file
  before you start the next.

## What to write
One JSON object with these keys. Every value is a string or null:
```json
{"agreement_uuid": "<the uuid of the file name>",
 "target": "Main Street Financial Services Corp.",
 "acquirer": "First Community Bankshares, Inc.",
 "deal_type": "merger",
 "target_counsel": "Dinsmore & Shohl LLP",
 "acquirer_counsel": "Bowles Rice LLP",
 "agreement_date": "2026-10-27",
 "notes": "one short quote for the parties and one for each counsel; anything unusual"}
```
Fill every key, also for fields that are already set: the apply step only fills empty fields
and never overwrites a stored value. A null is better than a wrong value.
- `agreement_uuid` is optional but recommended: when present it must equal the uuid of the file name,
  so a file written under the wrong name is caught.
- Null is the only way to say "not found". Never write a placeholder such as "N/A", "none",
  "unknown", "not stated", "in-house", "-" or "TBD": validation rejects it.

## Fields
1. `target`: the full legal or customary name of the company being acquired. Use null if the text
   does not state it clearly. For an asset sale or carve-out, the target is the business or company
   sold when the agreement names one; otherwise the seller whose assets are sold. When one agreement
   buys several separately named companies, list all of them, joined by "; ".
2. `acquirer`: the full legal or customary name of the buying party. Use the parent, not a merger sub.
   Use null if the text does not state it clearly.
3. `deal_type`: exactly one of {{DEAL_TYPES}}, or null if unclear.
   A purchase of LLC units or membership interests is "membership_interest_purchase". A purchase of
   shares is "stock_acquisition". A tender or exchange offer followed by a back-end merger is
   "tender_offer". A one-step merger is "merger".
4. `target_counsel`: the law firm that represents the target, seller or company being acquired.
5. `acquirer_counsel`: the law firm that represents the acquirer, buyer or parent.
6. `agreement_date`: the "dated as of" date of the agreement as YYYY-MM-DD, or null when the text
   leaves the date blank or does not state it. The pipeline uses it as the announcement date only
   when it is 0 to 400 days before the filing date.
7. `notes`: optional. Short evidence quotes, and anything unusual.
8. `agreement_uuid`: optional, recommended. The uuid of the file name.

## The owner's rules
- Use what is printed. Never infer, derive or invent a name. Keep the printed legal form
  (Inc., LLC, Corp.).
- Names at signing: use the names the agreement prints, not a later name of the company.
- The acquirer is the buying party printed in the agreement. Use a parent only when the agreement
  names it as a party (for example "Buyer Parent"). A parent printed only as a guarantor, in an
  ownership sentence, in a notice or c/o line, or in a joinder is not the acquirer.
- De-SPAC: in a business combination with a SPAC, a new holding company (often "Pubco" or "Holdco")
  and merger subs, the acquirer is the SPAC itself: the party with the trust account, usually
  defined as the "Purchaser" or "SPAC" and usually named "... Acquisition Corp.". It is NOT the new
  holding company and NOT a merger sub. The operating company is the target.
- Counsel comes only from the notices section: the firms in the "with a copy to" lines of each
  party. Give the firm name as printed, without lawyers' names, addresses or "Attention" lines.
  An in-house legal department is not a law firm. Null if the notices text does not show a firm.
- When a side has two or more firms, give all of them, joined by "; ". Do not drop the second firm.
- Each firm is one firm. Do not merge two firms into one name, and do not split one firm.
  Write the firm as printed; the pipeline folds spelling variants and offices of one firm later.

## Check your work
`python -m etl.agent review metadata validate --dir <this folder>` lists every problem.
"""


def _brief() -> str:
    return BRIEF.replace("{{DEAL_TYPES}}", ", ".join(f'"{t}"' for t in DEAL_TYPE_ALLOWED))


def _clean_text(value: str | None) -> str:
    return _WS_RE.sub(" ", html.unescape(_TAG_RE.sub(" ", value or ""))).strip()


def _is_null(value: Any) -> bool:
    return value is None


def _as_date(value: Any) -> date | None:
    if value is None:
        return None
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    return date.fromisoformat(str(value)[:10])


def _flags_sql(schema: str, *, scoped: bool, backlog: bool) -> str:
    """One row per agreement with the conditions of the asset's two offline selections."""
    from etl.defs.i_tx_metadata_asset import COUNSEL_SECTION_STANDARD_ID

    where: list[str] = []
    if scoped:
        where.append("a.agreement_uuid IN :auuids")
    if backlog:
        where.append("x.agreement_uuid IS NOT NULL")
        where.append(
            "(a.target IS NULL OR a.acquirer IS NULL OR a.deal_type IS NULL "
            + "OR a.target_counsel IS NULL OR a.acquirer_counsel IS NULL)"
        )
    where_sql = ("WHERE " + " AND ".join(where)) if where else ""
    return f"""
        SELECT
            a.agreement_uuid,
            a.filing_date,
            (x.agreement_uuid IS NOT NULL) AS has_verified_xml,
            (a.target IS NULL OR a.acquirer IS NULL OR a.deal_type IS NULL) AS metadata_missing,
            (a.gated = 0 AND (a.paginated = 1 OR a.paginated IS NULL)) AS metadata_gate_ok,
            EXISTS (
                SELECT 1
                FROM {schema}.pages p
                LEFT JOIN {schema}.tagged_outputs t ON t.page_uuid = p.page_uuid
                WHERE p.agreement_uuid = a.agreement_uuid
                  AND COALESCE(p.gold_label, p.source_page_type) IN ('front_matter', 'body')
                  AND TRIM(COALESCE(t.tagged_text_gold, t.tagged_text_corrected, t.tagged_text,
                                    p.processed_page_content, '')) <> ''
            ) AS has_page_text,
            (a.target_counsel IS NULL OR a.acquirer_counsel IS NULL) AS counsel_missing,
            EXISTS (
                SELECT 1
                FROM {schema}.latest_sections_search_standard_ids lssi
                WHERE lssi.agreement_uuid = a.agreement_uuid
                  AND lssi.standard_id = '{COUNSEL_SECTION_STANDARD_ID}'
            ) AS has_counsel_section,
            EXISTS (
                SELECT 1
                FROM {schema}.pages p
                JOIN {schema}.tagged_outputs t ON t.page_uuid = p.page_uuid
                WHERE p.agreement_uuid = a.agreement_uuid
                  AND COALESCE(p.gold_label, p.source_page_type) = 'body'
                  AND x.created_date IS NOT NULL
                  AND t.updated_date > x.created_date
            ) AS has_stale_tags
        FROM {schema}.agreements a
        LEFT JOIN {schema}.xml x
          ON x.agreement_uuid = a.agreement_uuid
         AND x.latest = 1
         AND x.status = 'verified'
        {where_sql}
        """


def _needs(row: dict[str, Any]) -> tuple[bool, bool]:
    """(needs metadata, needs counsel) by the asset's selection rules."""
    if not row.get("has_verified_xml"):
        return False, False
    needs_metadata = bool(row["metadata_missing"]) and bool(row["metadata_gate_ok"]) and bool(row["has_page_text"])
    needs_counsel = bool(row["counsel_missing"]) and bool(row["has_counsel_section"]) and not row["has_stale_tags"]
    return needs_metadata, needs_counsel


def _flag_rows(conn: Connection, schema: str, agreement_uuids: Sequence[str] | None) -> dict[str, dict[str, Any]]:
    if agreement_uuids is None:
        rows = conn.execute(text(_flags_sql(schema, scoped=False, backlog=True))).mappings().fetchall()
        return {str(r["agreement_uuid"]).lower(): dict(r) for r in rows}
    query = text(_flags_sql(schema, scoped=True, backlog=False)).bindparams(bindparam("auuids", expanding=True))
    found: dict[str, dict[str, Any]] = {}
    for chunk in chunked(sorted({u.lower() for u in agreement_uuids})):
        for r in conn.execute(query, {"auuids": tuple(chunk)}).mappings().fetchall():
            found[str(r["agreement_uuid"]).lower()] = dict(r)
    return found


def _skip_reason(row: dict[str, Any]) -> str:
    """Why an agreement with a verified latest XML is not taken."""
    parts: list[str] = []
    if row["metadata_missing"]:
        if not row["metadata_gate_ok"]:
            parts.append("target, acquirer or deal_type is empty, but the agreement is gated or not paginated")
        elif not row["has_page_text"]:
            parts.append("target, acquirer or deal_type is empty, but no front_matter or body page has text")
    if row["counsel_missing"]:
        if not row["has_counsel_section"]:
            parts.append(
                "a counsel field is empty, but the taxonomy index has no notices (counsel) section: "
                + "run the taxonomy step first"
            )
        elif row["has_stale_tags"]:
            parts.append("a counsel field is empty, but body pages were re-tagged after the latest XML: rebuild it first")
    if not parts:
        return "target, acquirer, deal_type and both counsel fields are already set"
    return "; ".join(parts)


class _ConnectionAsEngine:
    """Lets an engine-based pipeline helper run inside an open transaction.

    `begin()` yields the caller's connection and neither commits nor rolls
    back, so the helper's writes commit or roll back with the caller's.
    """

    def __init__(self, conn: Connection) -> None:
        self.conn: Connection = conn

    @contextmanager
    def begin(self) -> Generator[Connection]:
        yield self.conn

    @contextmanager
    def connect(self) -> Generator[Connection]:
        yield self.conn


class MetadataContract(Contract):
    name = "metadata"
    summary = "Deal parties, deal type, counsel and signing date from the agreement's opening pages and notices."
    gate = None
    next_steps = ()
    has_billed_provider = True

    # ---- selection -------------------------------------------------------

    def backlog(self, conn: Connection, schema: str) -> list[str]:
        rows = _flag_rows(conn, schema, None)
        return sorted(u for u, row in rows.items() if any(_needs(row)))

    def eligible(self, conn: Connection, schema: str, agreement_uuids: Sequence[str] | None) -> dict[str, str]:
        # Rows are looked up in lower case; reasons are keyed by the uuid as the caller gave it.
        given = list(dict.fromkeys(agreement_uuids or ()))
        rows = _flag_rows(conn, schema, given)
        skipped: dict[str, str] = {}
        need_state: list[str] = []
        for u in given:
            row = rows.get(u.lower())
            if row is None or not row["has_verified_xml"]:
                need_state.append(u)
            elif not any(_needs(row)):
                skipped[u] = _skip_reason(row)
        states = fetch_states(conn, schema, need_state) if need_state else {}
        for u in need_state:
            state = states[u.lower()]
            reason = not_in_pipeline_reason(state)
            skipped[u] = reason if reason is not None else verified_xml_reason(state)
        return skipped

    # ---- prepare -----------------------------------------------------------

    def _fetch_agreements(self, conn: Connection, schema: str, uuids: list[str]) -> dict[str, dict[str, Any]]:
        query = text(
            f"""
            SELECT agreement_uuid, url, filing_date, announce_date,
                   target, acquirer, deal_type, target_counsel, acquirer_counsel
            FROM {schema}.agreements
            WHERE agreement_uuid IN :auuids
            """
        ).bindparams(bindparam("auuids", expanding=True))
        rows = conn.execute(query, {"auuids": tuple(uuids)}).mappings().fetchall()
        return {str(r["agreement_uuid"]).lower(): dict(r) for r in rows}

    def _fetch_pages(self, conn: Connection, schema: str, uuids: list[str]) -> dict[str, list[dict[str, Any]]]:
        """The first page and the first two body pages of each agreement."""
        query = text(
            f"""
            SELECT agreement_uuid, page_order, label, processed_page_content
            FROM (
                SELECT
                    p.agreement_uuid,
                    p.page_order,
                    COALESCE(p.gold_label, p.source_page_type) AS label,
                    p.processed_page_content,
                    ROW_NUMBER() OVER (
                        PARTITION BY p.agreement_uuid, (COALESCE(p.gold_label, p.source_page_type) = 'body')
                        ORDER BY p.page_order
                    ) AS rn,
                    MIN(p.page_order) OVER (PARTITION BY p.agreement_uuid) AS first_order
                FROM {schema}.pages p
                WHERE p.agreement_uuid IN :auuids
            ) ranked
            WHERE page_order = first_order OR (label = 'body' AND rn <= 2)
            ORDER BY agreement_uuid, page_order
            """
        ).bindparams(bindparam("auuids", expanding=True))
        pages: dict[str, list[dict[str, Any]]] = {}
        for r in conn.execute(query, {"auuids": tuple(uuids)}).mappings().fetchall():
            pages.setdefault(str(r["agreement_uuid"]).lower(), []).append(dict(r))
        return pages

    def _fetch_notices(self, conn: Connection, schema: str, uuids: list[str]) -> dict[str, list[dict[str, Any]]]:
        """Notices sections of the latest verified XML: the asset's counsel section, or a notices title."""
        from etl.defs.i_tx_metadata_asset import COUNSEL_SECTION_STANDARD_ID

        query = text(
            f"""
            SELECT
                s.agreement_uuid,
                s.section_uuid,
                s.section_title,
                s.xml_content,
                EXISTS (
                    SELECT 1
                    FROM {schema}.latest_sections_search_standard_ids lssi
                    WHERE lssi.section_uuid = s.section_uuid
                      AND lssi.agreement_uuid = s.agreement_uuid
                      AND lssi.standard_id = :counsel_standard_id
                ) AS is_counsel_section
            FROM {schema}.sections s
            JOIN {schema}.xml x
              ON x.agreement_uuid = s.agreement_uuid
             AND x.version = s.xml_version
             AND x.latest = 1
             AND x.status = 'verified'
            WHERE s.agreement_uuid IN :auuids
              AND (
                    EXISTS (
                        SELECT 1
                        FROM {schema}.latest_sections_search_standard_ids lssi
                        WHERE lssi.section_uuid = s.section_uuid
                          AND lssi.agreement_uuid = s.agreement_uuid
                          AND lssi.standard_id = :counsel_standard_id
                    )
                    OR LOWER(s.section_title) LIKE '%notice%'
                    OR LOWER(s.section_title) LIKE '%communications%'
              )
            ORDER BY s.agreement_uuid, s.article_order, s.section_order
            """
        ).bindparams(bindparam("auuids", expanding=True))
        notices: dict[str, list[dict[str, Any]]] = {}
        params = {"auuids": tuple(uuids), "counsel_standard_id": COUNSEL_SECTION_STANDARD_ID}
        for r in conn.execute(query, params).mappings().fetchall():
            title = _clean_text(cast("str | None", r["section_title"]))
            if not r["is_counsel_section"] and not _NOTICE_TITLE_RE.match(title):
                continue
            body = _clean_text(cast("str | None", r["xml_content"]))
            if not body:
                continue
            found = notices.setdefault(str(r["agreement_uuid"]).lower(), [])
            if len(found) < MAX_NOTICE_SECTIONS:
                found.append({"title": title, "text": body})
        return notices

    def prepare(
        self, runtime: Runtime, conn: Connection, agreement_uuids: list[str], rdir: ReviewDir, emit: Printer
    ) -> dict[str, Any]:
        schema = runtime.db.database
        _ = rdir.brief_path.write_text(_brief())
        flags = _flag_rows(conn, schema, agreement_uuids)
        items: dict[str, Any] = {}
        total = len(agreement_uuids)
        emit(f"PROGRESS review_metadata_prepare 0/{total}")
        done = 0
        for chunk in chunked(agreement_uuids, PREPARE_CHUNK):
            agreements = self._fetch_agreements(conn, schema, chunk)
            pages = self._fetch_pages(conn, schema, chunk)
            notices = self._fetch_notices(conn, schema, chunk)
            for agreement_uuid in chunk:
                row = agreements[agreement_uuid]
                needs_metadata, needs_counsel = _needs(flags[agreement_uuid])
                filing = _as_date(row["filing_date"])
                empty = [f for f in FIELDS if _is_null(row[f])]
                lines = [
                    f"# {agreement_uuid}",
                    f"filed {filing.isoformat() if filing else 'unknown'} | {row['url'] or 'no URL'}",
                    f"empty now: {', '.join(empty) if empty else 'none'}"
                    + ("; announce_date" if row["announce_date"] is None else ""),
                    "",
                ]
                for page in pages.get(agreement_uuid, []):
                    lines += [
                        f"## page {page['page_order']} ({page['label']})",
                        str(page["processed_page_content"] or "")[:PAGE_CHARS],
                        "",
                    ]
                agreement_notices = notices.get(agreement_uuid, [])
                for section in agreement_notices:
                    lines += [f"## section: {section['title']}", section["text"][:SECTION_CHARS], ""]
                if not agreement_notices:
                    lines += ["## section: (no notices section found)", ""]
                _ = rdir.input_path(agreement_uuid).write_text("\n".join(lines))
                items[agreement_uuid] = {
                    "filing_date": filing.isoformat() if filing else None,
                    "empty_fields": empty,
                    "announce_date_empty": row["announce_date"] is None,
                    "needs_metadata": needs_metadata,
                    "needs_counsel": needs_counsel,
                    "notice_sections": len(agreement_notices),
                }
            done += len(chunk)
            emit(f"PROGRESS review_metadata_prepare {done}/{total}")
        return {"items": items}

    # ---- validate ------------------------------------------------------------

    def validate_one(self, agreement_uuid: str, output: Any, manifest: dict[str, Any]) -> tuple[Any, list[str]]:
        item = manifest["items"][agreement_uuid]
        if not isinstance(output, dict):
            raise problems(["the file must hold one JSON object"])
        obj = cast("dict[str, Any]", output)
        errors: list[str] = []
        notes: list[str] = []
        if missing := [k for k in OUTPUT_KEYS if k not in obj]:
            errors.append(f"missing keys: {', '.join(missing)}")
        if extra := sorted(k for k in obj if k not in OUTPUT_KEYS and k not in OPTIONAL_KEYS):
            errors.append(f"unknown keys: {', '.join(extra)}")
        values: dict[str, str | None] = {}
        for key in (*OUTPUT_KEYS, *OPTIONAL_KEYS):
            value = obj.get(key)
            if value is not None and not isinstance(value, str):
                errors.append(f"{key}: must be a string or null, not {type(value).__name__}")
                continue
            if isinstance(value, str) and value != value.strip():
                notes.append(f"{key}: removed spaces at the start or end")
            values[key] = value.strip() if isinstance(value, str) and value.strip() else None
        if (given_uuid := values.get("agreement_uuid")) is not None and given_uuid.lower() != agreement_uuid.lower():
            errors.append(f"agreement_uuid {given_uuid!r} does not match the file name {agreement_uuid!r}")
        for key in OUTPUT_KEYS:
            if (value := values.get(key)) is not None and value.lower() in PLACEHOLDERS:
                errors.append(f"{key}: {value!r} is a placeholder; write null when the text does not show a value")
        for key in ("target", "acquirer"):
            if (value := values.get(key)) is not None and len(value) > NAME_MAX_CHARS:
                errors.append(f"{key}: {len(value)} characters, the column holds {NAME_MAX_CHARS}")
        for key in COUNSEL_FIELDS:
            if (value := values.get(key)) is None:
                continue
            firms = split_counsel_names(value)
            if len(firms) > COUNSEL_MAX_FIRMS:
                errors.append(f"{key}: {len(firms)} firms, the limit is {COUNSEL_MAX_FIRMS}")
            if long := [f for f in firms if len(f) > COUNSEL_FIRM_MAX_CHARS]:
                errors.append(
                    f"{key}: a firm name of {len(long[0])} characters, the limit is {COUNSEL_FIRM_MAX_CHARS}"
                )
            if junk := [f for f in firms if f.strip().lower() in PLACEHOLDERS]:
                errors.append(f"{key}: {junk[0]!r} is a placeholder; write null when no firm is shown")
        if errors:
            raise problems(errors)

        # The pipeline's own parsers and parameter builders: what they reject, this rejects.
        try:
            parsed_meta = parse_offline_tx_metadata_response_text(
                json.dumps({k: values[k] for k in METADATA_FIELDS})
            )
            meta_params = build_offline_update_params(agreement_uuid=agreement_uuid, parsed=parsed_meta)
        except (TypeError, ValueError) as exc:
            errors.append(f"metadata: {exc}")
            meta_params = {}
        counsel_params: Mapping[str, object]
        try:
            parsed_counsel = parse_offline_counsel_response_text(json.dumps({k: values[k] for k in COUNSEL_FIELDS}))
            counsel_params = build_offline_counsel_update_params(agreement_uuid=agreement_uuid, parsed=parsed_counsel)
        except (TypeError, ValueError) as exc:
            errors.append(f"counsel: {exc}")
            counsel_params = {}

        agreement_date = values["agreement_date"]
        if agreement_date is not None:
            try:
                if not _DATE_RE.match(agreement_date):
                    raise ValueError("not YYYY-MM-DD")
                signed = date.fromisoformat(agreement_date)
            except ValueError as exc:
                errors.append(f"agreement_date: {agreement_date!r} is not a date in the form YYYY-MM-DD ({exc})")
            else:
                filing = _as_date(item.get("filing_date"))
                if filing is None:
                    notes.append("agreement_date will not be used: the agreement has no filing date")
                elif not 0 <= (filing - signed).days <= ANNOUNCE_WINDOW_DAYS:
                    notes.append(
                        f"agreement_date {agreement_date} is {(filing - signed).days} days before the filing date "
                        + f"{filing.isoformat()}, outside 0 to {ANNOUNCE_WINDOW_DAYS}: it will not be used"
                    )
        if errors:
            raise problems(errors)

        empty = set(item.get("empty_fields", []))
        ignored = [f for f in FIELDS if values[f] is not None and f not in empty]
        if ignored:
            notes.append(f"already set, not used: {', '.join(ignored)}")
        for group, fields, flag in (
            ("metadata", METADATA_FIELDS, "needs_metadata"),
            ("counsel", COUNSEL_FIELDS, "needs_counsel"),
        ):
            unused = [f for f in fields if values[f] is not None and f in empty]
            if unused and not item.get(flag, True):
                notes.append(
                    f"not used: {', '.join(unused)} (the agreement was not selected for the {group} request)"
                )
        judgment = {
            "metadata": {k: meta_params[k] for k in METADATA_FIELDS},
            "counsel": {k: counsel_params[k] for k in COUNSEL_FIELDS},
            "agreement_date": agreement_date,
        }
        return judgment, notes

    # ---- apply ---------------------------------------------------------------

    def _current(self, conn: Connection, schema: str, agreement_uuid: str, *, lock: bool) -> dict[str, Any]:
        query = text(
            f"""
            SELECT agreement_uuid, filing_date, announce_date,
                   target, acquirer, deal_type, target_counsel, acquirer_counsel
            FROM {schema}.agreements
            WHERE agreement_uuid = :uuid
            {"FOR UPDATE" if lock else ""}
            """
        )
        row = conn.execute(query, {"uuid": agreement_uuid}).mappings().first()
        if row is None:
            raise SkipApply("the agreement no longer exists")
        return dict(row)

    def _plan(
        self, conn: Connection, schema: str, agreement_uuid: str, judgment: dict[str, Any], *, lock: bool
    ) -> tuple[tuple[bool, bool], dict[str, Any], dict[str, Any]]:
        """((metadata allowed, counsel allowed), before, after) for the columns that would change.

        The selection rules are rechecked against the database now: the metadata
        columns and announce_date are written only while the agreement qualifies
        for the metadata request, the counsel columns only while it qualifies for
        the counsel request. Raises `SkipApply` when nothing would change.
        """
        current = self._current(conn, schema, agreement_uuid, lock=lock)
        row = _flag_rows(conn, schema, [agreement_uuid]).get(agreement_uuid.lower())
        allowed = _needs(row) if row is not None else (False, False)
        writable = (METADATA_FIELDS if allowed[0] else ()) + (COUNSEL_FIELDS if allowed[1] else ())
        before: dict[str, Any] = {}
        after: dict[str, Any] = {}
        proposed = {**judgment["metadata"], **judgment["counsel"]}
        for column in writable:
            # COALESCE(column, :value): only a NULL column takes a value.
            if current[column] is None and proposed[column] is not None:
                before[column] = None
                after[column] = proposed[column]
        announce = self._announce_date(current, judgment) if allowed[0] else None
        if announce is not None:
            before["announce_date"] = None
            after["announce_date"] = announce.isoformat()
        if not after:
            if all(current[c] is not None for c in FIELDS):
                raise SkipApply("all fields already set")
            if not any(allowed):
                raise SkipApply("the agreement no longer qualifies for the metadata or counsel request")
            raise SkipApply("all fields already set or left null by the judgment")
        return allowed, before, after

    def _announce_date(self, current: dict[str, Any], judgment: dict[str, Any]) -> date | None:
        """The agreement date, when announce_date is empty and the date is 0 to 400 days before filing."""
        if current["announce_date"] is not None or judgment["agreement_date"] is None:
            return None
        filing = _as_date(current["filing_date"])
        signed = date.fromisoformat(judgment["agreement_date"])
        if filing is None or not 0 <= (filing - signed).days <= ANNOUNCE_WINDOW_DAYS:
            return None
        return signed

    def check_one(
        self, runtime: Runtime, conn: Connection, agreement_uuid: str, judgment: Any, manifest: dict[str, Any]
    ) -> str:
        _, _, after = self._plan(conn, runtime.db.database, agreement_uuid, judgment, lock=False)
        return f"would set {', '.join(after)}"

    def apply_one(
        self,
        runtime: Runtime,
        conn: Connection,
        agreement_uuid: str,
        judgment: Any,
        manifest: dict[str, Any],
        log: ReviewLog,
    ) -> str:
        from etl.defs.i_tx_metadata_asset import (
            _counsel_offline_update_sql,
            _metadata_offline_update_sql,
            _sync_counsel_mappings,
        )

        schema = runtime.db.database
        agreements_table = f"{schema}.agreements"
        (metadata_allowed, counsel_allowed), before, after = self._plan(
            conn, schema, agreement_uuid, judgment, lock=True
        )
        log.record(
            agreement_uuid=agreement_uuid,
            target_table="agreements",
            target_key=agreement_uuid,
            action="fill_metadata",
            before=before,
            after=after,
        )
        changed = 0
        if metadata_allowed:
            meta = conn.execute(
                _metadata_offline_update_sql(agreements_table), {"uuid": agreement_uuid, **judgment["metadata"]}
            )
            changed += int(meta.rowcount or 0)
        if counsel_allowed:
            counsel = conn.execute(
                _counsel_offline_update_sql(agreements_table), {"uuid": agreement_uuid, **judgment["counsel"]}
            )
            changed += int(counsel.rowcount or 0)
        if "announce_date" in after:
            announce = conn.execute(
                text(
                    f"""
                    UPDATE {agreements_table}
                    SET announce_date = :announce_date
                    WHERE agreement_uuid = :uuid
                      AND announce_date IS NULL
                    """
                ),
                {"uuid": agreement_uuid, "announce_date": after["announce_date"]},
            )
            changed += int(announce.rowcount or 0)
        if changed:
            # As `_apply_offline_batch_output` does after a changed row.
            _ = refresh_latest_sections_search(conn, schema, [agreement_uuid])
        if any(c in after for c in COUNSEL_FIELDS):
            _sync_counsel_mappings(
                context=cast(Any, runtime.context),
                engine=_ConnectionAsEngine(conn),
                schema=schema,
                agreements_table=agreements_table,
                agreement_uuids=[agreement_uuid],
                log_prefix="review metadata apply (counsel)",
            )
        return f"set {', '.join(after)}"

    # ---- billed provider -----------------------------------------------------

    def billed_label(self, runtime: Runtime) -> str:
        """The provider label `judge_billed` records. Builds no client and reads nothing."""
        from etl.utils.llm_models import TX_METADATA_OFFLINE_MODEL

        _ = runtime
        return "billed:" + TX_METADATA_OFFLINE_MODEL

    def judge_billed(self, runtime: Runtime, rdir: ReviewDir, manifest: dict[str, Any], emit: Printer) -> str:
        """The asset's own offline prompts, one synchronous request each, same output files.

        The metadata prompt and its page text come from `_build_offline_metadata_lines`.
        The counsel prompt is `build_offline_counsel_request_body` over the asset's counsel
        section text, with the stored names or, when they are empty, the names the metadata
        request just gave. The pipeline's prompts do not ask for the agreement date, so
        `agreement_date` is always null here.
        """
        from etl.defs.i_tx_metadata_asset import (
            COUNSEL_SECTION_STANDARD_ID,
            _build_offline_metadata_lines,
            _oai_client,
        )
        from etl.domain.i_tx_metadata_offline import build_offline_counsel_request_body

        client = _oai_client()
        label = self.billed_label(runtime)
        model = label.removeprefix("billed:")
        schema = runtime.db.database
        engine = runtime.db.get_engine()
        pending = [u for u in sorted(manifest["items"]) if not rdir.output_path(u).exists()]
        emit(f"PROGRESS review_metadata_judge 0/{len(pending)}")
        if not pending:
            return label

        metadata_lines = {
            str(line["custom_id"]): line
            for line in _build_offline_metadata_lines(
                context=cast(Any, runtime.context),
                engine=engine,
                agreements_table=f"{schema}.agreements",
                pages_table=f"{schema}.pages",
                tagged_outputs_table=f"{schema}.tagged_outputs",
                batch_size=len(pending),
                target_agreement_uuids=pending,
                log_prefix="review metadata judge",
            )
        }
        names_q = text(
            f"SELECT agreement_uuid, target, acquirer FROM {schema}.agreements WHERE agreement_uuid IN :auuids"
        ).bindparams(bindparam("auuids", expanding=True))
        # The asset's counsel section query (`_build_offline_counsel_lines`).
        section_q = text(
            f"""
            SELECT lssi.agreement_uuid, lssi.section_uuid, s.xml_content
            FROM {schema}.latest_sections_search_standard_ids lssi
            JOIN {schema}.sections s
              ON s.section_uuid = lssi.section_uuid
             AND s.agreement_uuid = lssi.agreement_uuid
            JOIN {schema}.xml x
              ON x.agreement_uuid = s.agreement_uuid
             AND x.version = s.xml_version
             AND x.latest = 1
             AND x.status = 'verified'
            WHERE lssi.standard_id = :counsel_standard_id
              AND lssi.agreement_uuid IN :auuids
            ORDER BY lssi.agreement_uuid ASC, lssi.section_uuid ASC
            """
        ).bindparams(bindparam("auuids", expanding=True))
        names: dict[str, dict[str, Any]] = {}
        section_texts: dict[str, list[str]] = {}
        with engine.connect() as conn:
            for chunk in chunked(pending):
                for r in conn.execute(names_q, {"auuids": tuple(chunk)}).mappings().fetchall():
                    names[str(r["agreement_uuid"]).lower()] = dict(r)
                params = {"auuids": tuple(chunk), "counsel_standard_id": COUNSEL_SECTION_STANDARD_ID}
                for r in conn.execute(section_q, params).mappings().fetchall():
                    section_texts.setdefault(str(r["agreement_uuid"]).lower(), []).append(str(r["xml_content"] or ""))

        def ask(body: dict[str, Any]) -> str:
            response = client.responses.create(**body)
            raw_text = getattr(response, "output_text", None) or ""
            if not isinstance(raw_text, str):
                raise TypeError("output_text is not a string.")
            return raw_text

        written = 0
        for index, agreement_uuid in enumerate(pending, start=1):
            output: dict[str, Any] = {k: None for k in OUTPUT_KEYS}
            notes = [f"{label}, the pipeline's offline prompts"]
            try:
                line = metadata_lines.get(agreement_uuid)
                if line is not None:
                    output.update(parse_offline_tx_metadata_response_text(ask(line["body"])))
                stored = names.get(agreement_uuid, {})
                target = stored.get("target") or output["target"]
                acquirer = stored.get("acquirer") or output["acquirer"]
                section_text = "\n\n".join(section_texts.get(agreement_uuid, [])).strip()
                if manifest["items"][agreement_uuid].get("needs_counsel") and section_text and target and acquirer:
                    counsel_body = build_offline_counsel_request_body(
                        agreement_uuid,
                        section_text=section_text,
                        target_name=str(target),
                        acquirer_name=str(acquirer),
                        model=model,
                    )["body"]
                    output.update(parse_offline_counsel_response_text(ask(counsel_body)))
                elif manifest["items"][agreement_uuid].get("needs_counsel"):
                    notes.append("counsel not asked: no counsel section text, or no target and acquirer names")
            except (TypeError, ValueError, KeyError) as exc:
                emit(f"review_metadata_judge: {agreement_uuid}: parse error, no output written: {exc}")
                continue
            output["notes"] = "; ".join(notes)
            output["agreement_uuid"] = agreement_uuid
            write_json(rdir.output_path(agreement_uuid), output)
            written += 1
            emit(f"PROGRESS review_metadata_judge {index}/{len(pending)} written={written}")
        return label


CONTRACT = MetadataContract()

__all__ = ["BRIEF", "CONTRACT", "MetadataContract"]
