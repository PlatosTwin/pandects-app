"""Which invalid XML the AI repair stage sends to a model: full-page candidates and source-text verdicts.

`d_ai_repair_asset.py` builds the requests and owns the batches. This module only reads.
"""
# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false, reportAny=false, reportExplicitAny=false

import xml.etree.ElementTree as ET
from typing import Any

from sqlalchemy import text, bindparam
from sqlalchemy.engine import Connection

from etl.defs.resources import AIRepairAttemptPriority
from etl.domain.xml_hard_rules import (
    SECTION_NONSEQ_DETAIL_RE,
    XML_REASON_BODY_STARTS_NON_ARTICLE,
    XML_REASON_FIRST_ARTICLE_NOT_ONE,
    XML_REASON_SECTION_ARTICLE_MISMATCH,
    XML_REASON_SECTION_NON_SEQUENTIAL,
    XML_REASON_SECTION_TITLE_INVALID_NUMBERING,
    XML_REASON_TOO_MANY_EMPTY_ARTICLES,
    article_heading_first_page_uuid,
    article_number_from_title,
    extract_body_page_uuid_article_map,
    extract_toc_section_sequences,
    section_heading_first_page_uuid,
)
from etl.utils.pipeline_state_sql import (
    canonical_ai_repair_enqueue_queue_sql,
)


AI_REPAIR_ELIGIBLE_XML_REASON_CODES: tuple[str, ...] = (
    XML_REASON_BODY_STARTS_NON_ARTICLE,
    XML_REASON_FIRST_ARTICLE_NOT_ONE,
    XML_REASON_SECTION_TITLE_INVALID_NUMBERING,
    XML_REASON_SECTION_ARTICLE_MISMATCH,
    XML_REASON_SECTION_NON_SEQUENTIAL,
    XML_REASON_TOO_MANY_EMPTY_ARTICLES,
)
AI_REPAIR_SOURCE_VERDICT_XML_REASON_CODES: tuple[str, ...] = (
    XML_REASON_SECTION_NON_SEQUENTIAL,
    XML_REASON_SECTION_ARTICLE_MISMATCH,
)
SOURCE_VERDICT_MAX_FLAGGED_PAGES = 4
SOURCE_VERDICT_MAX_CONTEXT_PAGES = 9
SOURCE_VERDICT_FALLBACK_CONTEXT_RADIUS = 3


def _filing_date_desc_key(raw: object) -> tuple[int, int, int, int]:
    if raw is None:
        return (1, 0, 0, 0)
    value = str(raw).strip()
    if not value:
        return (1, 0, 0, 0)
    parts = value[:10].split("-")
    if len(parts) != 3 or not all(part.isdigit() for part in parts):
        raise ValueError(f"Invalid filing_date value for AI repair ordering: {raw!r}.")
    year, month, day = (int(part) for part in parts)
    return (0, -year, -month, -day)


def _full_request_id(page_uuid: str, xml_version: int) -> str:
    return f"{page_uuid}::full::{int(xml_version)}"


def _source_request_id(agreement_uuid: str, xml_version: int) -> str:
    return f"{agreement_uuid}::source::{int(xml_version)}"


def parse_source_request_id(request_id: str) -> tuple[str, int]:
    parts = request_id.split("::")
    if len(parts) != 3 or parts[1] != "source":
        raise ValueError(f"Invalid source verdict request_id: {request_id!r}")
    return parts[0], int(parts[2])


def fetch_candidate_page_reason_codes(
    conn: Connection,
    schema: str,
    *,
    page_uuids: list[str],
) -> dict[str, set[str]]:
    if not page_uuids:
        return {}
    rows = conn.execute(
        text(
            f"""
            SELECT
                r.page_uuid,
                r.reason_code
            FROM {schema}.xml_status_reasons r
            JOIN {schema}.xml x
                ON x.agreement_uuid = r.agreement_uuid
               AND x.version = r.xml_version
            WHERE x.latest = 1
              AND x.status = 'invalid'
              AND r.page_uuid IN :page_uuids
            """
        ).bindparams(bindparam("page_uuids", expanding=True)),
        {"page_uuids": page_uuids},
    ).mappings().fetchall()
    reason_codes_by_page_uuid: dict[str, set[str]] = {}
    for row in rows:
        page_uuid = str(row["page_uuid"])
        reason_code = str(row["reason_code"])
        reason_codes_by_page_uuid.setdefault(page_uuid, set()).add(reason_code)
    return reason_codes_by_page_uuid


def fetch_latest_xml_text_by_agreement(
    conn: Connection,
    schema: str,
    *,
    agreement_uuids: list[str],
) -> dict[str, str]:
    if not agreement_uuids:
        return {}
    rows = conn.execute(
        text(
            f"""
            SELECT agreement_uuid, xml
            FROM {schema}.xml
            WHERE latest = 1
              AND agreement_uuid IN :agreement_uuids
            """
        ).bindparams(bindparam("agreement_uuids", expanding=True)),
        {"agreement_uuids": agreement_uuids},
    ).mappings().fetchall()
    return {
        str(row["agreement_uuid"]): str(row.get("xml") or "")
        for row in rows
    }


def build_toc_context_for_page(page_uuid: str, xml_text: str) -> str | None:
    if not xml_text.strip():
        return None
    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError:
        return None
    article_nums = extract_body_page_uuid_article_map(root).get(page_uuid)
    if article_nums is None or len(article_nums) != 1:
        return None
    article_num = article_nums[0]
    toc_sections = extract_toc_section_sequences(root).get(article_num)
    if not toc_sections:
        return None
    toc_numbers = ", ".join(f"{article_num}.{section_num}" for section_num in toc_sections)
    return f"Article {article_num} TOC section numbering: {toc_numbers}"


def fetch_candidates(
    conn: Connection,
    schema: str,
    agreement_limit: int | None,
    target_agreement_uuids: list[str] | None = None,
    page_budget: int | None = None,
    attempt_priority: AIRepairAttemptPriority = AIRepairAttemptPriority.NOT_ATTEMPTED_FIRST,
    exclude_in_flight: bool = True,
) -> list[dict[str, Any]]:
    """
    Pull page-level AI-repair targets derived from invalid latest XML reasons.
    Targets come from xml_status_reasons.page_uuid rows and are ordered by
    configured attempted/not-attempted priority, then by whether the
    agreement has only section_non_sequential reasons, then by fewest
    unresolved target pages. When page_budget is set, selected agreements are
    capped by total unresolved target pages instead of agreement count.
    """
    pages_table = f"{schema}.pages"
    ai_repair_requests_table = f"{schema}.ai_repair_requests"
    if not AI_REPAIR_ELIGIBLE_XML_REASON_CODES:
        raise ValueError("AI repair eligible XML reason codes must not be empty.")

    blocked_statuses: tuple[str, ...]
    if exclude_in_flight:
        blocked_statuses = ("completed", "queued", "running")
    else:
        blocked_statuses = ("completed",)

    scoped_uuids = sorted(set(target_agreement_uuids or []))
    queue_sql = text(
        canonical_ai_repair_enqueue_queue_sql(schema, scoped=bool(scoped_uuids))
    ).bindparams(bindparam("reason_codes", expanding=True))
    params: dict[str, Any] = {
        "reason_codes": list(AI_REPAIR_ELIGIBLE_XML_REASON_CODES),
    }
    if scoped_uuids:
        queue_sql = queue_sql.bindparams(bindparam("agreement_uuids", expanding=True))
        params["agreement_uuids"] = scoped_uuids
    invalid_rows = conn.execute(queue_sql, params).mappings().fetchall()
    if not invalid_rows:
        return []

    xml_version_by_agreement: dict[str, int] = {}
    ai_repair_attempted_by_agreement: dict[str, int] = {}
    filing_date_by_agreement: dict[str, object] = {}
    page_uuids_by_agreement: dict[str, list[str]] = {}
    reason_codes_by_agreement: dict[str, set[str]] = {}
    request_ids: list[str] = []

    for row in invalid_rows:
        agreement_uuid = str(row["agreement_uuid"])
        xml_version = int(row["xml_version"])
        reason_code = str(row["reason_code"])
        attempted_raw = row.get("ai_repair_attempted")
        attempted = int(attempted_raw or 0)
        if attempted not in (0, 1):
            raise ValueError(
                f"Invalid ai_repair_attempted value for agreement {agreement_uuid}: {attempted_raw!r}."
            )
        page_uuid_raw = row.get("page_uuid")
        if page_uuid_raw is None:
            continue
        page_uuid = str(page_uuid_raw).strip()
        if not page_uuid:
            continue

        payload_version = xml_version_by_agreement.get(agreement_uuid)
        if payload_version is None:
            xml_version_by_agreement[agreement_uuid] = xml_version
            payload_version = xml_version
        elif payload_version != xml_version:
            raise ValueError(
                f"Multiple latest xml versions for agreement {agreement_uuid}: {payload_version} and {xml_version}."
            )
        payload_attempted = ai_repair_attempted_by_agreement.get(agreement_uuid)
        if payload_attempted is None:
            ai_repair_attempted_by_agreement[agreement_uuid] = attempted
        elif payload_attempted != attempted:
            raise ValueError(
                f"Inconsistent ai_repair_attempted values for agreement {agreement_uuid}: {payload_attempted} and {attempted}."
            )
        if agreement_uuid not in filing_date_by_agreement:
            filing_date_by_agreement[agreement_uuid] = row.get("filing_date")
        reason_codes_by_agreement.setdefault(agreement_uuid, set()).add(reason_code)

        page_uuids = page_uuids_by_agreement.setdefault(agreement_uuid, [])
        if page_uuid in page_uuids:
            continue
        page_uuids.append(page_uuid)
        req_id = _full_request_id(page_uuid, xml_version)
        request_ids.append(req_id)

    if not request_ids:
        return []

    existing_request_ids = set(
        str(v)
        for v in conn.execute(
            text(
                f"""
                SELECT request_id
                FROM {ai_repair_requests_table}
                WHERE request_id IN :rids
                  AND status IN :statuses
                """
            ).bindparams(
                bindparam("rids", expanding=True),
                bindparam("statuses", expanding=True),
            ),
            {"rids": request_ids, "statuses": list(blocked_statuses)},
        ).scalars().all()
    )
    completed_request_ids = set(
        str(v)
        for v in conn.execute(
            text(
                f"""
                SELECT request_id
                FROM {ai_repair_requests_table}
                WHERE request_id IN :rids
                  AND status = 'completed'
                """
            ).bindparams(bindparam("rids", expanding=True)),
            {"rids": request_ids},
        ).scalars().all()
    )

    unresolved_by_agreement: dict[str, tuple[int, int, int, int, object, list[str]]] = {}
    for agreement_uuid, page_uuids in page_uuids_by_agreement.items():
        attempted = int(ai_repair_attempted_by_agreement[agreement_uuid])
        xml_version = int(xml_version_by_agreement[agreement_uuid])
        reason_codes = reason_codes_by_agreement.get(agreement_uuid, set())
        section_non_sequential_only = int(
            bool(reason_codes)
            and reason_codes == {XML_REASON_SECTION_NON_SEQUENTIAL}
        )
        has_completed_requests = any(
            _full_request_id(page_uuid, xml_version) in completed_request_ids
            for page_uuid in page_uuids
        )
        unresolved_page_uuids: list[str] = []
        for page_uuid in page_uuids:
            req_id = _full_request_id(page_uuid, xml_version)
            if req_id in existing_request_ids:
                continue
            unresolved_page_uuids.append(page_uuid)
        if not unresolved_page_uuids:
            continue
        unresolved_by_agreement[agreement_uuid] = (
            attempted,
            section_non_sequential_only,
            int(has_completed_requests),
            xml_version,
            filing_date_by_agreement.get(agreement_uuid),
            unresolved_page_uuids,
        )

    if not unresolved_by_agreement:
        return []

    attempted_rank = {
        AIRepairAttemptPriority.NOT_ATTEMPTED_FIRST: {0: 0, 1: 1},
        AIRepairAttemptPriority.ATTEMPTED_FIRST: {1: 0, 0: 1},
    }[attempt_priority]

    ranked_agreements = sorted(
        unresolved_by_agreement.items(),
        key=lambda item: (
            attempted_rank[item[1][0]],
            0 if item[1][1] == 1 else 1,
            len(item[1][5]),
            _filing_date_desc_key(item[1][4]),
        ),
    )
    if page_budget is not None and page_budget > 0:
        selected_ranked_agreements: list[tuple[str, tuple[int, int, int, int, object, list[str]]]] = []
        selected_page_total = 0
        for agreement_uuid, payload in ranked_agreements:
            unresolved_page_count = len(payload[5])
            if selected_page_total + unresolved_page_count > page_budget:
                break
            selected_ranked_agreements.append((agreement_uuid, payload))
            selected_page_total += unresolved_page_count
        ranked_agreements = selected_ranked_agreements
    elif agreement_limit is not None:
        ranked_agreements = ranked_agreements[:agreement_limit]

    selected_page_rows: list[dict[str, Any]] = []
    page_uuid_to_target: dict[str, tuple[str, int, int, int]] = {}
    for agreement_uuid, payload in ranked_agreements:
        attempted, _section_non_sequential_only, has_completed_requests, xml_version, _filing_date, unresolved_page_uuids = payload
        for page_uuid in unresolved_page_uuids:
            page_uuid_to_target[page_uuid] = (
                agreement_uuid,
                attempted,
                has_completed_requests,
                xml_version,
            )

    if not page_uuid_to_target:
        return []

    page_rows = conn.execute(
        text(
            f"""
            SELECT
                p.page_uuid,
                p.agreement_uuid,
                p.page_order,
                p.processed_page_content AS text
            FROM {pages_table} p
            WHERE p.page_uuid IN :pids
            ORDER BY p.agreement_uuid, p.page_order, p.page_uuid
            """
        ).bindparams(bindparam("pids", expanding=True)),
        {"pids": list(page_uuid_to_target.keys())},
    ).mappings().fetchall()

    for row in page_rows:
        page_uuid = str(row["page_uuid"])
        target = page_uuid_to_target.get(page_uuid)
        if target is None:
            continue
        agreement_uuid, attempted, has_completed_requests, xml_version = target
        selected_page_rows.append(
            {
                "page_uuid": page_uuid,
                "agreement_uuid": agreement_uuid,
                "text": str(row.get("text") or ""),
                "ai_repair_attempted": attempted,
                "has_completed_requests": has_completed_requests,
                "xml_version": xml_version,
                "page_order": int(row.get("page_order") or 0),
            }
        )

    selected_page_rows.sort(
        key=lambda row: (
            row["agreement_uuid"],
            int(row["page_order"]),
            row["page_uuid"],
        )
    )
    return selected_page_rows


def _parse_section_non_sequential_gaps(
    reason_rows: list[dict[str, Any]],
) -> list[tuple[int, int, int]]:
    """Return `(article_num, expected_section_num, found_section_num)` tuples
    parsed from `section_non_sequential` reason_detail strings."""
    gaps: list[tuple[int, int, int]] = []
    for row in reason_rows:
        if row.get("reason_code") != XML_REASON_SECTION_NON_SEQUENTIAL:
            continue
        detail = row.get("reason_detail")
        if not isinstance(detail, str):
            continue
        match = SECTION_NONSEQ_DETAIL_RE.search(detail)
        if match is None:
            continue
        article_num = article_number_from_title(match.group("title").strip("'"))
        if article_num is None:
            continue
        gaps.append(
            (article_num, int(match.group("expected")), int(match.group("found")))
        )
    return gaps


def _bounding_page_uuids_for_gaps(
    xml_text: str,
    gaps: list[tuple[int, int, int]],
) -> tuple[list[str], bool]:
    """For each `(article, expected, found)` gap, locate the heading page of
    the last-correct section (expected-1, falling back to the article heading)
    and the heading page of the found section. Returns the merged list of
    distinct page_uuids plus a flag set when every gap's bounds were resolved."""
    if not gaps or not xml_text.strip():
        return [], False
    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError:
        return [], False
    bounding: list[str] = []
    seen: set[str] = set()
    all_resolved = True
    for article_num, expected, found in gaps:
        if expected > 1:
            lower = section_heading_first_page_uuid(
                root, article_num=article_num, section_num=expected - 1
            )
        else:
            lower = article_heading_first_page_uuid(root, article_num=article_num)
        upper = section_heading_first_page_uuid(
            root, article_num=article_num, section_num=found
        )
        if lower is None or upper is None:
            all_resolved = False
        for page_uuid in (lower, upper):
            if page_uuid is None or page_uuid in seen:
                continue
            seen.add(page_uuid)
            bounding.append(page_uuid)
    return bounding, all_resolved


def fetch_source_verdict_candidates(
    conn: Connection,
    schema: str,
    agreement_limit: int | None,
    target_agreement_uuids: list[str] | None = None,
    page_budget: int | None = None,
    attempt_priority: AIRepairAttemptPriority = AIRepairAttemptPriority.NOT_ATTEMPTED_FIRST,
    exclude_in_flight: bool = True,
) -> list[dict[str, Any]]:
    """
    Pull agreement-level source-text verdict targets.

    These are deliberately narrower than tag repair targets: only selected
    source-text hard-rule failures with concrete page UUIDs are eligible.
    The verdict request gets the flagged page(s) plus neighboring pages so the
    model can decide whether the hard failure is a real source-text defect.
    """
    if not AI_REPAIR_SOURCE_VERDICT_XML_REASON_CODES:
        raise ValueError("AI repair source verdict reason codes must not be empty.")

    ai_repair_requests_table = f"{schema}.ai_repair_requests"
    ai_repair_source_verdicts_table = f"{schema}.ai_repair_source_verdicts"
    pages_table = f"{schema}.pages"
    tagged_outputs_table = f"{schema}.tagged_outputs"
    xml_status_reasons_table = f"{schema}.xml_status_reasons"

    scoped_uuids = sorted(set(target_agreement_uuids or []))
    queue_sql = text(
        canonical_ai_repair_enqueue_queue_sql(schema, scoped=bool(scoped_uuids))
    ).bindparams(bindparam("reason_codes", expanding=True))
    params: dict[str, Any] = {
        "reason_codes": list(AI_REPAIR_SOURCE_VERDICT_XML_REASON_CODES),
    }
    if scoped_uuids:
        queue_sql = queue_sql.bindparams(bindparam("agreement_uuids", expanding=True))
        params["agreement_uuids"] = scoped_uuids
    invalid_rows = conn.execute(queue_sql, params).mappings().fetchall()
    if not invalid_rows:
        return []

    xml_version_by_agreement: dict[str, int] = {}
    attempted_by_agreement: dict[str, int] = {}
    filing_date_by_agreement: dict[str, object] = {}
    target_page_uuids_by_agreement: dict[str, list[str]] = {}
    request_ids: list[str] = []
    for row in invalid_rows:
        agreement_uuid = str(row["agreement_uuid"])
        xml_version = int(row["xml_version"])
        attempted = int(row.get("ai_repair_attempted") or 0)
        page_uuid = str(row.get("page_uuid") or "").strip()
        if not page_uuid:
            continue
        existing_version = xml_version_by_agreement.get(agreement_uuid)
        if existing_version is None:
            xml_version_by_agreement[agreement_uuid] = xml_version
            attempted_by_agreement[agreement_uuid] = attempted
            filing_date_by_agreement[agreement_uuid] = row.get("filing_date")
            request_ids.append(_source_request_id(agreement_uuid, xml_version))
        elif existing_version != xml_version:
            raise ValueError(
                f"Multiple latest xml versions for agreement {agreement_uuid}: {existing_version} and {xml_version}."
            )
        target_pages = target_page_uuids_by_agreement.setdefault(agreement_uuid, [])
        if page_uuid not in target_pages:
            target_pages.append(page_uuid)

    if not request_ids:
        return []

    blocked_statuses = ("completed", "queued", "running") if exclude_in_flight else ("completed",)
    existing_request_ids = set(
        str(v)
        for v in conn.execute(
            text(
                f"""
                SELECT request_id
                FROM {ai_repair_requests_table}
                WHERE request_id IN :rids
                  AND status IN :statuses
                """
            ).bindparams(
                bindparam("rids", expanding=True),
                bindparam("statuses", expanding=True),
            ),
            {"rids": request_ids, "statuses": list(blocked_statuses)},
        ).scalars().all()
    )
    existing_verdict_request_ids = set(
        str(v)
        for v in conn.execute(
            text(
                f"""
                SELECT request_id
                FROM {ai_repair_source_verdicts_table}
                WHERE request_id IN :rids
                """
            ).bindparams(bindparam("rids", expanding=True)),
            {"rids": request_ids},
        ).scalars().all()
    )

    candidate_agreement_uuids = [
        agreement_uuid
        for agreement_uuid in sorted(target_page_uuids_by_agreement)
        if _source_request_id(agreement_uuid, xml_version_by_agreement[agreement_uuid])
        not in existing_request_ids
        and _source_request_id(agreement_uuid, xml_version_by_agreement[agreement_uuid])
        not in existing_verdict_request_ids
    ]
    if not candidate_agreement_uuids:
        return []

    reason_rows = (
        conn.execute(
            text(
                f"""
                SELECT
                    agreement_uuid,
                    xml_version,
                    reason_code,
                    reason_detail,
                    page_uuid
                FROM {xml_status_reasons_table}
                WHERE agreement_uuid IN :auuids
                ORDER BY agreement_uuid, id
                """
            ).bindparams(bindparam("auuids", expanding=True)),
            {"auuids": candidate_agreement_uuids},
        )
        .mappings()
        .fetchall()
    )
    reasons_by_agreement: dict[str, list[dict[str, Any]]] = {}
    reason_codes_by_agreement: dict[str, set[str]] = {}
    for row in reason_rows:
        agreement_uuid = str(row["agreement_uuid"])
        xml_version = int(row["xml_version"])
        if xml_version != xml_version_by_agreement.get(agreement_uuid):
            continue
        reason_code = str(row["reason_code"])
        page_uuid = None if row.get("page_uuid") is None else str(row["page_uuid"])
        reasons_by_agreement.setdefault(agreement_uuid, []).append(
            {
                "reason_code": reason_code,
                "reason_detail": None if row.get("reason_detail") is None else str(row["reason_detail"]),
                "page_uuid": page_uuid,
            }
        )
        reason_codes_by_agreement.setdefault(agreement_uuid, set()).add(reason_code)

    eligible_agreement_uuids: list[str] = []
    eligible_page_uuids: set[str] = set()
    eligible_reason_codes = set(AI_REPAIR_SOURCE_VERDICT_XML_REASON_CODES)
    for agreement_uuid in candidate_agreement_uuids:
        reason_codes = reason_codes_by_agreement.get(agreement_uuid, set())
        if not reason_codes or not reason_codes.issubset(eligible_reason_codes):
            continue
        target_page_uuids = target_page_uuids_by_agreement.get(agreement_uuid, [])
        if not target_page_uuids or len(target_page_uuids) > SOURCE_VERDICT_MAX_FLAGGED_PAGES:
            continue
        rows_for_agreement = reasons_by_agreement.get(agreement_uuid, [])
        if any(row.get("page_uuid") is None for row in rows_for_agreement):
            continue
        eligible_agreement_uuids.append(agreement_uuid)
        eligible_page_uuids.update(target_page_uuids)

    if not eligible_agreement_uuids:
        return []

    target_page_rows = (
        conn.execute(
            text(
                f"""
                SELECT agreement_uuid, page_uuid, page_order
                FROM {pages_table}
                WHERE page_uuid IN :pids
                """
            ).bindparams(bindparam("pids", expanding=True)),
            {"pids": sorted(eligible_page_uuids)},
        )
        .mappings()
        .fetchall()
    )
    target_orders_by_agreement: dict[str, set[int]] = {}
    for row in target_page_rows:
        agreement_uuid = str(row["agreement_uuid"])
        if agreement_uuid not in eligible_agreement_uuids:
            continue
        target_orders_by_agreement.setdefault(agreement_uuid, set()).add(int(row["page_order"]))

    eligible_agreement_uuids = [
        agreement_uuid
        for agreement_uuid in eligible_agreement_uuids
        if target_orders_by_agreement.get(agreement_uuid)
    ]
    if not eligible_agreement_uuids:
        return []

    ranked_agreements = sorted(
        eligible_agreement_uuids,
        key=lambda agreement_uuid: (
            {
                AIRepairAttemptPriority.NOT_ATTEMPTED_FIRST: {0: 0, 1: 1},
                AIRepairAttemptPriority.ATTEMPTED_FIRST: {1: 0, 0: 1},
            }[attempt_priority][int(attempted_by_agreement[agreement_uuid])],
            len(target_page_uuids_by_agreement[agreement_uuid]),
            _filing_date_desc_key(filing_date_by_agreement.get(agreement_uuid)),
        ),
    )
    if page_budget is not None and page_budget > 0:
        selected: list[str] = []
        selected_page_total = 0
        for agreement_uuid in ranked_agreements:
            page_count = len(target_page_uuids_by_agreement[agreement_uuid])
            if selected_page_total + page_count > page_budget:
                break
            selected.append(agreement_uuid)
            selected_page_total += page_count
        ranked_agreements = selected
    elif agreement_limit is not None:
        ranked_agreements = ranked_agreements[:agreement_limit]

    if not ranked_agreements:
        return []

    xml_text_by_agreement = fetch_latest_xml_text_by_agreement(
        conn, schema, agreement_uuids=ranked_agreements
    )
    bounding_page_uuids_by_agreement: dict[str, list[str]] = {}
    bounds_resolved_by_agreement: dict[str, bool] = {}
    for agreement_uuid in ranked_agreements:
        gaps = _parse_section_non_sequential_gaps(
            reasons_by_agreement.get(agreement_uuid, [])
        )
        bounding_uuids, resolved = _bounding_page_uuids_for_gaps(
            xml_text_by_agreement.get(agreement_uuid, ""),
            gaps,
        )
        # Bounds only count as "resolved" when there were gaps to resolve in
        # the first place — agreements with no parseable non-sequential gaps
        # (e.g. mismatch-only) fall through to the radius fallback below.
        bounding_page_uuids_by_agreement[agreement_uuid] = bounding_uuids
        bounds_resolved_by_agreement[agreement_uuid] = bool(gaps) and resolved

    bounding_page_uuid_pool: set[str] = set()
    for page_uuids in bounding_page_uuids_by_agreement.values():
        bounding_page_uuid_pool.update(page_uuids)
    bounding_orders_by_agreement: dict[str, set[int]] = {}
    if bounding_page_uuid_pool:
        bounding_rows = (
            conn.execute(
                text(
                    f"""
                    SELECT agreement_uuid, page_uuid, page_order
                    FROM {pages_table}
                    WHERE page_uuid IN :pids
                    """
                ).bindparams(bindparam("pids", expanding=True)),
                {"pids": sorted(bounding_page_uuid_pool)},
            )
            .mappings()
            .fetchall()
        )
        for row in bounding_rows:
            bounding_orders_by_agreement.setdefault(
                str(row["agreement_uuid"]), set()
            ).add(int(row["page_order"]))

    context_orders_by_agreement: dict[str, set[int]] = {}
    for agreement_uuid in ranked_agreements:
        target_orders = target_orders_by_agreement[agreement_uuid]
        bounding_orders = bounding_orders_by_agreement.get(agreement_uuid, set())
        all_resolved = bounds_resolved_by_agreement.get(agreement_uuid, False)
        if all_resolved and bounding_orders:
            anchor_orders = target_orders | bounding_orders
            context_orders = set(range(min(anchor_orders), max(anchor_orders) + 1))
        else:
            context_orders = set()
            for page_order in target_orders:
                for delta in range(
                    -SOURCE_VERDICT_FALLBACK_CONTEXT_RADIUS,
                    SOURCE_VERDICT_FALLBACK_CONTEXT_RADIUS + 1,
                ):
                    context_orders.add(page_order + delta)
        context_orders = {page_order for page_order in context_orders if page_order > 0}
        if len(context_orders) > SOURCE_VERDICT_MAX_CONTEXT_PAGES:
            continue
        context_orders_by_agreement[agreement_uuid] = context_orders

    if not context_orders_by_agreement:
        return []

    context_page_rows = (
        conn.execute(
            text(
                f"""
                SELECT
                    p.agreement_uuid,
                    p.page_uuid,
                    p.page_order,
                    p.processed_page_content AS source_text,
                    COALESCE(
                        tgo.tagged_text_corrected,
                        tgo.tagged_text_gold,
                        tgo.tagged_text,
                        p.processed_page_content
                    ) AS tagged_text
                FROM {pages_table} p
                LEFT JOIN {tagged_outputs_table} tgo
                    ON tgo.page_uuid = p.page_uuid
                WHERE p.agreement_uuid IN :auuids
                ORDER BY p.agreement_uuid, p.page_order
                """
            ).bindparams(bindparam("auuids", expanding=True)),
            {"auuids": sorted(context_orders_by_agreement)},
        )
        .mappings()
        .fetchall()
    )

    page_contexts_by_agreement: dict[str, list[dict[str, Any]]] = {}
    target_page_sets = {
        agreement_uuid: set(target_page_uuids_by_agreement[agreement_uuid])
        for agreement_uuid in context_orders_by_agreement
    }
    for row in context_page_rows:
        agreement_uuid = str(row["agreement_uuid"])
        page_order = int(row["page_order"])
        if page_order not in context_orders_by_agreement.get(agreement_uuid, set()):
            continue
        page_uuid = str(row["page_uuid"])
        page_contexts_by_agreement.setdefault(agreement_uuid, []).append(
            {
                "page_uuid": page_uuid,
                "page_order": page_order,
                "is_flagged_page": page_uuid in target_page_sets[agreement_uuid],
                "source_text": str(row.get("source_text") or ""),
                "tagged_text": str(row.get("tagged_text") or ""),
            }
        )

    source_candidates: list[dict[str, Any]] = []
    for agreement_uuid in ranked_agreements:
        page_contexts = page_contexts_by_agreement.get(agreement_uuid, [])
        if not page_contexts:
            continue
        target_page_uuids = target_page_uuids_by_agreement[agreement_uuid]
        source_candidates.append(
            {
                "agreement_uuid": agreement_uuid,
                "xml_version": int(xml_version_by_agreement[agreement_uuid]),
                "ai_repair_attempted": int(attempted_by_agreement[agreement_uuid]),
                "anchor_page_uuid": target_page_uuids[0],
                "target_page_uuids": target_page_uuids,
                "reason_rows": reasons_by_agreement[agreement_uuid],
                "page_contexts": page_contexts,
            }
        )
    return source_candidates
