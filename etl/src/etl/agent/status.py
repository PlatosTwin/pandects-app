"""Read-only report: where each agreement stands, what waits at each gate, and why.

Every agreement in scope gets exactly one position, so the position counts add
up to the scope. A gate is a position that needs a judgment before the
pipeline can go on; a `waiting:` position needs only the named step to run.
Nothing in this module writes.
"""
# pyright: reportAny=false, reportExplicitAny=false

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Sequence
from typing import Any

from sqlalchemy import bindparam, text
from sqlalchemy.engine import Connection

from etl.agent.state import (
    PAGINATION_GATE_REASON,
    AgreementState,
    chunked,
    fetch_states,
    page_gate_reason,
)

POSITION_ORDER = (
    "invalid_agreement",
    "gate:validity",
    "gate:pagination",
    "waiting:pre_processing",
    "gate:page_review",
    "waiting:tagging",
    "waiting:xml_build",
    "waiting:xml_verify",
    "waiting:post_repair_verify",
    "gate:invalid_xml",
    "retired_xml",
    "waiting:sections",
    "processed",
)

GATES: dict[str, dict[str, str]] = {
    "validity": {
        "what": "agreements.status is NULL: the auto-verify rule did not pass, and nobody has said "
        + "whether the filing is a usable agreement. No pages are made until status is set.",
        "next": "review contract `validity`: a verdict of verified or invalid per agreement",
    },
    "pagination": {
        "what": "agreements.paginated = 0: the document split into 10 or fewer pages, or one page "
        + "has more than 2,000 words. No pages were written. The gate is intentional.",
        "next": "none in the pipeline: leave these, or ask the owner",
    },
    "page_review": {
        "what": "the page classifier's labels are too uncertain (review_flag = 1 with pages lacking "
        + "gold_label). Tagging does not run.",
        "next": "review contract `page-labels`: a gold label for every page of the agreement",
    },
    "few_body_pages": {
        "what": "every page has a label, but fewer than 5 pages are labeled body. Tagging does not run.",
        "next": "review contract `page-labels` only if body pages are mislabeled; otherwise the "
        + "document is not a full agreement: review contract `validity`, or ask the owner",
    },
    "invalid_xml": {
        "what": "the latest XML failed the hard rules. No sections are cut from it. An XML that a "
        + "person set invalid (status_source = manual) is not here: see the position retired_xml.",
        "next": "review contract `xml-repair`: a tag or label fix that passes the rules, or a hand-accept",
    },
    "deal_details": {
        "what": "processed agreements whose deal details (price, consideration, public status, private "
        + "equity, industries, dates, status, attitude, purpose) are still open: the web-search step "
        + "would select them. They are served, but an ingest is not finished while this holds any.",
        "next": "review contract `deal-details`: Claude agents research each agreement with web search",
    },
    "duplicates": {
        "what": "pairs the dedupe guard could not decide (agreement_dedupe_review.resolved = 0). "
        + "This list holds nothing back: both agreements keep moving through the pipeline. A pair is "
        + "moot when one side no longer exists or both sides are invalid; `count` leaves those out.",
        "next": "review contract `duplicates`: keep both, or name the copy to retire",
    },
}


def position_of(state: AgreementState) -> str:
    """The one place an agreement stands in the pipeline."""
    if not state.exists or not state.in_pipeline:
        return "invalid_agreement"
    if state.is_not_paginated:
        return "gate:pagination"
    if state.page_count == 0:
        return "gate:validity" if state.agreement_is_gated else "waiting:pre_processing"
    if state.body_page_count == 0 or state.tagged_body_page_count < state.body_page_count:
        return "gate:page_review" if state.page_is_gated else "waiting:tagging"
    if state.xml_is_retired:
        return "retired_xml"
    if not state.has_latest_xml or state.has_stale_body_tags:
        return "waiting:xml_build"
    if state.latest_xml_status is None:
        # The xml_verify step takes only an XML the model repair cycle has not rebuilt.
        return "waiting:post_repair_verify" if state.latest_xml_ai_repair_attempted else "waiting:xml_verify"
    if state.latest_xml_status != "verified":
        return "gate:invalid_xml"
    if state.latest_section_count == 0:
        return "waiting:sections"
    return "processed"


def _invalid_xml_reasons(conn: Connection, schema: str, uuids: Sequence[str]) -> dict[str, str]:
    """`code x count` for the stored reasons of each agreement's latest XML."""
    by_agreement: dict[str, Counter[str]] = {}
    query = text(
        f"""
        SELECT r.agreement_uuid, r.reason_code, COUNT(*) AS n
        FROM {schema}.xml_status_reasons r
        JOIN {schema}.xml x
          ON x.agreement_uuid = r.agreement_uuid
         AND x.version = r.xml_version
         AND x.latest = 1
        WHERE r.agreement_uuid IN :auuids
        GROUP BY r.agreement_uuid, r.reason_code
        """
    ).bindparams(bindparam("auuids", expanding=True))
    for chunk in chunked(sorted(uuids)):
        for row in conn.execute(query, {"auuids": tuple(chunk)}).mappings().fetchall():
            by_agreement.setdefault(str(row["agreement_uuid"]), Counter())[str(row["reason_code"])] += int(row["n"])
    return {
        u: ", ".join(f"{code} x{n}" for code, n in sorted(codes.items(), key=lambda item: (-item[1], item[0])))
        for u, codes in by_agreement.items()
    }


def _open_duplicate_pairs(conn: Connection, schema: str, scope: set[str] | None) -> list[dict[str, Any]]:
    rows = conn.execute(
        text(
            f"""
            SELECT r.review_id, r.new_agreement_uuid, r.existing_agreement_uuid, r.reason,
                   r.jaccard, r.containment, r.fingerprint_match, r.created_at,
                   n.agreement_uuid IS NOT NULL AS new_exists, n.status AS new_status,
                   e.agreement_uuid IS NOT NULL AS existing_exists, e.status AS existing_status
            FROM {schema}.agreement_dedupe_review r
            LEFT JOIN {schema}.agreements n ON n.agreement_uuid = r.new_agreement_uuid
            LEFT JOIN {schema}.agreements e ON e.agreement_uuid = r.existing_agreement_uuid
            WHERE r.resolved = 0
            ORDER BY r.review_id
            """
        )
    ).mappings().fetchall()
    pairs = [dict(row) for row in rows]
    for pair in pairs:
        new_exists, existing_exists = bool(pair.get("new_exists")), bool(pair.get("existing_exists"))
        pair["new_exists"], pair["existing_exists"] = new_exists, existing_exists
        both_invalid = pair.get("new_status") == "invalid" and pair.get("existing_status") == "invalid"
        pair["moot"] = (
            "one side no longer exists"
            if not (new_exists and existing_exists)
            else "both sides are invalid agreements" if both_invalid else None
        )
    if scope is None:
        return pairs
    return [
        pair
        for pair in pairs
        if str(pair["new_agreement_uuid"]) in scope or str(pair["existing_agreement_uuid"]) in scope
    ]


def _open_deal_details(conn: Connection, schema: str, processed: Sequence[str], *, scoped: bool) -> dict[str, str]:
    """Processed agreements that the deal-details review (the web-search step) would still take."""
    from etl.agent.review.deal_details import flag_rows, needs_details, open_reason

    if not processed:
        return {}
    rows = flag_rows(conn, schema, processed if scoped else None)
    wanted = set(processed)
    return {u: open_reason(row) for u, row in sorted(rows.items()) if u in wanted and needs_details(row)}


def _staging_cursor(conn: Connection, schema: str) -> dict[str, Any]:
    row = conn.execute(
        text(
            f"""
            SELECT run_id, status, last_pulled_from, last_pulled_to, rows_inserted
            FROM {schema}.pipeline_runs
            WHERE last_pulled_to IS NOT NULL
            ORDER BY last_pulled_to DESC, run_time DESC
            LIMIT 1
            """
        )
    ).mappings().first()
    return dict(row) if row is not None else {}


def build_status(
    conn: Connection,
    schema: str,
    agreement_uuids: Sequence[str] | None,
    emit: Callable[[str], None] | None = None,
    out_of_scope: set[str] | None = None,
) -> dict[str, Any]:
    """The status report for the given uuids, or for every agreement when None.

    `out_of_scope` names agreements the taxonomy does not cover (non-US); they
    are listed apart instead of as owed taxonomy labels.
    """
    from etl.agent.taxonomy import taxonomy_coverage

    def progress(done: int) -> None:
        if emit is not None:
            emit(f"PROGRESS status {done}/3")

    progress(0)
    states = fetch_states(conn, schema, agreement_uuids)
    progress(1)
    positions: dict[str, list[str]] = {name: [] for name in POSITION_ORDER}
    for uuid in sorted(states):
        positions[position_of(states[uuid])].append(uuid)

    invalid_xml = positions["gate:invalid_xml"]
    xml_reasons = _invalid_xml_reasons(conn, schema, invalid_xml) if invalid_xml else {}
    gate_items: dict[str, dict[str, str]] = {
        "validity": {u: "status is NULL; no verdict yet" for u in positions["gate:validity"]},
        "pagination": {u: PAGINATION_GATE_REASON for u in positions["gate:pagination"]},
        "page_review": {
            u: page_gate_reason(states[u]) or "held by the page gate"
            for u in positions["gate:page_review"]
            if states[u].page_review_pending or not states[u].too_few_body_pages
        },
        "few_body_pages": {
            u: page_gate_reason(states[u]) or "held by the page gate"
            for u in positions["gate:page_review"]
            if states[u].too_few_body_pages and not states[u].page_review_pending
        },
        "invalid_xml": {
            u: (xml_reasons.get(u) or str(states[u].latest_xml_reason_code or "no stored reason"))
            + ("; model repair already attempted" if states[u].latest_xml_ai_repair_attempted else "")
            for u in invalid_xml
        },
    }
    gate_items["deal_details"] = _open_deal_details(
        conn, schema, positions["processed"], scoped=agreement_uuids is not None
    )
    progress(2)
    pairs = _open_duplicate_pairs(conn, schema, None if agreement_uuids is None else set(states))
    open_pairs = [pair for pair in pairs if pair["moot"] is None]
    retired = {
        u: str(states[u].latest_xml_reason_code or "no stored reason") for u in positions["retired_xml"]
    }

    gates: dict[str, dict[str, Any]] = {
        name: {**GATES[name], "count": len(items), "items": items} for name, items in gate_items.items()
    }
    gates["duplicates"] = {
        **GATES["duplicates"],
        "count": len(open_pairs),
        "moot": len(pairs) - len(open_pairs),
        "pairs": pairs,
    }
    taxonomy = taxonomy_coverage(
        conn, schema, positions["processed"], {u.lower() for u in (out_of_scope or set())}
    )
    progress(3)
    unknown = sorted(u for u, state in states.items() if not state.exists)
    return {
        "command": "status",
        "counts": {
            "agreements": len(states),
            "positions": {name: len(uuids) for name, uuids in positions.items()},
            "gates": {name: gate["count"] for name, gate in gates.items()},
            "taxonomy_owed": taxonomy["count"],
            "taxonomy_out_of_scope": len(taxonomy["out_of_scope"]),
        },
        "gates": gates,
        "taxonomy": taxonomy,
        "positions": positions,
        "retired_xml": retired,
        "unknown_uuids": unknown,
        "staging_cursor": _staging_cursor(conn, schema),
    }


def status_lines(status: dict[str, Any]) -> list[str]:
    """Short text lines for a terminal reader; the JSON carries the detail."""
    counts = status["counts"]
    lines = [f"STATUS agreements {counts['agreements']}"]
    lines += [f"STATUS position {name} {n}" for name, n in counts["positions"].items() if n]
    for name, n in counts["gates"].items():
        lines.append(f"STATUS gate {name} {n}" + (f" | next: {GATES[name]['next']}" if n else ""))
    if "taxonomy_owed" in counts:
        owed = counts["taxonomy_owed"]
        lines.append(
            f"STATUS taxonomy owed {owed} (out of scope {counts.get('taxonomy_out_of_scope', 0)})"
            + (f" | next: {status['taxonomy']['next']}" if owed else "")
        )
    cursor = status.get("staging_cursor") or {}
    if cursor:
        lines.append(f"STATUS staging last_pulled_to {cursor.get('last_pulled_to')} ({cursor.get('status')})")
    return lines
