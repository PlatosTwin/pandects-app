"""Read-only pipeline state for a list of agreements, and the reason a step skips one.

The state comes from `canonical_components_cte_sql`, the same SQL that feeds
the stage queues and gating, so a reason given here matches what the queue does.
"""
# pyright: reportAny=false, reportExplicitAny=false

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Any

from sqlalchemy import bindparam, text
from sqlalchemy.engine import Connection

from etl.utils.pipeline_state_sql import canonical_components_cte_sql

IN_LIST_CHUNK = 1000
# Past this many uuids one read of the whole corpus is faster than chunked reads:
# each chunk runs the full components query before its uuid filter applies.
WHOLE_CORPUS_READ_FROM = 3 * IN_LIST_CHUNK
MIN_BODY_PAGES = 5  # page gate in pipeline_state_sql.page_gating_agreements


@dataclass(frozen=True)
class AgreementState:
    """One agreement as the stage queues see it."""

    agreement_uuid: str
    exists: bool = False
    status: str | None = None
    source: str | None = None
    paginated: bool | None = None
    # False when the agreement is absent from state_components (status 'invalid').
    in_pipeline: bool = False
    agreement_is_gated: bool = False
    page_is_gated: bool = False
    page_count: int = 0
    body_page_count: int = 0
    tagged_body_page_count: int = 0
    has_latest_xml: bool = False
    latest_xml_version: int | None = None
    latest_xml_status: str | None = None
    latest_xml_reason_code: str | None = None
    # 'manual' on an invalid XML means a person retired it (duplicate, superseded version).
    latest_xml_status_source: str | None = None
    latest_xml_ai_repair_attempted: bool = False
    latest_section_count: int = 0
    has_stale_body_tags: bool = False
    review_flagged_pages: int = 0
    pages_without_gold_label: int = 0

    @property
    def is_not_paginated(self) -> bool:
        return self.paginated is False

    @property
    def xml_is_retired(self) -> bool:
        return self.latest_xml_status == "invalid" and self.latest_xml_status_source == "manual"

    @property
    def page_review_pending(self) -> bool:
        return self.review_flagged_pages > 0 and self.pages_without_gold_label > 0

    @property
    def too_few_body_pages(self) -> bool:
        return self.page_count > 0 and self.body_page_count < MIN_BODY_PAGES


def chunked(items: Sequence[str], size: int = IN_LIST_CHUNK) -> Iterable[list[str]]:
    for start in range(0, len(items), size):
        yield list(items[start : start + size])


def _int(value: Any) -> int:
    return int(value) if value is not None else 0


def fetch_states(
    conn: Connection, schema: str, agreement_uuids: Sequence[str] | None
) -> dict[str, AgreementState]:
    """State for each uuid asked for; a uuid with no agreements row has `exists=False`.

    `None` reads every agreement in the table.
    """
    if agreement_uuids is None:
        fields: dict[str, dict[str, Any]] = {}
        _read_states(conn, schema, fields, where="", params={})
        return {u: AgreementState(agreement_uuid=u, **values) for u, values in fields.items()}
    uuids = sorted({u.lower() for u in agreement_uuids})
    if len(uuids) > WHOLE_CORPUS_READ_FROM:
        everything: dict[str, dict[str, Any]] = {}
        _read_states(conn, schema, everything, where="", params={})
        return {u: AgreementState(agreement_uuid=u, **everything.get(u, {})) for u in uuids}
    fields = {u: {} for u in uuids}
    for chunk in chunked(uuids):
        _read_states(conn, schema, fields, where="WHERE agreement_uuid IN :auuids", params={"auuids": tuple(chunk)})
    return {u: AgreementState(agreement_uuid=u, **values) for u, values in fields.items()}


def _read_states(
    conn: Connection, schema: str, fields: dict[str, dict[str, Any]], *, where: str, params: dict[str, Any]
) -> None:
    def query(sql: str) -> Any:
        statement = text(sql)
        return statement.bindparams(bindparam("auuids", expanding=True)) if params else statement

    agreements_q = query(
        f"""
        SELECT agreement_uuid, status, source, paginated
        FROM {schema}.agreements
        {where}
        """
    )
    components_q = query(
        f"""
        {canonical_components_cte_sql(schema)}
        SELECT
            agreement_uuid, agreement_is_gated, page_is_gated, page_count, body_page_count,
            tagged_body_page_count, has_latest_xml, latest_xml_version, latest_xml_status,
            latest_xml_reason_code, latest_xml_ai_repair_attempted, latest_section_count,
            has_stale_body_tags
        FROM state_components
        {where}
        """
    )
    pages_q = query(
        f"""
        SELECT
            agreement_uuid,
            SUM(CASE WHEN review_flag = 1 THEN 1 ELSE 0 END) AS review_flagged_pages,
            SUM(CASE WHEN gold_label IS NULL OR TRIM(gold_label) = '' THEN 1 ELSE 0 END)
                AS pages_without_gold_label
        FROM {schema}.pages
        {where or "WHERE agreement_uuid IS NOT NULL"}
        GROUP BY agreement_uuid
        """
    )
    invalid_xml_q = query(
        f"""
        SELECT agreement_uuid, status_source
        FROM {schema}.xml
        {where or 'WHERE agreement_uuid IS NOT NULL'} AND latest = 1 AND status = 'invalid'
        """
    )
    for row in conn.execute(agreements_q, params).mappings().fetchall():
        paginated = row["paginated"]
        fields.setdefault(str(row["agreement_uuid"]).lower(), {}).update(
            exists=True,
            status=row["status"],
            source=row["source"],
            paginated=None if paginated is None else bool(paginated),
        )
    for row in conn.execute(components_q, params).mappings().fetchall():
        version = row["latest_xml_version"]
        fields.setdefault(str(row["agreement_uuid"]).lower(), {}).update(
            in_pipeline=True,
            agreement_is_gated=bool(row["agreement_is_gated"]),
            page_is_gated=bool(row["page_is_gated"]),
            page_count=_int(row["page_count"]),
            body_page_count=_int(row["body_page_count"]),
            tagged_body_page_count=_int(row["tagged_body_page_count"]),
            has_latest_xml=bool(row["has_latest_xml"]),
            latest_xml_version=None if version is None else int(version),
            latest_xml_status=row["latest_xml_status"],
            latest_xml_reason_code=row["latest_xml_reason_code"],
            latest_xml_ai_repair_attempted=bool(row["latest_xml_ai_repair_attempted"]),
            latest_section_count=_int(row["latest_section_count"]),
            has_stale_body_tags=bool(row["has_stale_body_tags"]),
        )
    for row in conn.execute(invalid_xml_q, params).mappings().fetchall():
        key = str(row["agreement_uuid"]).lower()
        if key in fields:
            fields[key].update(latest_xml_status_source=row["status_source"])
    for row in conn.execute(pages_q, params).mappings().fetchall():
        key = str(row["agreement_uuid"]).lower()
        if key in fields:
            fields[key].update(
                review_flagged_pages=_int(row["review_flagged_pages"]),
                pages_without_gold_label=_int(row["pages_without_gold_label"]),
            )


PAGINATION_GATE_REASON = (
    "held by the pagination gate (paginated = 0): the document did not split into usable pages"
)


def not_in_pipeline_reason(state: AgreementState) -> str | None:
    """Reasons that hold for every step: unknown uuid, or an invalid agreement."""
    if not state.exists:
        return "unknown agreement uuid"
    if not state.in_pipeline:
        return f"agreement status is '{state.status}': not a valid agreement, no step runs on it"
    return None


def page_gate_reason(state: AgreementState) -> str | None:
    """Why the page gate holds an agreement, or None when it does not."""
    if state.page_review_pending:
        return (
            f"held for page review: {state.review_flagged_pages} pages are flagged and "
            + f"{state.pages_without_gold_label} of {state.page_count} pages have no gold label "
            + "(see the page-labels contract)"
        )
    if state.too_few_body_pages:
        return f"held by the page gate: only {state.body_page_count} body pages (needs {MIN_BODY_PAGES})"
    return None


def pre_processing_reason(state: AgreementState) -> str:
    if state.is_not_paginated:
        return PAGINATION_GATE_REASON
    if state.page_count > 0:
        return f"already has {state.page_count} pages"
    if state.agreement_is_gated:
        return "held at the validity gate: agreements.status is NULL (see the validity contract)"
    return "not in the pre-processing queue"


def tagging_reason(state: AgreementState) -> str:
    if state.is_not_paginated:
        return PAGINATION_GATE_REASON
    if state.page_count == 0:
        return "no pages yet: run pre_processing first"
    gate = page_gate_reason(state)
    if gate is not None:
        return gate
    if state.body_page_count == 0:
        return "no body pages"
    if state.tagged_body_page_count >= state.body_page_count:
        return f"all {state.body_page_count} body pages are already tagged"
    return "not in the tagging queue"


def xml_build_reason(state: AgreementState) -> str:
    if state.body_page_count == 0:
        if state.is_not_paginated:
            return PAGINATION_GATE_REASON
        return "no body pages: run pre_processing first" if state.page_count == 0 else "no body pages"
    if state.tagged_body_page_count < state.body_page_count:
        untagged = state.body_page_count - state.tagged_body_page_count
        return f"{untagged} of {state.body_page_count} body pages are untagged: run tagging first"
    if state.has_latest_xml and not state.has_stale_body_tags:
        if state.latest_xml_status == "verified" and state.latest_section_count > 0:
            return "latest XML is verified, has sections, and no tag changed since it was built"
        if state.xml_is_retired:
            return (
                f"latest XML was set invalid by hand ({state.latest_xml_reason_code}): it is retired, "
                + "not waiting for a repair"
            )
        if state.latest_xml_status == "invalid":
            return (
                f"latest XML is invalid ({state.latest_xml_reason_code}) and no tag changed since: "
                + "it needs a repair (see the xml-repair contract)"
            )
        if state.latest_xml_status is None:
            return "latest XML is built and waits for xml_verify"
    if state.is_not_paginated:
        return PAGINATION_GATE_REASON
    return "not in the XML build queue"


def xml_verify_reason(state: AgreementState) -> str:
    if not state.has_latest_xml:
        return PAGINATION_GATE_REASON if state.is_not_paginated else "no XML yet: run xml_build first"
    if state.latest_xml_status is not None:
        return f"latest XML already has status '{state.latest_xml_status}'"
    if state.latest_xml_ai_repair_attempted:
        return "latest XML came from the model repair cycle: the post-repair verify asset owns it"
    return "not in the XML verify queue"


def sections_reason(state: AgreementState) -> str:
    if not state.has_latest_xml:
        return PAGINATION_GATE_REASON if state.is_not_paginated else "no XML yet: run xml_build first"
    if state.latest_xml_status is None:
        return "latest XML is not verified yet: run xml_verify first"
    if state.latest_xml_status != "verified":
        return f"latest XML is {state.latest_xml_status} ({state.latest_xml_reason_code}): no sections are cut from it"
    if state.has_stale_body_tags:
        return "body tags changed after the XML was built: run xml_build first"
    if state.latest_section_count > 0:
        return f"latest XML already has {state.latest_section_count} sections"
    return "not in the sections queue"


def verified_xml_reason(state: AgreementState) -> str:
    if not state.has_latest_xml:
        return PAGINATION_GATE_REASON if state.is_not_paginated else "no XML yet"
    if state.latest_xml_status != "verified":
        return f"latest XML is not verified (status {state.latest_xml_status!r})"
    return "nothing to do for the latest verified XML"
