# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false, reportAny=false, reportExplicitAny=false
"""Tax module: extract tax clauses from sections and label them with an OpenAI batch.

An agreement is sent when its extracted tax clauses differ from its stored tax clause rows.
Stored clause rows mean "labeled, or waiting in a batch that can still be applied".

Retries. A batch is applied once: the apply locks the batch row and skips a batch that is
already applied. The apply reads the batch's output and error files whatever its status, and
applies every label they give. A request that did not reach the model (no line in either file,
as in a failed, expired or cancelled batch, or a line with an error with no response or any
error status other than 400, 413 and 422) makes the apply delete ALL tax clause rows and tax assignments of each agreement
that had a clause in it, so the next run sends those agreements again. Two limits apply, both
read from tax_module_llm_requests (one row per agreement per batch, written with the batch
row; DDL in etl/sql/migrations/20261215_tax_module_llm_requests.sql). An agreement that a
newer batch sent again keeps its rows, since they now belong to that batch. An agreement whose
request failed on attempt TAX_MODULE_MAX_REQUEST_ATTEMPTS (3) keeps its rows, is marked
exhausted and is not sent again; the run logs a WARNING with its uuid. Every other request
row of an applied batch gets status applied, which means "not counted as failed": that also
covers a failed request whose agreement no longer has a clause row with that clause uuid
(another apply removed or replaced the rows), and a batch whose input file could not be
read. A clause that the
model left out of an answer, an answer that did not parse, and a request that OpenAI rejected
with a 400, 413 or 422 keep their rows and are not sent again: the run logs a WARNING with the
agreement uuids. If the batch's input file is gone at OpenAI (files expire after 30 days) or
does not parse, the apply logs an ERROR, applies the labels that the output file gives and
marks the batch applied; its unlabeled clauses keep their rows and are not sent again.

Model change. An agreement whose labels came from a model other than tax_module_llm_model is
sent again only when tax_module_relabel_on_model_change is true. Such an agreement has no
labels from the moment its new batch is sent until that batch is applied. With the setting
off, the run logs one WARNING with the count of such agreements.

A change to the prompt or to the tax taxonomy tables relabels nothing by itself. To relabel
agreements on purpose, first check that no unapplied batch covers them
(SELECT batch_id FROM tax_module_llm_batches WHERE applied = 0 returns no row), then delete
their tax clause rows; the next run sends them again:

    DELETE a FROM tax_clause_assignments a
    JOIN clauses c ON c.clause_uuid = a.clause_uuid
    WHERE c.module = 'tax' AND c.agreement_uuid IN (...);
    DELETE FROM clauses WHERE module = 'tax' AND agreement_uuid IN (...);
"""

import re
import json
from typing import TYPE_CHECKING, Any, Literal, cast

import dagster as dg
from dagster import AssetExecutionContext
from sqlalchemy import bindparam, text
from sqlalchemy.engine import Connection

from etl.utils import billed
from etl.defs.g_sections_asset import (
    sections_asset,
    sections_from_fresh_xml_asset,
    sections_from_repair_xml_asset,
)
from etl.defs.h_taxonomy_asset import (
    ingestion_cleanup_a_taxonomy_llm_asset,
    ingestion_cleanup_b_taxonomy_llm_asset,
    ingestion_cleanup_c_taxonomy_llm_asset,
    ingestion_cleanup_d_taxonomy_llm_asset,
    regular_ingest_taxonomy_llm_asset,
)
from etl.defs.resources import DBResource, PipelineConfig
from etl.domain.tax_module import (
    TaxAssignmentRecord,
    TaxClauseRecord,
    TaxModuleLLMRow,
    TaxSectionRow,
    build_tax_clause_llm_request_body,
    build_tax_clause_prompt_payload,
    extract_tax_clauses,
    is_tax_related_section,
    parse_tax_clause_llm_response_text,
)
from etl.utils.batch_keys import agreement_batch_key
from etl.utils.db_utils import replace_module_clauses, upsert_tax_clause_assignments
from etl.utils.logical_job_runs import (
    build_logical_batch_key,
    load_active_logical_run,
    load_active_scope_for_job,
    mark_logical_run_stage_completed,
    should_skip_managed_stage,
)
from etl.utils.openai_batch import (
    COMPLETION_WINDOW,
    extract_output_text_from_batch_body,
    poll_batch_until_terminal,
    read_openai_file_text,
    submit_jsonl_batch,
)
from etl.utils.schema_guards import assert_tables_exist
from etl.utils.taxonomy_tree_sql import fetch_taxonomy_json

if TYPE_CHECKING:
    from openai import OpenAI


CLAUSES_TABLE = "clauses"
TAX_CLAUSE_ASSIGNMENTS_TABLE = "tax_clause_assignments"
TAX_CLAUSE_TAXONOMY_L1_TABLE = "tax_clause_taxonomy_l1"
TAX_CLAUSE_TAXONOMY_L2_TABLE = "tax_clause_taxonomy_l2"
TAX_CLAUSE_TAXONOMY_L3_TABLE = "tax_clause_taxonomy_l3"
TAX_MODULE_LLM_BATCHES_TABLE = "tax_module_llm_batches"
TAX_MODULE_LLM_REQUESTS_TABLE = "tax_module_llm_requests"
TAX_MODULE_LLM_REQUESTS_MIGRATION = "etl/sql/migrations/20261215_tax_module_llm_requests.sql"
TAX_MODULE_MAX_REQUEST_ATTEMPTS = 3
TAX_MODULE_LLM_REQUEST_FILENAME = "tax_module_llm_requests.jsonl"
TAX_MODULE_MAX_AGREEMENTS_PER_OPENAI_BATCH = 250
# A scoped run reads the input file of at most this many unapplied batches under other keys.
TAX_MODULE_MAX_OTHER_KEY_BATCHES_PER_RUN = 20
# A log line names at most this many agreement uuids.
_LOGGED_UUIDS_MAX = 20
# build_tax_clause_prompt_payload starts every clause payload with this line.
_PROMPT_CLAUSE_UUID_RE = re.compile(r"^Clause UUID: (\S+)\.$", re.MULTILINE)
TAX_SIGNAL_SQL_TERMS = (
    "tax",
    "tax-free",
    "tax free",
    "338",
    "336",
    "754",
    "382",
    "383",
    "280g",
    "409a",
    "83(b)",
    "firpta",
    "withholding",
    "backup withholding",
    "transfer tax",
    "transfer taxes",
    "stamp tax",
    "stamp taxes",
    "sales tax",
    "sales taxes",
    "use tax",
    "use taxes",
    "conveyance tax",
    "conveyance taxes",
    "gains tax",
    "gains taxes",
    "gst/hst",
    "gross-up",
    "gross up",
    "cfc",
    "pfic",
    "gilti",
    "subpart f",
    "net operating loss",
    "nol",
    "nols",
    "carryback",
    "carryforward",
    "straddle period",
    "straddle tax period",
    "refund",
    "refunds",
    "tax credit",
    "tax credits",
    "refunds and credits",
    "tax contest",
    "contests related to taxes",
    "audits and contests with respect to taxes",
    "reorganization",
    "368(a)",
    "section 368",
    "purchase price allocation",
    "allocation of purchase price",
    "entity classification election",
    "entity classification elections",
    "push-out election",
    "push-out elections",
    "golden parachute",
    "parachute payment",
    "parachute payments",
    "cleansing vote",
    "tax sharing",
    "tax-sharing",
    "irs ruling",
    "israeli tax ruling",
    "ruling request",
    "reit",
    "s corporation",
)


def _oai_client() -> "OpenAI":
    return billed.openai_client("tax_module_asset")


def _fetch_taxonomy_json(conn: Connection, schema: str) -> list[dict[str, Any]]:
    return fetch_taxonomy_json(conn, schema, l1=TAX_CLAUSE_TAXONOMY_L1_TABLE, l2=TAX_CLAUSE_TAXONOMY_L2_TABLE, l3=TAX_CLAUSE_TAXONOMY_L3_TABLE)


def _fetch_tax_section_standard_ids(conn: Connection, schema: str) -> set[str]:
    query = """
        SELECT standard_id
        FROM {table_name}
        WHERE LOWER(COALESCE(label, '')) LIKE '%tax%'
    """
    standard_ids: set[str] = set()
    for table_name in (
        TAX_CLAUSE_TAXONOMY_L1_TABLE.replace("tax_clause_", ""),
        TAX_CLAUSE_TAXONOMY_L2_TABLE.replace("tax_clause_", ""),
        TAX_CLAUSE_TAXONOMY_L3_TABLE.replace("tax_clause_", ""),
    ):
        rows = conn.execute(text(query.format(table_name=f"{schema}.{table_name}"))).scalars().all()
        for standard_id in rows:
            if isinstance(standard_id, str) and standard_id.strip():
                standard_ids.add(standard_id.strip())
    return standard_ids


def _tax_candidate_sql(
    *,
    section_ids: set[str],
    standard_id_column_sql: str,
) -> tuple[str, dict[str, object]]:
    conditions = [
        "LOWER(COALESCE(s.section_title_normed, '')) LIKE '%tax%'",
        "LOWER(COALESCE(s.article_title_normed, '')) LIKE '%tax%'",
    ]
    params: dict[str, object] = {}
    for idx, term in enumerate(TAX_SIGNAL_SQL_TERMS):
        key = f"tax_signal_like_{idx}"
        conditions.append(
            "("
            + f"LOWER(COALESCE(s.section_title, s.section_title_normed, '')) LIKE :{key} "
            + f"OR LOWER(COALESCE(s.article_title, s.article_title_normed, '')) LIKE :{key} "
            + f"OR LOWER(COALESCE(s.xml_content, '')) LIKE :{key}"
            + ")"
        )
        params[key] = f"%{term}%"
    if section_ids:
        for idx, standard_id in enumerate(sorted(section_ids)):
            key = f"sid_like_{idx}"
            conditions.append(f"{standard_id_column_sql} LIKE :{key}")
            params[key] = f'%"{standard_id}"%'
    return "(" + " OR ".join(conditions) + ")", params


def _select_agreement_batch(
    conn: Connection,
    *,
    schema: str,
    agreement_batch_size: int,
    last_uuid: str,
    tax_section_standard_ids: set[str],
    scoped_uuids: list[str] | None,
    label_model_name: str | None,
) -> list[str]:
    """Return the next agreements that have a tax-candidate section with no tax clause row.

    With label_model_name set (tax_module_relabel_on_model_change), also return agreements
    that have a tax label from another model. That rule is its own plain join, merged here
    before the limit, so neither query has an EXISTS inside an OR.
    """
    candidate_sql, params = _tax_candidate_sql(
        section_ids=tax_section_standard_ids,
        standard_id_column_sql="COALESCE(s.section_standard_id_gold_label, s.section_standard_id, '')",
    )
    query_params: dict[str, object] = {
        "last_uuid": last_uuid,
        "lim": agreement_batch_size,
        **params,
    }
    scope_clause = ""
    if scoped_uuids:
        scope_clause = "AND s.agreement_uuid IN :agreement_uuids"
        query_params["agreement_uuids"] = tuple(scoped_uuids)
    query = text(
        f"""
        SELECT DISTINCT s.agreement_uuid
        FROM {schema}.sections s
        JOIN {schema}.xml x
          ON x.agreement_uuid = s.agreement_uuid
         AND x.version = s.xml_version
        LEFT JOIN {schema}.{CLAUSES_TABLE} c
          ON c.section_uuid = s.section_uuid
         AND c.module = 'tax'
         AND c.xml_version = s.xml_version
        WHERE s.agreement_uuid > :last_uuid
          {scope_clause}
          AND x.latest = 1
          AND x.status = 'verified'
          AND {candidate_sql}
          AND c.clause_uuid IS NULL
        ORDER BY s.agreement_uuid
        LIMIT :lim
        """
    )
    if scoped_uuids:
        query = query.bindparams(bindparam("agreement_uuids", expanding=True))
    selected = [str(row) for row in conn.execute(query, query_params).scalars().all()]
    if label_model_name is None:
        return selected
    relabel = _select_agreements_with_other_model_labels(
        conn,
        schema=schema,
        agreement_batch_size=agreement_batch_size,
        last_uuid=last_uuid,
        scoped_uuids=scoped_uuids,
        label_model_name=label_model_name,
    )
    # Both lists are the first `lim` uuids after last_uuid of their rule, in order, so the
    # first `lim` of their union are the first `lim` of the combined rule.
    return sorted(set(selected) | set(relabel))[:agreement_batch_size]


def _select_agreements_with_other_model_labels(
    conn: Connection,
    *,
    schema: str,
    agreement_batch_size: int,
    last_uuid: str,
    scoped_uuids: list[str] | None,
    label_model_name: str,
) -> list[str]:
    query_params: dict[str, object] = {
        "last_uuid": last_uuid,
        "lim": agreement_batch_size,
        "label_model_name": label_model_name,
    }
    scope_clause = ""
    if scoped_uuids:
        scope_clause = "AND c.agreement_uuid IN :agreement_uuids"
        query_params["agreement_uuids"] = tuple(scoped_uuids)
    query = text(
        f"""
        SELECT DISTINCT c.agreement_uuid
        FROM {schema}.{CLAUSES_TABLE} c
        JOIN {schema}.{TAX_CLAUSE_ASSIGNMENTS_TABLE} a
          ON a.clause_uuid = c.clause_uuid
        JOIN {schema}.xml x
          ON x.agreement_uuid = c.agreement_uuid
         AND x.version = c.xml_version
        WHERE c.module = 'tax'
          AND c.agreement_uuid > :last_uuid
          {scope_clause}
          AND x.latest = 1
          AND x.status = 'verified'
          AND a.model_name IS NOT NULL
          AND a.model_name <> :label_model_name
        ORDER BY c.agreement_uuid
        LIMIT :lim
        """
    )
    if scoped_uuids:
        query = query.bindparams(bindparam("agreement_uuids", expanding=True))
    return [str(row) for row in conn.execute(query, query_params).scalars().all()]


def _count_agreements_with_other_model_labels(
    conn: Connection,
    *,
    schema: str,
    scoped_uuids: list[str] | None,
    label_model_name: str,
) -> int:
    query_params: dict[str, object] = {"label_model_name": label_model_name}
    scope_clause = ""
    if scoped_uuids:
        scope_clause = "AND c.agreement_uuid IN :agreement_uuids"
        query_params["agreement_uuids"] = tuple(scoped_uuids)
    query = text(
        f"""
        SELECT COUNT(DISTINCT c.agreement_uuid) AS agreement_count
        FROM {schema}.{CLAUSES_TABLE} c
        JOIN {schema}.{TAX_CLAUSE_ASSIGNMENTS_TABLE} a
          ON a.clause_uuid = c.clause_uuid
        WHERE c.module = 'tax'
          {scope_clause}
          AND a.model_name IS NOT NULL
          AND a.model_name <> :label_model_name
        """
    )
    if scoped_uuids:
        query = query.bindparams(bindparam("agreement_uuids", expanding=True))
    row = conn.execute(query, query_params).mappings().first()
    return 0 if row is None else int(row["agreement_count"] or 0)


def _fetch_sections_for_agreements(
    conn: Connection,
    *,
    schema: str,
    agreement_uuids: list[str],
) -> list[TaxSectionRow]:
    if not agreement_uuids:
        return []
    rows = conn.execute(
        text(
            f"""
            SELECT
                s.agreement_uuid,
                s.section_uuid,
                s.article_title,
                s.article_title_normed,
                s.section_title,
                s.section_title_normed,
                s.xml_content,
                s.xml_version,
                s.section_standard_id,
                s.section_standard_id_gold_label
            FROM {schema}.sections s
            JOIN {schema}.xml x
              ON x.agreement_uuid = s.agreement_uuid
             AND x.version = s.xml_version
            WHERE s.agreement_uuid IN :agreement_uuids
              AND x.latest = 1
              AND x.status = 'verified'
            ORDER BY
                s.agreement_uuid,
                COALESCE(s.article_order, -1),
                COALESCE(s.section_order, -1),
                s.section_uuid
            """
        ).bindparams(bindparam("agreement_uuids", expanding=True)),
        {"agreement_uuids": tuple(agreement_uuids)},
    ).mappings().fetchall()
    return [cast(TaxSectionRow, cast(object, dict(row))) for row in rows]


def _fetch_tax_clause_uuids_by_agreement(
    conn: Connection,
    *,
    schema: str,
    agreement_uuids: list[str],
) -> dict[str, set[str]]:
    rows = conn.execute(
        text(
            f"""
            SELECT agreement_uuid, clause_uuid
            FROM {schema}.{CLAUSES_TABLE}
            WHERE agreement_uuid IN :agreement_uuids
              AND module = 'tax'
            """
        ).bindparams(bindparam("agreement_uuids", expanding=True)),
        {"agreement_uuids": tuple(agreement_uuids)},
    ).mappings().fetchall()
    clause_uuids_by_agreement: dict[str, set[str]] = {}
    for row in rows:
        clause_uuids_by_agreement.setdefault(str(row["agreement_uuid"]), set()).add(str(row["clause_uuid"]))
    return clause_uuids_by_agreement


def _fetch_tax_label_models_by_agreement(
    conn: Connection,
    *,
    schema: str,
    agreement_uuids: list[str],
) -> dict[str, set[str]]:
    rows = conn.execute(
        text(
            f"""
            SELECT DISTINCT c.agreement_uuid, a.model_name
            FROM {schema}.{CLAUSES_TABLE} c
            JOIN {schema}.{TAX_CLAUSE_ASSIGNMENTS_TABLE} a
              ON a.clause_uuid = c.clause_uuid
            WHERE c.agreement_uuid IN :agreement_uuids
              AND c.module = 'tax'
              AND a.model_name IS NOT NULL
            """
        ).bindparams(bindparam("agreement_uuids", expanding=True)),
        {"agreement_uuids": tuple(agreement_uuids)},
    ).mappings().fetchall()
    models_by_agreement: dict[str, set[str]] = {}
    for row in rows:
        models_by_agreement.setdefault(str(row["agreement_uuid"]), set()).add(str(row["model_name"]))
    return models_by_agreement


def _fetch_agreement_uuids_for_tax_clauses(
    conn: Connection,
    *,
    schema: str,
    clause_uuids: list[str],
) -> set[str]:
    if not clause_uuids:
        return set()
    rows = conn.execute(
        text(
            f"""
            SELECT DISTINCT agreement_uuid
            FROM {schema}.{CLAUSES_TABLE}
            WHERE clause_uuid IN :clause_uuids
              AND module = 'tax'
            """
        ).bindparams(bindparam("clause_uuids", expanding=True)),
        {"clause_uuids": tuple(clause_uuids)},
    ).mappings().fetchall()
    return {str(row["agreement_uuid"]) for row in rows}


def _agreements_with_changed_clauses(
    agreement_uuids: list[str],
    *,
    clause_rows: list[TaxClauseRecord],
    stored_clause_uuids_by_agreement: dict[str, set[str]],
    label_models_by_agreement: dict[str, set[str]],
    model_name: str | None,
) -> list[str]:
    """Agreements whose extracted clauses differ from their stored ones. With model_name set
    (tax_module_relabel_on_model_change), also agreements with a label from another model."""
    extracted_clause_uuids_by_agreement: dict[str, set[str]] = {}
    for clause in clause_rows:
        extracted_clause_uuids_by_agreement.setdefault(clause["agreement_uuid"], set()).add(clause["clause_uuid"])
    return [
        agreement_uuid
        for agreement_uuid in agreement_uuids
        if extracted_clause_uuids_by_agreement.get(agreement_uuid, set())
        != stored_clause_uuids_by_agreement.get(agreement_uuid, set())
        or (model_name is not None and bool(label_models_by_agreement.get(agreement_uuid, set()) - {model_name}))
    ]


def _build_clause_rows(
    *,
    section_rows: list[TaxSectionRow],
    tax_section_standard_ids: set[str],
) -> list[TaxClauseRecord]:
    clauses: list[TaxClauseRecord] = []
    for row in section_rows:
        if not is_tax_related_section(row, tax_standard_ids=tax_section_standard_ids):
            continue
        clauses.extend(extract_tax_clauses(row))
    return clauses


def _insert_clauses_for_agreements(
    conn: Connection,
    *,
    schema: str,
    agreement_uuids: list[str],
    clause_rows: list[TaxClauseRecord],
) -> None:
    replace_module_clauses(
        cast(list[dict[str, object]], cast(object, clause_rows)),
        agreement_uuids=agreement_uuids,
        module="tax",
        schema=schema,
        conn=conn,
    )


def _chunk_agreement_uuids(
    agreement_uuids: list[str],
    *,
    chunk_size: int,
) -> list[list[str]]:
    if chunk_size <= 0:
        raise ValueError("chunk_size must be > 0.")
    return [
        agreement_uuids[start : start + chunk_size]
        for start in range(0, len(agreement_uuids), chunk_size)
    ]


def _llm_rows_from_clauses(
    clause_rows: list[TaxClauseRecord],
    *,
    section_rows_by_uuid: dict[str, TaxSectionRow],
) -> list[TaxModuleLLMRow]:
    out: list[TaxModuleLLMRow] = []
    for clause in clause_rows:
        section_row = section_rows_by_uuid[clause["section_uuid"]]
        out.append(
            {
                "clause_uuid": clause["clause_uuid"],
                "agreement_uuid": clause["agreement_uuid"],
                "section_uuid": clause["section_uuid"],
                "article_title": section_row.get("article_title"),
                "section_title": section_row.get("section_title"),
                "clause_text": clause["clause_text"],
                "anchor_label": clause["anchor_label"],
                "source_method": str(clause.get("source_method") or "unknown"),
                "context_type": clause["context_type"],
            }
        )
    return out


def _create_llm_lines(
    *,
    clause_rows: list[TaxClauseRecord],
    section_rows_by_uuid: dict[str, TaxSectionRow],
    taxonomy_json: list[dict[str, Any]],
    model_name: str,
    clauses_per_request: int,
    batch_key: str,
) -> list[dict[str, Any]]:
    llm_rows = _llm_rows_from_clauses(clause_rows, section_rows_by_uuid=section_rows_by_uuid)
    lines: list[dict[str, Any]] = []
    for batch_idx, start in enumerate(range(0, len(llm_rows), clauses_per_request)):
        chunk = llm_rows[start : start + clauses_per_request]
        lines.append(
            build_tax_clause_llm_request_body(
                custom_id=f"{batch_key}:{batch_idx}",
                clause_payloads=[build_tax_clause_prompt_payload(row) for row in chunk],
                taxonomy_json=taxonomy_json,
                model=model_name,
            )
        )
    return lines


def _fetch_unapplied_tax_module_batch(
    conn: Connection,
    schema: str,
    *,
    batch_key: str | None = None,
) -> dict[str, Any] | None:
    batch_key_clause = ""
    params: dict[str, object] = {}
    if batch_key is not None:
        batch_key_clause = "AND batch_key = :batch_key"
        params["batch_key"] = batch_key
    row = conn.execute(
        text(
            f"""
            SELECT
                batch_id,
                status,
                input_file_id,
                output_file_id,
                error_file_id,
                completion_window,
                request_total,
                model_name,
                batch_key
            FROM {schema}.{TAX_MODULE_LLM_BATCHES_TABLE}
            WHERE applied = 0
              {batch_key_clause}
            ORDER BY created_at ASC
            LIMIT 1
            """
        ),
        params,
    ).mappings().first()
    if row is None:
        return None
    return dict(row)


def _fetch_unapplied_tax_module_batches(conn: Connection, schema: str) -> list[dict[str, Any]]:
    rows = conn.execute(
        text(
            f"""
            SELECT
                batch_id,
                status,
                input_file_id,
                output_file_id,
                error_file_id,
                completion_window,
                request_total,
                model_name,
                batch_key
            FROM {schema}.{TAX_MODULE_LLM_BATCHES_TABLE}
            WHERE applied = 0
            ORDER BY created_at ASC
            """
        )
    ).mappings().fetchall()
    return [dict(row) for row in rows]


def _upsert_tax_module_batch_row(
    conn: Connection,
    schema: str,
    *,
    batch: Any,
    completion_window: str,
    request_total: int,
    model_name: str,
    batch_key: str,
) -> None:
    _ = conn.execute(
        text(
            f"""
            INSERT INTO {schema}.{TAX_MODULE_LLM_BATCHES_TABLE} (
                batch_id,
                created_at,
                status,
                input_file_id,
                output_file_id,
                error_file_id,
                completion_window,
                request_total,
                model_name,
                batch_key,
                applied
            ) VALUES (
                :batch_id,
                UTC_TIMESTAMP(),
                :status,
                :input_file_id,
                :output_file_id,
                :error_file_id,
                :completion_window,
                :request_total,
                :model_name,
                :batch_key,
                0
            )
            ON DUPLICATE KEY UPDATE
                status = VALUES(status),
                input_file_id = VALUES(input_file_id),
                output_file_id = VALUES(output_file_id),
                error_file_id = VALUES(error_file_id),
                completion_window = VALUES(completion_window),
                request_total = VALUES(request_total),
                model_name = VALUES(model_name),
                batch_key = VALUES(batch_key)
            """
        ),
        {
            "batch_id": batch.id,
            "status": batch.status,
            "input_file_id": getattr(batch, "input_file_id", None),
            "output_file_id": getattr(batch, "output_file_id", None),
            "error_file_id": getattr(batch, "error_file_id", None),
            "completion_window": completion_window,
            "request_total": request_total,
            "model_name": model_name,
            "batch_key": batch_key,
        },
    )


def _mark_tax_module_batch_applied(conn: Connection, schema: str, *, batch_id: str) -> None:
    _ = conn.execute(
        text(
            f"""
            UPDATE {schema}.{TAX_MODULE_LLM_BATCHES_TABLE}
            SET applied = 1, applied_at = UTC_TIMESTAMP()
            WHERE batch_id = :batch_id
            """
        ),
        {"batch_id": batch_id},
    )


def _lock_tax_module_batch_is_applied(conn: Connection, schema: str, *, batch_id: str) -> bool:
    """Lock the batch row until the transaction ends and say whether it is already applied.

    Two processes can apply one batch (a scoped run applies batches under other keys). The
    second one waits here for the first one's commit, then sees applied = 1 and skips.
    """
    row = conn.execute(
        text(
            f"""
            SELECT applied
            FROM {schema}.{TAX_MODULE_LLM_BATCHES_TABLE}
            WHERE batch_id = :batch_id
            FOR UPDATE
            """
        ),
        {"batch_id": batch_id},
    ).mappings().first()
    return row is not None and bool(row["applied"])


def _delete_tax_clauses_of_agreements(conn: Connection, schema: str, *, agreement_uuids: list[str]) -> None:
    """Delete every tax clause row of these agreements and the tax assignments of those rows.

    Deleting only the unlabeled clauses is not enough: the selection picks an agreement only
    when one of its sections has no tax clause row at all. Rows of other modules stay.
    """
    params = {"agreement_uuids": tuple(agreement_uuids)}
    _ = conn.execute(
        text(
            f"""
            DELETE FROM {schema}.{TAX_CLAUSE_ASSIGNMENTS_TABLE}
            WHERE clause_uuid IN (
                SELECT clause_uuid
                FROM {schema}.{CLAUSES_TABLE}
                WHERE agreement_uuid IN :agreement_uuids
                  AND module = 'tax'
            )
            """
        ).bindparams(bindparam("agreement_uuids", expanding=True)),
        params,
    )
    _ = conn.execute(
        text(
            f"""
            DELETE FROM {schema}.{CLAUSES_TABLE}
            WHERE agreement_uuid IN :agreement_uuids
              AND module = 'tax'
            """
        ).bindparams(bindparam("agreement_uuids", expanding=True)),
        params,
    )


def _fetch_tax_module_requests(
    conn: Connection,
    schema: str,
    *,
    agreement_uuids: list[str],
) -> list[dict[str, Any]]:
    """Return every request row of these agreements, oldest first."""
    if not agreement_uuids:
        return []
    rows = conn.execute(
        text(
            f"""
            SELECT id, batch_id, agreement_uuid, attempt, status
            FROM {schema}.{TAX_MODULE_LLM_REQUESTS_TABLE}
            WHERE agreement_uuid IN :agreement_uuids
            ORDER BY id
            """
        ).bindparams(bindparam("agreement_uuids", expanding=True)),
        {"agreement_uuids": tuple(agreement_uuids)},
    ).mappings().fetchall()
    return [dict(row) for row in rows]


def _next_tax_request_attempts(requests: list[dict[str, Any]], agreement_uuids: list[str]) -> dict[str, int]:
    """Attempt number of the next send: one more than the newest request when that one failed, else 1."""
    newest_by_agreement = {str(row["agreement_uuid"]): row for row in requests}
    attempts: dict[str, int] = {}
    for agreement_uuid in agreement_uuids:
        newest = newest_by_agreement.get(agreement_uuid)
        if newest is not None and newest["status"] == "failed":
            attempts[agreement_uuid] = int(newest["attempt"]) + 1
        else:
            attempts[agreement_uuid] = 1
    return attempts


def _insert_tax_module_requests(
    conn: Connection,
    schema: str,
    *,
    batch_id: str,
    attempt_by_agreement: dict[str, int],
) -> None:
    _ = conn.execute(
        text(
            f"""
            INSERT INTO {schema}.{TAX_MODULE_LLM_REQUESTS_TABLE} (
                batch_id, agreement_uuid, attempt, status, created_at, updated_at
            ) VALUES (
                :batch_id, :agreement_uuid, :attempt, 'pending', UTC_TIMESTAMP(), UTC_TIMESTAMP()
            )
            """
        ),
        [
            {"batch_id": batch_id, "agreement_uuid": agreement_uuid, "attempt": attempt}
            for agreement_uuid, attempt in sorted(attempt_by_agreement.items())
        ],
    )


def _set_pending_tax_module_requests_status(
    conn: Connection,
    schema: str,
    *,
    batch_id: str,
    status: str,
    agreement_uuids: list[str] | None = None,
) -> None:
    """Set the status of this batch's pending request rows: all of them, or those of agreement_uuids."""
    if agreement_uuids is not None and not agreement_uuids:
        return
    params: dict[str, object] = {"batch_id": batch_id, "status": status}
    agreement_clause = ""
    if agreement_uuids is not None:
        agreement_clause = "AND agreement_uuid IN :agreement_uuids"
        params["agreement_uuids"] = tuple(agreement_uuids)
    statement = text(
        f"""
        UPDATE {schema}.{TAX_MODULE_LLM_REQUESTS_TABLE}
        SET status = :status, updated_at = UTC_TIMESTAMP()
        WHERE batch_id = :batch_id
          AND status = 'pending'
          {agreement_clause}
        """
    )
    if agreement_uuids is not None:
        statement = statement.bindparams(bindparam("agreement_uuids", expanding=True))
    _ = conn.execute(statement, params)


def _split_tax_retries(
    requests: list[dict[str, Any]],
    *,
    batch_id: str,
    agreement_uuids: set[str],
) -> tuple[set[str], set[str], set[str]]:
    """Split the agreements of a batch's failed requests into (resend, exhausted, superseded).

    superseded: another batch has a newer request for the agreement (a batch recorded before
    the request table existed has no row, so any row is newer). Its clause rows belong to that
    request and stay. exhausted: this batch's request was attempt TAX_MODULE_MAX_REQUEST_ATTEMPTS
    or later; the clause rows stay so no run sends it again. resend: the rest.
    """
    own: dict[str, dict[str, Any]] = {}
    newest_other_id: dict[str, int] = {}
    for row in requests:
        agreement_uuid = str(row["agreement_uuid"])
        if str(row["batch_id"]) == batch_id:
            own[agreement_uuid] = row
        else:
            newest_other_id[agreement_uuid] = max(int(row["id"]), newest_other_id.get(agreement_uuid, 0))
    superseded = {
        agreement_uuid
        for agreement_uuid in agreement_uuids
        if agreement_uuid in newest_other_id
        and (agreement_uuid not in own or newest_other_id[agreement_uuid] > int(own[agreement_uuid]["id"]))
    }
    exhausted = {
        agreement_uuid
        for agreement_uuid in agreement_uuids - superseded
        if agreement_uuid in own and int(own[agreement_uuid]["attempt"]) >= TAX_MODULE_MAX_REQUEST_ATTEMPTS
    }
    return agreement_uuids - superseded - exhausted, exhausted, superseded


def _format_uuids(uuids: set[str] | list[str]) -> str:
    ordered = sorted(uuids)
    shown = ", ".join(ordered[:_LOGGED_UUIDS_MAX])
    if len(ordered) > _LOGGED_UUIDS_MAX:
        return f"{shown} and {len(ordered) - _LOGGED_UUIDS_MAX} more"
    return shown


def _read_openai_file_text_or_none(client: "OpenAI", file_id: str) -> str | None:
    """Return a file's text, or None when OpenAI answers 404 (the file expired or was deleted).

    The status code is read from the exception so that no openai class is imported here.
    """
    try:
        return read_openai_file_text(client.files.content(file_id))
    except Exception as exc:
        if getattr(exc, "status_code", None) == 404:
            return None
        raise


def _read_tax_module_batch_requests(
    context: AssetExecutionContext,
    client: "OpenAI",
    *,
    batch_id: object,
    input_file_id: object,
) -> dict[str, set[str]] | None:
    """Return the clause UUIDs of each request (by custom_id) that a batch's input file sent.

    Return None when the batch has no input file id, the file is gone at OpenAI (404), or the
    file does not parse (each case logs an ERROR that names the batch). Those cases never
    change on a later try, so the caller handles the batch without its clause list instead of
    failing every later run. Any other read error raises. Reading a file is not billed.
    """
    if not isinstance(input_file_id, str) or not input_file_id:
        context.log.error("tax_module_asset: batch %s has no input file id.", batch_id)
        return None
    in_text = _read_openai_file_text_or_none(client, input_file_id)
    if in_text is None:
        context.log.error("tax_module_asset: the input file %s of batch %s is gone at OpenAI.", input_file_id, batch_id)
        return None
    clause_uuids_by_custom_id: dict[str, set[str]] = {}
    try:
        for line_str in in_text.strip().splitlines():
            if not line_str.strip():
                continue
            request = json.loads(line_str)
            line_clause_uuids = {
                clause_uuid
                for message in request["body"]["input"]
                for clause_uuid in _PROMPT_CLAUSE_UUID_RE.findall(str(message["content"]))
            }
            if not line_clause_uuids:
                raise ValueError(f"no clause UUID in request {request.get('custom_id')!r}")
            clause_uuids_by_custom_id[str(request["custom_id"])] = line_clause_uuids
    except (json.JSONDecodeError, KeyError, TypeError, ValueError) as exc:
        context.log.error(
            "tax_module_asset: the input file %s of batch %s does not parse (%s).",
            input_file_id,
            batch_id,
            exc,
        )
        return None
    return clause_uuids_by_custom_id


class _TaxBatchResults:
    """What a batch's output and error files say about each request (by custom_id)."""

    def __init__(self) -> None:
        self.labels_by_clause_uuid: dict[str, list[str]] = {}
        # Requests the model answered (status 200). An answer may still leave clauses out.
        self.answered: set[str] = set()
        # Requests OpenAI rejected because of the request itself (400, 413 or 422). Such a request
        # fails the same way on every try, so it is not sent again. Every other error status
        # (408, 409, 429, an auth or account error, a 5xx) can pass on a later try.
        self.rejected: set[str] = set()


_REJECTED_REQUEST_STATUS_CODES = frozenset({400, 413, 422})


def _is_rejected_request(raw: dict[str, Any]) -> bool:
    response = raw.get("response")
    status_code = response.get("status_code") if isinstance(response, dict) else None
    return status_code in _REJECTED_REQUEST_STATUS_CODES


def _read_tax_module_batch_results(
    context: AssetExecutionContext,
    *,
    client: "OpenAI",
    batch: Any,
) -> _TaxBatchResults:
    """Read the output file and the error file of a batch, whatever its status.

    An expired or cancelled batch can have an output file with requests that finished and were
    billed, so their labels are applied too. A request with no line in either file, or with a
    429, a 5xx or an error with no response (expired, cancelled), did not reach the model.
    """
    results = _TaxBatchResults()
    for kind in ("output", "error"):
        file_id = getattr(batch, f"{kind}_file_id", None)
        if not file_id:
            continue
        file_text = _read_openai_file_text_or_none(client, str(file_id))
        if file_text is None:
            context.log.error(
                "tax_module_asset: the %s file %s of batch %s is gone at OpenAI; its requests count as "
                + "not reached.",
                kind,
                file_id,
                batch.id,
            )
            continue
        for line_str in file_text.strip().splitlines():
            if not line_str.strip():
                continue
            try:
                raw = json.loads(line_str)
            except json.JSONDecodeError as exc:
                context.log.warning("tax_module_asset: unreadable %s line in batch %s: %s", kind, batch.id, exc)
                continue
            if not isinstance(raw, dict):
                continue
            custom_id = str(raw.get("custom_id"))
            if _is_rejected_request(raw):
                results.rejected.add(custom_id)
                continue
            response = raw.get("response")
            if raw.get("error") or not isinstance(response, dict) or response.get("status_code", 200) != 200:
                continue
            results.answered.add(custom_id)
            try:
                body = response.get("body")
                if not isinstance(body, dict):
                    raise ValueError("Missing body.")
                parsed = parse_tax_clause_llm_response_text(extract_output_text_from_batch_body(body))
                results.labels_by_clause_uuid.update(parsed)
            except (TypeError, ValueError, KeyError, json.JSONDecodeError) as exc:
                context.log.warning("tax_module_asset: parse error for batch line: %s", exc)
    return results


_UNREAD = "unread"


def _resume_and_apply_tax_module_batch(
    context: AssetExecutionContext,
    *,
    engine: Any,
    client: "OpenAI",
    db: DBResource,
    batch_row: dict[str, Any],
    batch_requests: dict[str, set[str]] | None | Literal["unread"] = _UNREAD,
) -> None:
    batch = poll_batch_until_terminal(
        context,
        client,
        str(batch_row["batch_id"]),
        log_prefix="tax_module_asset",
    )
    with engine.begin() as conn:
        _upsert_tax_module_batch_row(
            conn,
            db.database,
            batch=batch,
            completion_window=str(batch_row["completion_window"]),
            request_total=int(batch_row["request_total"]),
            model_name=str(batch_row["model_name"]),
            batch_key=str(batch_row["batch_key"]),
        )
    if batch_requests == _UNREAD:
        batch_requests = _read_tax_module_batch_requests(
            context,
            client,
            batch_id=batch.id,
            input_file_id=getattr(batch, "input_file_id", None) or batch_row.get("input_file_id"),
        )
    if batch.status != "completed":
        context.log.warning(
            "tax_module_asset: batch %s ended with status=%s; only the requests in its output file are applied.",
            batch.id,
            batch.status,
        )
    results = _read_tax_module_batch_results(context, client=client, batch=batch)
    labels_by_clause_uuid = results.labels_by_clause_uuid

    model_name = str(batch_row["model_name"])
    assignments: list[TaxAssignmentRecord] = []
    for clause_uuid, categories in labels_by_clause_uuid.items():
        seen: set[str] = set()
        for category in categories:
            cleaned = category.strip()
            if not cleaned or cleaned in seen:
                continue
            seen.add(cleaned)
            assignments.append(
                {
                    "clause_uuid": clause_uuid,
                    "standard_id": cleaned,
                    "is_gold_label": 1,
                    "model_name": model_name,
                }
            )

    # Stored clause rows mean "labeled or waiting in an unapplied batch". A request that did not
    # reach the model makes its agreements lose all their tax clause rows, in the same
    # transaction as the applied mark, so the next run sends them again. A clause the model left
    # out of an answer, or a request OpenAI rejected with a 400, 413 or 422, keeps its row: sending it again
    # would fail or be billed the same way on every run.
    failed_clause_uuids: set[str] = set()
    kept_clause_uuids: set[str] = set()
    if batch_requests is not None:
        for custom_id, clause_uuids in batch_requests.items():
            if custom_id in results.answered or custom_id in results.rejected:
                kept_clause_uuids.update(clause_uuids - labels_by_clause_uuid.keys())
            else:
                failed_clause_uuids.update(clause_uuids)

    with engine.begin() as conn:
        if _lock_tax_module_batch_is_applied(conn, db.database, batch_id=str(batch.id)):
            context.log.info("tax_module_asset: batch %s is already applied; skipping.", batch.id)
            return
        if assignments:
            upsert_tax_clause_assignments(
                cast(list[dict[str, object]], cast(object, assignments)),
                schema=db.database,
                conn=conn,
            )
        failed_agreement_uuids = _fetch_agreement_uuids_for_tax_clauses(
            conn,
            schema=db.database,
            clause_uuids=sorted(failed_clause_uuids),
        )
        kept_agreement_uuids = (
            _fetch_agreement_uuids_for_tax_clauses(
                conn,
                schema=db.database,
                clause_uuids=sorted(kept_clause_uuids),
            )
            - failed_agreement_uuids
        )
        retry_agreement_uuids, exhausted_agreement_uuids, superseded_agreement_uuids = _split_tax_retries(
            _fetch_tax_module_requests(conn, db.database, agreement_uuids=sorted(failed_agreement_uuids)),
            batch_id=str(batch.id),
            agreement_uuids=failed_agreement_uuids,
        )
        if retry_agreement_uuids:
            _delete_tax_clauses_of_agreements(
                conn,
                db.database,
                agreement_uuids=sorted(retry_agreement_uuids),
            )
        for status, agreement_uuids in (
            ("failed", retry_agreement_uuids),
            ("exhausted", exhausted_agreement_uuids),
            ("superseded", superseded_agreement_uuids),
        ):
            _set_pending_tax_module_requests_status(
                conn,
                db.database,
                batch_id=str(batch.id),
                status=status,
                agreement_uuids=sorted(agreement_uuids),
            )
        _set_pending_tax_module_requests_status(conn, db.database, batch_id=str(batch.id), status="applied")
        _mark_tax_module_batch_applied(conn, db.database, batch_id=str(batch.id))

    if batch_requests is None:
        context.log.error(
            "tax_module_asset: the clauses that batch %s (batch_key=%s) sent are unknown. Applied the %s "
            + "labels its output gave and marked it applied. Its unlabeled clauses keep their rows and are "
            + "not sent again; the forced-relabel SQL in the module docstring sends them again.",
            batch.id,
            batch_row.get("batch_key"),
            len(labels_by_clause_uuid),
        )
    if retry_agreement_uuids:
        context.log.warning(
            "tax_module_asset: batch %s: requests for %s clauses did not reach the model (status=%s). "
            + "Removed all tax clause rows of %s agreements so the next run sends them again: %s.",
            batch.id,
            len(failed_clause_uuids),
            batch.status,
            len(retry_agreement_uuids),
            _format_uuids(retry_agreement_uuids),
        )
    if exhausted_agreement_uuids:
        context.log.warning(
            "tax_module_asset: batch %s: requests for %s agreements did not reach the model on attempt %s or "
            + "later (status=%s). Kept their tax clause rows and marked them exhausted, so no run sends them "
            + "again: %s. To send them again, delete their tax clause rows (SQL in the module docstring).",
            batch.id,
            len(exhausted_agreement_uuids),
            TAX_MODULE_MAX_REQUEST_ATTEMPTS,
            batch.status,
            _format_uuids(exhausted_agreement_uuids),
        )
    if superseded_agreement_uuids:
        context.log.warning(
            "tax_module_asset: batch %s: requests for %s agreements did not reach the model (status=%s), but a "
            + "newer batch sent them again. Kept their tax clause rows for that batch: %s.",
            batch.id,
            len(superseded_agreement_uuids),
            batch.status,
            _format_uuids(superseded_agreement_uuids),
        )
    if kept_clause_uuids:
        context.log.warning(
            "tax_module_asset: batch %s: %s clauses of %s agreements got no label (the model left them out, "
            + "the answer did not parse, or OpenAI rejected the request with a 400, 413 or 422). They keep their rows "
            + "and are not sent again: %s.",
            batch.id,
            len(kept_clause_uuids),
            len(kept_agreement_uuids),
            _format_uuids(kept_agreement_uuids),
        )


def _close_out_tax_module_batch(context: AssetExecutionContext, *, engine: Any, db: DBResource, batch_id: str) -> None:
    """Mark applied a batch whose clauses have no clause row any more: its labels have no row to
    attach to, so reading its output would change nothing."""
    with engine.begin() as conn:
        if _lock_tax_module_batch_is_applied(conn, db.database, batch_id=batch_id):
            return
        _set_pending_tax_module_requests_status(conn, db.database, batch_id=batch_id, status="closed")
        _mark_tax_module_batch_applied(conn, db.database, batch_id=batch_id)
    context.log.info(
        "tax_module_asset: batch %s covers no current tax clause row; marked it applied without reading its output.",
        batch_id,
    )


def _resume_other_tax_module_batches_for_scope(
    context: AssetExecutionContext,
    *,
    engine: Any,
    db: DBResource,
    scoped_uuids: list[str],
    scoped_batch_key: str | None,
    log_prefix: str,
) -> None:
    """Apply unapplied batches recorded under another batch_key that cover this scope.

    A run with a new logical run or a new scope has a new batch_key, so its key lookup misses an
    earlier batch for the same agreements. Their clause rows exist, so without this the run would
    skip those agreements and leave them unlabeled until the manual asset applies the batch.

    Bounded: the run reads the input file of at most TAX_MODULE_MAX_OTHER_KEY_BATCHES_PER_RUN
    batches, oldest first. A batch whose clauses have no clause row is closed out, and a batch
    whose input file is gone or does not parse is applied, so neither is read again by later
    runs. An error while reading one batch's input file skips that batch for this run only.
    With billed providers off the pass is skipped, since it needs an OpenAI client.
    """
    with engine.begin() as conn:
        other_batches = [
            row
            for row in _fetch_unapplied_tax_module_batches(conn, db.database)
            if row["batch_key"] != scoped_batch_key
        ]
    if not other_batches:
        return
    if not billed.billed_providers_allowed():
        context.log.warning(
            "%s: billed providers are off, so this run does not check %s unapplied tax batches under other "
            + "keys. Agreements whose clauses wait in them are skipped.",
            log_prefix,
            len(other_batches),
        )
        return
    if len(other_batches) > TAX_MODULE_MAX_OTHER_KEY_BATCHES_PER_RUN:
        context.log.warning(
            "%s: %s unapplied tax batches under other keys; this run checks the oldest %s and leaves %s. "
            + "08_tax_module_asset with resume_openai_batches=true applies them.",
            log_prefix,
            len(other_batches),
            TAX_MODULE_MAX_OTHER_KEY_BATCHES_PER_RUN,
            len(other_batches) - TAX_MODULE_MAX_OTHER_KEY_BATCHES_PER_RUN,
        )
        other_batches = other_batches[:TAX_MODULE_MAX_OTHER_KEY_BATCHES_PER_RUN]
    client = _oai_client()
    scope = set(scoped_uuids)
    for batch_row in other_batches:
        try:
            batch_requests = _read_tax_module_batch_requests(
                context,
                client,
                batch_id=batch_row["batch_id"],
                input_file_id=batch_row["input_file_id"],
            )
        except Exception as exc:
            context.log.warning(
                "%s: could not read the input file of batch %s (batch_key=%s); skipped for this run: %s",
                log_prefix,
                batch_row["batch_id"],
                batch_row["batch_key"],
                exc,
            )
            continue
        if batch_requests is not None:
            with engine.begin() as conn:
                covered_agreement_uuids = _fetch_agreement_uuids_for_tax_clauses(
                    conn,
                    schema=db.database,
                    clause_uuids=sorted(set[str]().union(*batch_requests.values())),
                )
            if not covered_agreement_uuids:
                _close_out_tax_module_batch(context, engine=engine, db=db, batch_id=str(batch_row["batch_id"]))
                continue
            if not covered_agreement_uuids & scope:
                continue
        context.log.info(
            "%s: applying unapplied batch %s (batch_key=%s), which covers this scope or has no readable input file.",
            log_prefix,
            batch_row["batch_id"],
            batch_row["batch_key"],
        )
        _resume_and_apply_tax_module_batch(
            context,
            engine=engine,
            client=client,
            db=db,
            batch_row=batch_row,
            batch_requests=batch_requests,
        )


def _run_tax_module_for_agreements(
    context: AssetExecutionContext,
    db: DBResource,
    pipeline_config: PipelineConfig,
    *,
    target_agreement_uuids: list[str] | None,
    batch_key_override: str | None = None,
    log_prefix: str,
) -> list[str]:
    agreement_batch_size = pipeline_config.tax_module_agreement_batch_size
    clauses_per_request = pipeline_config.tax_module_llm_clauses_per_request
    if clauses_per_request <= 0:
        raise ValueError("tax_module_llm_clauses_per_request must be > 0.")

    single_batch_run = pipeline_config.runs_single_batch()
    engine = db.get_engine()
    schema = db.database
    last_uuid = ""
    processed_agreement_uuids: list[str] = []
    explicit_scope = target_agreement_uuids is not None
    scoped_uuids = sorted(set(target_agreement_uuids or []))
    if explicit_scope and not scoped_uuids:
        context.log.info("%s: explicit empty scope; no tax-module work to run.", log_prefix)
        return []

    with engine.begin() as conn:
        assert_tables_exist(
            conn,
            schema=schema,
            table_names=(
                CLAUSES_TABLE,
                TAX_CLAUSE_ASSIGNMENTS_TABLE,
                TAX_CLAUSE_TAXONOMY_L1_TABLE,
                TAX_CLAUSE_TAXONOMY_L2_TABLE,
                TAX_CLAUSE_TAXONOMY_L3_TABLE,
                TAX_MODULE_LLM_BATCHES_TABLE,
            ),
        )
        try:
            assert_tables_exist(conn, schema=schema, table_names=(TAX_MODULE_LLM_REQUESTS_TABLE,))
        except RuntimeError as exc:
            raise RuntimeError(f"{exc} Run {TAX_MODULE_LLM_REQUESTS_MIGRATION} before this asset.") from exc

    label_model_name = pipeline_config.tax_module_llm_model
    # None turns the model rule off in the selection and in the compare.
    relabel_on_model_change = pipeline_config.tax_module_relabel_on_model_change
    relabel_model_name = label_model_name if relabel_on_model_change else None
    if relabel_model_name is None:
        with engine.begin() as conn:
            other_model_count = _count_agreements_with_other_model_labels(
                conn,
                schema=schema,
                scoped_uuids=scoped_uuids or None,
                label_model_name=label_model_name,
            )
        if other_model_count:
            context.log.warning(
                "%s: %s agreements have tax labels from a model other than %s. They are not sent again "
                + "because tax_module_relabel_on_model_change=false.",
                log_prefix,
                other_model_count,
                label_model_name,
            )

    scoped_batch_key = batch_key_override or (agreement_batch_key(scoped_uuids) if scoped_uuids else None)
    if not pipeline_config.resume_openai_batches:
        with engine.begin() as conn:
            unapplied_batches = _fetch_unapplied_tax_module_batches(conn, schema)
        if unapplied_batches:
            context.log.warning(
                "%s: resume_openai_batches=false, so %s unapplied tax batches stay unapplied (%s). "
                + "Agreements whose clauses wait in them are skipped. 08_tax_module_asset with "
                + "resume_openai_batches=true applies them.",
                log_prefix,
                len(unapplied_batches),
                ", ".join(str(row["batch_id"]) for row in unapplied_batches),
            )
    elif scoped_uuids:
        _resume_other_tax_module_batches_for_scope(
            context,
            engine=engine,
            db=db,
            scoped_uuids=scoped_uuids,
            scoped_batch_key=scoped_batch_key,
            log_prefix=log_prefix,
        )
    while True:
        if pipeline_config.resume_openai_batches:
            with engine.begin() as conn:
                existing_batch = _fetch_unapplied_tax_module_batch(
                    conn,
                    schema,
                    batch_key=scoped_batch_key,
                )
            if existing_batch is not None:
                context.log.info(
                    "%s: resuming unapplied batch %s.",
                    log_prefix,
                    existing_batch["batch_id"],
                )
                _resume_and_apply_tax_module_batch(
                    context,
                    engine=engine,
                    client=_oai_client(),
                    db=db,
                    batch_row=existing_batch,
                )
                # A scoped run selects its scope once, so it goes on to that selection after a
                # resume. Otherwise the chunks of its scope with no committed batch would never
                # be sent: a managed stage is marked completed when this function returns.
                if single_batch_run and not scoped_uuids:
                    break
                continue

        with engine.begin() as conn:
            tax_section_standard_ids = _fetch_tax_section_standard_ids(conn, schema)
            agreement_uuids = _select_agreement_batch(
                conn,
                schema=schema,
                agreement_batch_size=max(agreement_batch_size, len(scoped_uuids) or agreement_batch_size),
                last_uuid=last_uuid,
                tax_section_standard_ids=tax_section_standard_ids,
                scoped_uuids=scoped_uuids or None,
                label_model_name=relabel_model_name,
            )
        if not agreement_uuids:
            break

        agreement_uuid_chunks = _chunk_agreement_uuids(
            agreement_uuids,
            chunk_size=TAX_MODULE_MAX_AGREEMENTS_PER_OPENAI_BATCH,
        )
        batch_key = scoped_batch_key or agreement_batch_key(agreement_uuids)
        taxonomy_json: list[dict[str, Any]] | None = None
        batch_rows: list[dict[str, Any]] = []
        for agreement_uuid_chunk in agreement_uuid_chunks:
            with engine.begin() as conn:
                section_rows = _fetch_sections_for_agreements(
                    conn,
                    schema=schema,
                    agreement_uuids=agreement_uuid_chunk,
                )
                stored_clause_uuids_by_agreement = _fetch_tax_clause_uuids_by_agreement(
                    conn,
                    schema=schema,
                    agreement_uuids=agreement_uuid_chunk,
                )
                label_models_by_agreement = (
                    {}
                    if relabel_model_name is None
                    else _fetch_tax_label_models_by_agreement(
                        conn,
                        schema=schema,
                        agreement_uuids=agreement_uuid_chunk,
                    )
                )
            processed_agreement_uuids.extend(agreement_uuid_chunk)
            all_clause_rows = _build_clause_rows(
                section_rows=section_rows,
                tax_section_standard_ids=tax_section_standard_ids,
            )
            # The selection also returns agreements whose clause rows are already current: a
            # section can match the SQL filter and fail is_tax_related_section, and the clause
            # rows of a chunk committed before a failed run are current too. Sending those
            # again would bill a second batch for the same clauses.
            changed_agreement_uuids = _agreements_with_changed_clauses(
                agreement_uuid_chunk,
                clause_rows=all_clause_rows,
                stored_clause_uuids_by_agreement=stored_clause_uuids_by_agreement,
                label_models_by_agreement=label_models_by_agreement,
                model_name=relabel_model_name,
            )
            if not changed_agreement_uuids:
                context.log.info(
                    "%s: tax clauses already current for %s agreements.",
                    log_prefix,
                    len(agreement_uuid_chunk),
                )
                continue
            changed_agreement_uuid_set = set(changed_agreement_uuids)
            clause_rows = [
                clause for clause in all_clause_rows if clause["agreement_uuid"] in changed_agreement_uuid_set
            ]

            if not clause_rows:
                with engine.begin() as conn:
                    _insert_clauses_for_agreements(
                        conn,
                        schema=schema,
                        agreement_uuids=changed_agreement_uuids,
                        clause_rows=clause_rows,
                    )
                context.log.info(
                    "%s: no tax clauses extracted for %s agreements.",
                    log_prefix,
                    len(changed_agreement_uuids),
                )
                continue

            section_rows_by_uuid = {row["section_uuid"]: row for row in section_rows}
            sent_agreement_uuids = sorted({clause["agreement_uuid"] for clause in clause_rows})
            with engine.begin() as conn:
                if taxonomy_json is None:
                    taxonomy_json = _fetch_taxonomy_json(conn, schema)
                attempt_by_agreement = _next_tax_request_attempts(
                    _fetch_tax_module_requests(conn, schema, agreement_uuids=sent_agreement_uuids),
                    sent_agreement_uuids,
                )
            lines = _create_llm_lines(
                clause_rows=clause_rows,
                section_rows_by_uuid=section_rows_by_uuid,
                taxonomy_json=taxonomy_json,
                model_name=pipeline_config.tax_module_llm_model,
                clauses_per_request=clauses_per_request,
                batch_key=batch_key,
            )

            client = _oai_client()
            _, batch = submit_jsonl_batch(client, lines, filename=TAX_MODULE_LLM_REQUEST_FILENAME)
            # OpenAI now runs and bills this batch, so commit its record at once: a later
            # chunk's failure must not roll it back. The resume lookup finds the batch row by
            # batch_key, its output is applied to these clause rows, and the current clause
            # rows keep a rerun from sending these agreements again.
            with engine.begin() as conn:
                _insert_clauses_for_agreements(
                    conn,
                    schema=schema,
                    agreement_uuids=changed_agreement_uuids,
                    clause_rows=clause_rows,
                )
                _upsert_tax_module_batch_row(
                    conn,
                    schema,
                    batch=batch,
                    completion_window=COMPLETION_WINDOW,
                    request_total=len(lines),
                    model_name=pipeline_config.tax_module_llm_model,
                    batch_key=batch_key,
                )
                _insert_tax_module_requests(
                    conn,
                    schema,
                    batch_id=str(batch.id),
                    attempt_by_agreement=attempt_by_agreement,
                )
            context.log.info(
                "%s: created batch %s with %s requests for %s agreements.",
                log_prefix,
                batch.id,
                len(lines),
                len(changed_agreement_uuids),
            )
            batch_rows.append(
                {
                    "batch_id": batch.id,
                    "completion_window": COMPLETION_WINDOW,
                    "request_total": len(lines),
                    "model_name": pipeline_config.tax_module_llm_model,
                    "batch_key": batch_key,
                }
            )

        last_uuid = agreement_uuids[-1]

        for batch_row in batch_rows:
            _resume_and_apply_tax_module_batch(
                context,
                engine=engine,
                client=_oai_client(),
                db=db,
                batch_row=batch_row,
            )

        if scoped_uuids:
            break
        # A single_batch run stops after the selection that sent a batch. A selection whose
        # agreements were all current sends nothing, so the run goes on past it.
        if single_batch_run and batch_rows:
            break

    return sorted(set(processed_agreement_uuids))


@dg.asset(deps=[sections_asset], name="08_tax_module_asset")
def tax_module_asset(
    context: AssetExecutionContext,
    db: DBResource,
    pipeline_config: PipelineConfig,
) -> list[str]:
    """Manual tax-module entrypoint for generic sections runs."""
    return _run_tax_module_for_agreements(
        context,
        db,
        pipeline_config,
        target_agreement_uuids=None,
        log_prefix="tax_module_asset",
    )


def _run_xml_pipeline_tax_module(
    context: AssetExecutionContext,
    db: DBResource,
    pipeline_config: PipelineConfig,
    *,
    section_agreement_uuids: list[str],
    log_prefix: str,
) -> list[str]:
    # The XML pipelines have no logical run state, so a skip only logs and
    # reports that no agreement was processed. No asset consumes this output.
    if not pipeline_config.enable_tax_taxonomy:
        context.log.info(
            "%s: skipping tax taxonomy because enable_tax_taxonomy=false.",
            log_prefix,
        )
        return []
    return _run_tax_module_for_agreements(
        context,
        db,
        pipeline_config,
        target_agreement_uuids=section_agreement_uuids,
        log_prefix=log_prefix,
    )


@dg.asset(
    name="08-01_tax_module_from_fresh_xml",
    ins={"section_agreement_uuids": dg.AssetIn(key=sections_from_fresh_xml_asset.key)},
)
def tax_module_from_fresh_xml_asset(
    context: AssetExecutionContext,
    db: DBResource,
    pipeline_config: PipelineConfig,
    section_agreement_uuids: list[str],
) -> list[str]:
    return _run_xml_pipeline_tax_module(
        context,
        db,
        pipeline_config,
        section_agreement_uuids=section_agreement_uuids,
        log_prefix="tax_module_from_fresh_xml_asset",
    )


@dg.asset(
    name="08-02_tax_module_from_repair_xml",
    ins={"section_agreement_uuids": dg.AssetIn(key=sections_from_repair_xml_asset.key)},
)
def tax_module_from_repair_xml_asset(
    context: AssetExecutionContext,
    db: DBResource,
    pipeline_config: PipelineConfig,
    section_agreement_uuids: list[str],
) -> list[str]:
    return _run_xml_pipeline_tax_module(
        context,
        db,
        pipeline_config,
        section_agreement_uuids=section_agreement_uuids,
        log_prefix="tax_module_from_repair_xml_asset",
    )


def _run_managed_tax_module_asset(
    context: AssetExecutionContext,
    *,
    db: DBResource,
    pipeline_config: PipelineConfig,
    job_name: str,
    stage_name: str,
    fallback_agreement_uuids: list[str],
    log_prefix: str,
    skip_if_completed: bool = False,
) -> list[str]:
    if skip_if_completed:
        should_skip, current_stage = should_skip_managed_stage(
            context=context,
            db=db,
            job_name=job_name,
            stage_name=stage_name,
        )
        if should_skip:
            context.log.info(
                "%s: skipping because logical run already reached %s.",
                log_prefix,
                current_stage,
            )
            return []

    scope_uuids = load_active_scope_for_job(
        context,
        db=db,
        job_name=job_name,
        fallback_agreement_uuids=fallback_agreement_uuids,
    )
    if not pipeline_config.enable_tax_taxonomy:
        context.log.info(
            "%s: skipping tax taxonomy because enable_tax_taxonomy=false.",
            log_prefix,
        )
        mark_logical_run_stage_completed(
            context=context,
            db=db,
            job_name=job_name,
            stage_name=stage_name,
        )
        return scope_uuids

    active_run = load_active_logical_run(context=context, db=db, job_name=job_name)
    processed_agreement_uuids = _run_tax_module_for_agreements(
        context,
        db,
        pipeline_config,
        target_agreement_uuids=scope_uuids,
        batch_key_override=build_logical_batch_key(
            logical_run_id=None if active_run is None else str(active_run["logical_run_id"]),
            stage_name=stage_name,
            default_key=agreement_batch_key(scope_uuids) if scope_uuids else None,
        ),
        log_prefix=log_prefix,
    )
    mark_logical_run_stage_completed(
        context=context,
        db=db,
        job_name=job_name,
        stage_name=stage_name,
    )
    return processed_agreement_uuids


@dg.asset(
    name="08-03_regular_ingest_tax_module_asset",
    ins={"section_agreement_uuids": dg.AssetIn(key=regular_ingest_taxonomy_llm_asset.key)},
)
def regular_ingest_tax_module_asset(
    context: AssetExecutionContext,
    db: DBResource,
    pipeline_config: PipelineConfig,
    section_agreement_uuids: list[str],
) -> list[str]:
    return _run_managed_tax_module_asset(
        context,
        db=db,
        pipeline_config=pipeline_config,
        job_name="regular_ingest",
        stage_name="regular_ingest_tax_module",
        fallback_agreement_uuids=section_agreement_uuids,
        log_prefix="regular_ingest_tax_module_asset",
        skip_if_completed=True,
    )


@dg.asset(
    name="08-04_ingestion_cleanup_a_tax_module_asset",
    ins={"section_agreement_uuids": dg.AssetIn(key=ingestion_cleanup_a_taxonomy_llm_asset.key)},
)
def ingestion_cleanup_a_tax_module_asset(
    context: AssetExecutionContext,
    db: DBResource,
    pipeline_config: PipelineConfig,
    section_agreement_uuids: list[str],
) -> list[str]:
    return _run_managed_tax_module_asset(
        context,
        db=db,
        pipeline_config=pipeline_config,
        job_name="ingestion_cleanup_a",
        stage_name="ingestion_cleanup_a_tax_module",
        fallback_agreement_uuids=section_agreement_uuids,
        log_prefix="ingestion_cleanup_a_tax_module_asset",
        skip_if_completed=True,
    )


@dg.asset(
    name="08-05_ingestion_cleanup_b_tax_module_asset",
    ins={"section_agreement_uuids": dg.AssetIn(key=ingestion_cleanup_b_taxonomy_llm_asset.key)},
)
def ingestion_cleanup_b_tax_module_asset(
    context: AssetExecutionContext,
    db: DBResource,
    pipeline_config: PipelineConfig,
    section_agreement_uuids: list[str],
) -> list[str]:
    return _run_managed_tax_module_asset(
        context,
        db=db,
        pipeline_config=pipeline_config,
        job_name="ingestion_cleanup_b",
        stage_name="ingestion_cleanup_b_tax_module",
        fallback_agreement_uuids=section_agreement_uuids,
        log_prefix="ingestion_cleanup_b_tax_module_asset",
        skip_if_completed=True,
    )


@dg.asset(
    name="08-06_ingestion_cleanup_c_tax_module_asset",
    ins={"section_agreement_uuids": dg.AssetIn(key=ingestion_cleanup_c_taxonomy_llm_asset.key)},
)
def ingestion_cleanup_c_tax_module_asset(
    context: AssetExecutionContext,
    db: DBResource,
    pipeline_config: PipelineConfig,
    section_agreement_uuids: list[str],
) -> list[str]:
    return _run_managed_tax_module_asset(
        context,
        db=db,
        pipeline_config=pipeline_config,
        job_name="ingestion_cleanup_c",
        stage_name="ingestion_cleanup_c_tax_module",
        fallback_agreement_uuids=section_agreement_uuids,
        log_prefix="ingestion_cleanup_c_tax_module_asset",
        skip_if_completed=True,
    )


@dg.asset(
    name="08-07_ingestion_cleanup_d_tax_module_asset",
    ins={"section_agreement_uuids": dg.AssetIn(key=ingestion_cleanup_d_taxonomy_llm_asset.key)},
)
def ingestion_cleanup_d_tax_module_asset(
    context: AssetExecutionContext,
    db: DBResource,
    pipeline_config: PipelineConfig,
    section_agreement_uuids: list[str],
) -> list[str]:
    return _run_managed_tax_module_asset(
        context,
        db=db,
        pipeline_config=pipeline_config,
        job_name="ingestion_cleanup_d",
        stage_name="ingestion_cleanup_d_tax_module",
        fallback_agreement_uuids=section_agreement_uuids,
        log_prefix="ingestion_cleanup_d_tax_module_asset",
        skip_if_completed=True,
    )
