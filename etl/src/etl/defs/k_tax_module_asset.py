# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false, reportAny=false, reportDeprecated=false, reportExplicitAny=false
"""Tax module: extract tax clauses from sections and label them with an OpenAI batch.

An agreement is sent when its extracted tax clauses differ from its stored tax clause rows, or
when its stored labels came from a model other than tax_module_llm_model. A clause that its
batch did not label (the batch failed, expired or was cancelled, or its request failed or did
not parse) loses its clause row when the batch is applied, so the next run sends its agreement
again. A change to the prompt or to the tax taxonomy tables relabels nothing by itself. To
relabel agreements on purpose, first check that no unapplied batch covers them
(SELECT batch_id FROM tax_module_llm_batches WHERE applied = 0 returns no row), then delete
their tax clause rows; the next run sends them again:

    DELETE a FROM tax_clause_assignments a
    JOIN clauses c ON c.clause_uuid = a.clause_uuid
    WHERE c.module = 'tax' AND c.agreement_uuid IN (...);
    DELETE FROM clauses WHERE module = 'tax' AND agreement_uuid IN (...);
"""

import io
import re
import json
import os
from typing import TYPE_CHECKING, Any, cast

import dagster as dg
from dagster import AssetExecutionContext
from sqlalchemy import bindparam, text
from sqlalchemy.engine import Connection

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
    create_responses_batch_once,
    extract_output_text_from_batch_body,
    poll_batch_until_terminal,
    read_openai_file_text,
)
from etl.utils.schema_guards import assert_tables_exist

if TYPE_CHECKING:
    from openai import OpenAI


CLAUSES_TABLE = "clauses"
TAX_CLAUSE_ASSIGNMENTS_TABLE = "tax_clause_assignments"
TAX_CLAUSE_TAXONOMY_L1_TABLE = "tax_clause_taxonomy_l1"
TAX_CLAUSE_TAXONOMY_L2_TABLE = "tax_clause_taxonomy_l2"
TAX_CLAUSE_TAXONOMY_L3_TABLE = "tax_clause_taxonomy_l3"
TAX_MODULE_LLM_BATCHES_TABLE = "tax_module_llm_batches"
TAX_MODULE_LLM_REQUEST_FILENAME = "tax_module_llm_requests.jsonl"
TAX_MODULE_LLM_COMPLETION_WINDOW = "24h"
TAX_MODULE_MAX_AGREEMENTS_PER_OPENAI_BATCH = 250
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
    from openai import OpenAI

    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise ValueError("OPENAI_API_KEY is required for tax_module_asset.")
    return OpenAI(api_key=api_key)


def _fetch_taxonomy_json(conn: Connection, schema: str) -> list[dict[str, Any]]:
    rows = conn.execute(
        text(
            f"""
            SELECT
                l1.standard_id AS l1_standard_id,
                l1.label AS l1_label,
                l2.standard_id AS l2_standard_id,
                l2.label AS l2_label,
                l3.standard_id AS l3_standard_id,
                l3.label AS l3_label
            FROM {schema}.{TAX_CLAUSE_TAXONOMY_L1_TABLE} l1
            LEFT JOIN {schema}.{TAX_CLAUSE_TAXONOMY_L2_TABLE} l2
                ON l1.standard_id = l2.parent_id
            LEFT JOIN {schema}.{TAX_CLAUSE_TAXONOMY_L3_TABLE} l3
                ON l2.standard_id = l3.parent_id
            ORDER BY l1.standard_id, l2.standard_id, l3.standard_id
            """
        )
    ).mappings().fetchall()
    return [dict(row) for row in rows]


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
    label_model_name: str,
) -> list[str]:
    candidate_sql, params = _tax_candidate_sql(
        section_ids=tax_section_standard_ids,
        standard_id_column_sql="COALESCE(s.section_standard_id_gold_label, s.section_standard_id, '')",
    )
    query_params: dict[str, object] = {
        "last_uuid": last_uuid,
        "lim": agreement_batch_size,
        "label_model_name": label_model_name,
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
          AND (
            ({candidate_sql} AND c.clause_uuid IS NULL)
            OR EXISTS (
                SELECT 1
                FROM {schema}.{CLAUSES_TABLE} lc
                JOIN {schema}.{TAX_CLAUSE_ASSIGNMENTS_TABLE} la
                  ON la.clause_uuid = lc.clause_uuid
                WHERE lc.agreement_uuid = s.agreement_uuid
                  AND lc.module = 'tax'
                  AND la.model_name IS NOT NULL
                  AND la.model_name <> :label_model_name
            )
          )
        ORDER BY s.agreement_uuid
        LIMIT :lim
        """
    )
    if scoped_uuids:
        query = query.bindparams(bindparam("agreement_uuids", expanding=True))
    rows = conn.execute(query, query_params).scalars().all()
    return [str(row) for row in rows]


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
    model_name: str,
) -> list[str]:
    extracted_clause_uuids_by_agreement: dict[str, set[str]] = {}
    for clause in clause_rows:
        extracted_clause_uuids_by_agreement.setdefault(clause["agreement_uuid"], set()).add(clause["clause_uuid"])
    return [
        agreement_uuid
        for agreement_uuid in agreement_uuids
        if extracted_clause_uuids_by_agreement.get(agreement_uuid, set())
        != stored_clause_uuids_by_agreement.get(agreement_uuid, set())
        or bool(label_models_by_agreement.get(agreement_uuid, set()) - {model_name})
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


def _delete_tax_clauses(conn: Connection, schema: str, *, clause_uuids: list[str]) -> None:
    params = {"clause_uuids": tuple(clause_uuids)}
    _ = conn.execute(
        text(
            f"""
            DELETE FROM {schema}.{TAX_CLAUSE_ASSIGNMENTS_TABLE}
            WHERE clause_uuid IN :clause_uuids
            """
        ).bindparams(bindparam("clause_uuids", expanding=True)),
        params,
    )
    _ = conn.execute(
        text(
            f"""
            DELETE FROM {schema}.{CLAUSES_TABLE}
            WHERE clause_uuid IN :clause_uuids
              AND module = 'tax'
            """
        ).bindparams(bindparam("clause_uuids", expanding=True)),
        params,
    )


def _read_tax_module_batch_clause_uuids(client: "OpenAI", *, input_file_id: object) -> set[str]:
    """Return the clause UUIDs that a batch's input file sent. Reading a file is not billed."""
    if not isinstance(input_file_id, str) or not input_file_id:
        raise ValueError(f"Tax-module batch has no input_file_id: {input_file_id!r}.")
    in_text = read_openai_file_text(client.files.content(input_file_id))
    clause_uuids: set[str] = set()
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
            raise ValueError(f"No clause UUID in request {request.get('custom_id')!r} of file {input_file_id}.")
        clause_uuids.update(line_clause_uuids)
    return clause_uuids


def _read_tax_module_batch_labels(
    context: AssetExecutionContext,
    *,
    client: "OpenAI",
    batch: Any,
) -> dict[str, list[str]]:
    output_file_id = getattr(batch, "output_file_id", None)
    if not output_file_id:
        context.log.warning("tax_module_asset: batch %s has no output_file_id.", batch.id)
        return {}

    out_text = read_openai_file_text(client.files.content(output_file_id))
    payload_by_clause_uuid: dict[str, list[str]] = {}
    for line_str in out_text.strip().splitlines():
        if not line_str.strip():
            continue
        try:
            raw = json.loads(line_str)
            response = raw.get("response")
            if not isinstance(response, dict):
                raise ValueError("Missing response.")
            body = response.get("body")
            if not isinstance(body, dict):
                raise ValueError("Missing body.")
            parsed = parse_tax_clause_llm_response_text(extract_output_text_from_batch_body(body))
            payload_by_clause_uuid.update(parsed)
        except (TypeError, ValueError, KeyError, json.JSONDecodeError) as exc:
            context.log.warning("tax_module_asset: parse error for batch line: %s", exc)
    return payload_by_clause_uuid


def _resume_and_apply_tax_module_batch(
    context: AssetExecutionContext,
    *,
    engine: Any,
    client: "OpenAI",
    db: DBResource,
    batch_row: dict[str, Any],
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
    batch_clause_uuids = _read_tax_module_batch_clause_uuids(
        client,
        input_file_id=getattr(batch, "input_file_id", None) or batch_row.get("input_file_id"),
    )
    labels_by_clause_uuid: dict[str, list[str]] = {}
    if batch.status == "completed":
        labels_by_clause_uuid = _read_tax_module_batch_labels(context, client=client, batch=batch)
    else:
        context.log.warning(
            "tax_module_asset: batch %s ended with status=%s; no assignments applied.",
            batch.id,
            batch.status,
        )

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
    # Stored clause rows mean "labeled or waiting in an unapplied batch": the run loop skips an
    # agreement whose stored clauses equal its extracted ones. A clause this batch did not label
    # (failed, expired or cancelled batch, failed request, unparsable output) therefore loses its
    # row, in the same transaction as the applied mark, and the next run sends its agreement again.
    unlabeled_clause_uuids = sorted(batch_clause_uuids - labels_by_clause_uuid.keys())
    with engine.begin() as conn:
        if assignments:
            upsert_tax_clause_assignments(
                cast(list[dict[str, object]], cast(object, assignments)),
                schema=db.database,
                conn=conn,
            )
        if unlabeled_clause_uuids:
            _delete_tax_clauses(conn, db.database, clause_uuids=unlabeled_clause_uuids)
        _mark_tax_module_batch_applied(conn, db.database, batch_id=str(batch.id))
    if unlabeled_clause_uuids:
        context.log.warning(
            "tax_module_asset: batch %s left %s of %s clauses unlabeled; their clause rows were "
            + "removed so the next run sends their agreements again.",
            batch.id,
            len(unlabeled_clause_uuids),
            len(batch_clause_uuids),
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
    """
    with engine.begin() as conn:
        other_batches = [
            row
            for row in _fetch_unapplied_tax_module_batches(conn, db.database)
            if row["batch_key"] != scoped_batch_key
        ]
    if not other_batches:
        return
    client = _oai_client()
    scope = set(scoped_uuids)
    for batch_row in other_batches:
        batch_clause_uuids = _read_tax_module_batch_clause_uuids(client, input_file_id=batch_row["input_file_id"])
        with engine.begin() as conn:
            covered_agreement_uuids = _fetch_agreement_uuids_for_tax_clauses(
                conn,
                schema=db.database,
                clause_uuids=sorted(batch_clause_uuids),
            )
        if not covered_agreement_uuids & scope:
            continue
        context.log.info(
            "%s: applying unapplied batch %s (batch_key=%s), which covers this scope.",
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
                label_model_name=pipeline_config.tax_module_llm_model,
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
                label_models_by_agreement = _fetch_tax_label_models_by_agreement(
                    conn,
                    schema=schema,
                    agreement_uuids=agreement_uuid_chunk,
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
                model_name=pipeline_config.tax_module_llm_model,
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
            if taxonomy_json is None:
                with engine.begin() as conn:
                    taxonomy_json = _fetch_taxonomy_json(conn, schema)
            lines = _create_llm_lines(
                clause_rows=clause_rows,
                section_rows_by_uuid=section_rows_by_uuid,
                taxonomy_json=taxonomy_json,
                model_name=pipeline_config.tax_module_llm_model,
                clauses_per_request=clauses_per_request,
                batch_key=batch_key,
            )

            jsonl_buf = io.StringIO()
            for line in lines:
                _ = jsonl_buf.write(json.dumps(line, ensure_ascii=False) + "\n")
            jsonl_bytes = io.BytesIO(jsonl_buf.getvalue().encode("utf-8"))
            jsonl_bytes.name = TAX_MODULE_LLM_REQUEST_FILENAME
            client = _oai_client()
            input_file = client.files.create(purpose="batch", file=jsonl_bytes)
            batch = create_responses_batch_once(
                client,
                input_file_id=input_file.id,
                completion_window=TAX_MODULE_LLM_COMPLETION_WINDOW,
            )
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
                    completion_window=TAX_MODULE_LLM_COMPLETION_WINDOW,
                    request_total=len(lines),
                    model_name=pipeline_config.tax_module_llm_model,
                    batch_key=batch_key,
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
                    "completion_window": TAX_MODULE_LLM_COMPLETION_WINDOW,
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
    if not getattr(pipeline_config, "enable_tax_taxonomy", False):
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
