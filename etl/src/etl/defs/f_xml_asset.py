"""Assemble tagged sections into XML documents and verify XML tree structure."""
# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false, reportAny=false, reportDeprecated=false, reportExplicitAny=false, reportPrivateUsage=false

import io
import json
from typing import TYPE_CHECKING, Any, Dict, List, Tuple

import pandas as pd

import dagster as dg
from dagster import AssetExecutionContext
from sqlalchemy import bindparam, text
from sqlalchemy.engine import Connection

from etl.utils import billed
from etl.defs.c_tagging_asset import (
    ingestion_cleanup_a_tagging_asset,
    regular_ingest_tagging_asset,
    tagging_asset,
)
from etl.defs.resources import DBResource, PipelineConfig
from etl.domain.f_xml import generate_xml
from etl.domain.xml_df_repairs import apply_safe_xml_tag_repairs_to_df
from etl.defs.xml_verify_flow import _classify_rows_for_verify
from etl.domain.xml_hard_rules import (
    XML_REASON_LLM_INVALID,
    XML_REASON_XML_PARSE_FAILURE as XML_REASON_XML_PARSE_FAILURE,
    extract_toc_section_sequences as extract_toc_section_sequences,
    find_hard_rule_violations as find_hard_rule_violations,
)
from etl.utils.db_utils import upsert_xml
from etl.utils.batch_keys import agreement_version_batch_key
from etl.utils.logical_job_runs import (
    build_logical_batch_key,
    load_active_logical_run,
    load_active_scope_for_job,
    mark_logical_run_stage_completed,
    run_managed_stage,
    should_skip_managed_stage,
    start_or_resume_logical_run,
)
from etl.utils.openai_batch import (
    create_responses_batch_once,
    extract_output_text_from_batch_body,
    poll_batch_until_terminal,
    read_openai_file_text,
)
from etl.utils.latest_sections_search import refresh_latest_sections_search
from etl.utils.pipeline_state_sql import (
    canonical_fresh_xml_build_queue_sql,
    canonical_fresh_xml_verify_queue_sql,
)
from etl.utils.schema_guards import assert_tables_exist

if TYPE_CHECKING:
    from openai import OpenAI


XML_VERIFY_BATCH_SCOPE_DEFAULT = "default"
XML_VERIFY_BATCH_SCOPE_REPAIR = "repair"


def _oai_client() -> "OpenAI":
    return billed.openai_client("xml_verify_asset")


def _fetch_unpulled_xml_verify_batch(
    conn: Connection,
    schema: str,
    batch_scope: str,
    batch_key: str | None = None,
) -> Dict[str, Any] | None:
    if batch_key is None:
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
                    batch_scope,
                    batch_key
                FROM {schema}.xml_verify_batches
                WHERE pulled = 0
                  AND batch_scope = :batch_scope
                ORDER BY created_at ASC
                LIMIT 1
                """
            ),
            {"batch_scope": batch_scope},
        ).mappings().first()
    else:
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
                    batch_scope,
                    batch_key
                FROM {schema}.xml_verify_batches
                WHERE pulled = 0
                  AND batch_scope = :batch_scope
                  AND batch_key = :batch_key
                ORDER BY created_at ASC
                LIMIT 1
                """
            ),
            {"batch_scope": batch_scope, "batch_key": batch_key},
        ).mappings().first()
    if row is None:
        return None
    return dict(row)


def _upsert_xml_verify_batch_row(
    conn: Connection,
    schema: str,
    *,
    batch: Any,
    completion_window: str,
    request_total: int,
    batch_scope: str,
    batch_key: str | None,
) -> None:
    _ = conn.execute(
        text(
            f"""
            INSERT INTO {schema}.xml_verify_batches (
                batch_id,
                created_at,
                status,
                input_file_id,
                output_file_id,
                error_file_id,
                completion_window,
                request_total,
                batch_scope,
                batch_key,
                pulled
            )
            VALUES (
                :batch_id,
                UTC_TIMESTAMP(),
                :status,
                :input_file_id,
                :output_file_id,
                :error_file_id,
                :completion_window,
                :request_total,
                :batch_scope,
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
                batch_scope = VALUES(batch_scope),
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
            "batch_scope": batch_scope,
            "batch_key": batch_key,
        },
    )


def _mark_xml_verify_batch_pulled(conn: Connection, schema: str, batch_id: str) -> None:
    _ = conn.execute(
        text(
            f"""
            UPDATE {schema}.xml_verify_batches
            SET pulled = 1, pulled_at = UTC_TIMESTAMP()
            WHERE batch_id = :batch_id
            """
        ),
        {"batch_id": batch_id},
    )


def _load_xml_verify_batch_agreement_uuids(
    client: "OpenAI",
    batch_row: Dict[str, Any],
) -> List[str]:
    input_file_id = batch_row.get("input_file_id")
    if not input_file_id:
        raise ValueError("xml verify batch row has no input_file_id")

    raw_text = read_openai_file_text(client.files.content(str(input_file_id))).strip()
    if not raw_text:
        raise ValueError(f"xml verify batch input file {input_file_id} is empty")

    agreement_uuids: set[str] = set()
    for line in raw_text.splitlines():
        payload = json.loads(line)
        custom_id = payload.get("custom_id")
        if not isinstance(custom_id, str):
            raise ValueError("xml verify batch input line is missing string custom_id")
        agreement_uuid, _ = _parse_custom_id(custom_id)
        agreement_uuids.add(agreement_uuid)

    if not agreement_uuids:
        raise ValueError("xml verify batch input file contained no agreement targets")
    return sorted(agreement_uuids)


def _resume_xml_verify_batch(
    context: AssetExecutionContext,
    engine: Any,
    client: "OpenAI",
    *,
    schema: str,
    xml_table: str,
    batch_scope: str,
    batch_row: Dict[str, Any],
    agreement_uuids: List[str],
    log_prefix: str,
    hard_invalid_updated: int,
) -> List[str]:
    batch_id = str(batch_row["batch_id"])
    batch_key = batch_row.get("batch_key")
    context.log.info(
        "%s: resuming unpulled batch %s for %s agreements.",
        log_prefix,
        batch_id,
        len(agreement_uuids),
    )
    batch = poll_batch_until_terminal(
        context,
        client,
        batch_id,
        log_prefix=log_prefix,
    )
    request_total = int(batch_row["request_total"])
    with engine.begin() as conn:
        _upsert_xml_verify_batch_row(
            conn,
            schema,
            batch=batch,
            completion_window=str(batch_row["completion_window"]),
            request_total=request_total,
            batch_scope=batch_scope,
            batch_key=str(batch_key) if batch_key is not None else None,
        )

    if batch.status != "completed":
        context.log.warning(
            "%s: resumed batch %s ended with status=%s; no status updates applied.",
            log_prefix,
            batch.id,
            batch.status,
        )
        with engine.begin() as conn:
            _mark_xml_verify_batch_pulled(conn, schema, str(batch.id))
        return agreement_uuids

    updated, parse_errors = _apply_xml_verify_batch_output(
        context=context,
        engine=engine,
        client=client,
        xml_table=xml_table,
        xml_status_reasons_table=f"{schema}.xml_status_reasons",
        batch=batch,
        log_prefix=log_prefix,
    )
    with engine.begin() as conn:
        _mark_xml_verify_batch_pulled(conn, schema, str(batch.id))
    context.log.info(
        "%s: resumed batch %s completed; updated=%s, parse_errors=%s, hard_invalid_updated=%s",
        log_prefix,
        batch.id,
        updated,
        parse_errors,
        hard_invalid_updated,
    )

    return agreement_uuids


def _fetch_latest_verified_agreement_uuids(
    conn: Connection,
    *,
    xml_table: str,
    agreement_uuids: List[str],
) -> List[str]:
    if not agreement_uuids:
        return []
    rows = conn.execute(
        text(
            f"""
            SELECT agreement_uuid
            FROM {xml_table}
            WHERE agreement_uuid IN :auuids
              AND latest = 1
              AND status = 'verified'
            ORDER BY agreement_uuid ASC
            """
        ).bindparams(bindparam("auuids", expanding=True)),
        {"auuids": tuple(sorted(set(agreement_uuids)))},
    ).scalars().all()
    return [str(row) for row in rows]


def _parse_xml_verify_response_text(raw_text: str) -> str | None:
    obj = json.loads(raw_text)
    if not isinstance(obj, dict):
        raise ValueError("Response JSON is not an object.")
    if "status" not in obj:
        raise ValueError("Missing required key: status")

    status = obj["status"]
    if status == "null":
        return None
    if status is None:
        return None
    if status not in ("verified", "invalid"):
        raise ValueError(f"Invalid status: {status}")
    return str(status)


def _parse_custom_id(custom_id: str) -> Tuple[str, int]:
    parts = custom_id.split("|")
    if len(parts) != 2:
        raise ValueError(f"Unexpected custom_id format: {custom_id}")
    agreement_uuid = parts[0]
    version = int(parts[1])
    return agreement_uuid, version


def _dedupe_reason_rows(reason_rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    deduped: List[Dict[str, Any]] = []
    seen: set[Tuple[str, str, str]] = set()
    for row in reason_rows:
        reason_code = str(row["reason_code"])
        reason_detail = None if row.get("reason_detail") is None else str(row["reason_detail"])
        page_uuid = None if row.get("page_uuid") is None else str(row["page_uuid"])
        key = (reason_code, reason_detail or "", page_uuid or "")
        if key in seen:
            continue
        seen.add(key)
        deduped.append(
            {
                "reason_code": reason_code,
                "reason_detail": reason_detail,
                "page_uuid": page_uuid,
            }
        )
    return deduped


def _normalized_reason_row_key(row: Dict[str, Any]) -> Tuple[str, str, str]:
    reason_code = str(row["reason_code"])
    reason_detail = None if row.get("reason_detail") is None else str(row["reason_detail"])
    page_uuid = None if row.get("page_uuid") is None else str(row["page_uuid"])
    return (reason_code, reason_detail or "", page_uuid or "")


def _normalized_reason_row_keys(reason_rows: List[Dict[str, Any]]) -> Tuple[Tuple[str, str, str], ...]:
    deduped_rows = _dedupe_reason_rows(reason_rows)
    return tuple(sorted(_normalized_reason_row_key(row) for row in deduped_rows))


def _fetch_existing_reason_rows(
    conn: Connection,
    xml_status_reasons_table: str,
    *,
    agreement_uuid: str,
    version: int,
) -> List[Dict[str, Any]]:
    rows = conn.execute(
        text(
            f"""
            SELECT reason_code, reason_detail, page_uuid
            FROM {xml_status_reasons_table}
            WHERE agreement_uuid = :agreement_uuid
              AND xml_version = :version
            """
        ),
        {"agreement_uuid": agreement_uuid, "version": version},
    ).mappings().fetchall()
    return [
        {
            "reason_code": str(row["reason_code"]),
            "reason_detail": None if row.get("reason_detail") is None else str(row["reason_detail"]),
            "page_uuid": None if row.get("page_uuid") is None else str(row["page_uuid"]),
        }
        for row in rows
    ]


def _reason_rows_changed(
    existing_reason_rows: List[Dict[str, Any]],
    new_reason_rows: List[Dict[str, Any]],
) -> bool:
    return _normalized_reason_row_keys(existing_reason_rows) != _normalized_reason_row_keys(new_reason_rows)


def _replace_xml_status_reasons(
    conn: Connection,
    xml_status_reasons_table: str,
    *,
    agreement_uuid: str,
    version: int,
    reason_rows: List[Dict[str, Any]],
) -> None:
    _ = conn.execute(
        text(
            f"""
            DELETE FROM {xml_status_reasons_table}
            WHERE agreement_uuid = :agreement_uuid
              AND xml_version = :version
            """
        ),
        {"agreement_uuid": agreement_uuid, "version": version},
    )

    deduped_rows = _dedupe_reason_rows(reason_rows)
    if not deduped_rows:
        return

    insert_q = text(
        f"""
        INSERT INTO {xml_status_reasons_table} (
            agreement_uuid,
            xml_version,
            reason_code,
            reason_detail,
            page_uuid,
            created_at
        )
        VALUES (
            :agreement_uuid,
            :version,
            :reason_code,
            :reason_detail,
            :page_uuid,
            UTC_TIMESTAMP()
        )
        """
    )
    for row in deduped_rows:
        _ = conn.execute(
            insert_q,
            {
                "agreement_uuid": agreement_uuid,
                "version": version,
                "reason_code": row["reason_code"],
                "reason_detail": row["reason_detail"][:16000] if row["reason_detail"] is not None else None,
                "page_uuid": row["page_uuid"],
            },
        )


def _set_xml_status_with_reasons(
    conn: Connection,
    xml_table: str,
    xml_status_reasons_table: str,
    *,
    agreement_uuid: str,
    version: int,
    status: str | None,
    reason_rows: List[Dict[str, Any]],
) -> int:
    deduped_rows = _dedupe_reason_rows(reason_rows)
    existing_reason_rows = _fetch_existing_reason_rows(
        conn,
        xml_status_reasons_table,
        agreement_uuid=agreement_uuid,
        version=version,
    )
    primary_reason_code = deduped_rows[0]["reason_code"] if status == "invalid" and deduped_rows else None
    _raw_detail = deduped_rows[0]["reason_detail"] if status == "invalid" and deduped_rows else None
    primary_reason_detail = _raw_detail[:16000] if _raw_detail is not None else None
    result = conn.execute(
        text(
            f"""
            UPDATE {xml_table}
            SET status = :status,
                status_source = 'asset',
                status_reason_code = :reason_code,
                status_reason_detail = :reason_detail
            WHERE agreement_uuid = :agreement_uuid
              AND version = :version
              AND (
                NOT (status <=> :status)
                OR NOT (status_source <=> 'asset')
                OR NOT (status_reason_code <=> :reason_code)
                OR NOT (status_reason_detail <=> :reason_detail)
              )
            """
        ),
        {
            "agreement_uuid": agreement_uuid,
            "version": version,
            "status": status,
            "reason_code": primary_reason_code,
            "reason_detail": primary_reason_detail,
        },
    )
    _replace_xml_status_reasons(
        conn,
        xml_status_reasons_table,
        agreement_uuid=agreement_uuid,
        version=version,
        reason_rows=deduped_rows if status == "invalid" else [],
    )
    if status == "invalid" and _reason_rows_changed(existing_reason_rows, deduped_rows):
        _ = conn.execute(
            text(
                f"""
                UPDATE {xml_table}
                SET ai_repair_attempted = 0
                WHERE agreement_uuid = :agreement_uuid
                  AND version = :version
                  AND ai_repair_attempted = 1
                """
            ),
            {"agreement_uuid": agreement_uuid, "version": version},
        )
    return int(result.rowcount or 0)


def _xml_llm_verification_enabled(pipeline_config: PipelineConfig) -> bool:
    raw_value = getattr(pipeline_config, "xml_enable_llm_verification", None)
    if raw_value is None:
        return True
    return bool(raw_value)


def _mark_xml_rows_verified(
    conn: Connection,
    xml_table: str,
    xml_status_reasons_table: str,
    *,
    rows: List[Tuple[str, int]],
) -> int:
    updated = 0
    for agreement_uuid, version in rows:
        updated += _set_xml_status_with_reasons(
            conn,
            xml_table,
            xml_status_reasons_table,
            agreement_uuid=agreement_uuid,
            version=version,
            status="verified",
            reason_rows=[],
        )
    return updated


def _apply_xml_verify_batch_output(
    context: AssetExecutionContext,
    engine: Any,
    client: "OpenAI",
    xml_table: str,
    xml_status_reasons_table: str,
    batch: Any,
    *,
    log_prefix: str = "xml_verify_asset",
) -> Tuple[int, int]:
    output_file_id = getattr(batch, "output_file_id", None)
    if not output_file_id:
        context.log.warning("%s: batch has no output_file_id.", log_prefix)
        return 0, 0

    out_content = client.files.content(output_file_id)
    out_text = read_openai_file_text(out_content)

    updated = 0
    parse_errors = 0
    lines = [line for line in out_text.strip().splitlines() if line.strip()]
    context.log.info(
        "%s: applying batch output for responses_total=%s.",
        log_prefix,
        len(lines),
    )
    with engine.begin() as conn:
        for line_str in lines:
            try:
                raw = json.loads(line_str)
                custom_id = raw.get("custom_id")
                resp = raw.get("response")
                if not custom_id or not resp:
                    raise ValueError("Missing custom_id or response.")
                agreement_uuid, version = _parse_custom_id(str(custom_id))

                status_code = resp.get("status_code")
                if status_code not in (200, 201, 202):
                    raise ValueError(f"Unexpected status_code={status_code}")
                body = resp.get("body")
                if not isinstance(body, dict):
                    raise ValueError("Missing response body.")

                raw_text = extract_output_text_from_batch_body(body)
                parsed_status = _parse_xml_verify_response_text(raw_text)
                reason_rows: List[Dict[str, Any]] = []
                if parsed_status == "invalid":
                    reason_rows.append(
                        {
                            "reason_code": XML_REASON_LLM_INVALID,
                            "reason_detail": None,
                            "page_uuid": None,
                        }
                    )

                updated += _set_xml_status_with_reasons(
                    conn,
                    xml_table,
                    xml_status_reasons_table,
                    agreement_uuid=agreement_uuid,
                    version=version,
                    status=parsed_status,
                    reason_rows=reason_rows,
                )
            except Exception as e:
                parse_errors += 1
                context.log.warning("%s: parse/apply error: %s", log_prefix, e)
    context.log.info(
        "%s: applied batch output responses=%s/%s, updated=%s, parse_errors=%s",
        log_prefix,
        len(lines),
        len(lines),
        updated,
        parse_errors,
    )
    return updated, parse_errors


def _run_xml_build_for_agreements(
    context: AssetExecutionContext,
    *,
    db: DBResource,
    pipeline_config: PipelineConfig,
    target_agreement_uuids: list[str] | None,
    log_prefix: str,
) -> List[str]:
    agreement_batch_size = pipeline_config.xml_agreement_batch_size
    single_batch_run = pipeline_config.runs_single_batch()

    engine = db.get_engine()
    schema = db.database
    agreements_table = f"{schema}.agreements"
    pages_table = f"{schema}.pages"
    tagged_outputs_table = f"{schema}.tagged_outputs"
    xml_table = f"{schema}.xml"
    explicit_scope = target_agreement_uuids is not None
    scoped_uuids = sorted(set(target_agreement_uuids or []))
    if explicit_scope and not scoped_uuids:
        context.log.info("%s: explicit empty scope; no XML build work to run.", log_prefix)
        return []

    if pipeline_config.resume_openai_batches:
        with engine.begin() as conn:
            stranded_verify_batch = _fetch_unpulled_xml_verify_batch(
                conn,
                schema,
                batch_scope=XML_VERIFY_BATCH_SCOPE_DEFAULT,
            )
        if stranded_verify_batch is not None:
            context.log.info(
                "%s: deferring new XML generation because unpulled verify batch %s is waiting to resume.",
                log_prefix,
                stranded_verify_batch["batch_id"],
            )
            return []

    last_uuid = ""
    built_agreement_uuids: List[str] = []
    while True:
        with engine.begin() as conn:
            if scoped_uuids:
                agreement_uuids = (
                    conn.execute(
                        text(canonical_fresh_xml_build_queue_sql(schema, scoped=True)).bindparams(
                            bindparam("auuids", expanding=True)
                        ),
                        {"limit": max(agreement_batch_size, len(scoped_uuids)), "auuids": tuple(scoped_uuids)},
                    )
                    .scalars()
                    .all()
                )
            else:
                agreement_uuids = (
                    conn.execute(
                        text(canonical_fresh_xml_build_queue_sql(schema)),
                        {"limit": agreement_batch_size, "last_uuid": last_uuid},
                    )
                    .scalars()
                    .all()
                )

            if not agreement_uuids:
                break

            rows = (
                conn.execute(
                    text(
                        f"""
                    SELECT
                    p.agreement_uuid,
                    p.page_uuid,
                    p.page_order,
                    p.raw_page_content,
                    coalesce(p.gold_label, p.source_page_type) as source_page_type,
                    case
                        when coalesce(p.gold_label, p.source_page_type) = 'body' then
                            coalesce(
                                tgo.tagged_text_gold,
                                tgo.tagged_text_corrected,
                                tgo.tagged_text,
                                p.processed_page_content
                            )
                        else p.processed_page_content
                    end as tagged_output,
                    url,
                    filing_date,
                    source_is_txt,
                    source_is_html
                    FROM {pages_table} p
                    JOIN {agreements_table} a on p.agreement_uuid = a.agreement_uuid
                    LEFT JOIN {tagged_outputs_table} tgo
                    ON p.page_uuid = tgo.page_uuid
                    WHERE p.agreement_uuid IN :uuids
                    ORDER BY p.agreement_uuid, p.page_order
                """
                    ),
                    {"uuids": tuple(agreement_uuids)},
                )
                .mappings()
                .fetchall()
            )

            df = pd.DataFrame(rows)
            existing_versions = conn.execute(
                text(f"""
                    SELECT agreement_uuid, MAX(version) as max_version
                    FROM {xml_table}
                    WHERE agreement_uuid IN :uuids
                    GROUP BY agreement_uuid
                """),
                {"uuids": tuple(agreement_uuids)},
            ).mappings().fetchall()

            version_map = {row["agreement_uuid"]: row["max_version"] + 1 for row in existing_versions}
            df = apply_safe_xml_tag_repairs_to_df(
                df,
                context=context,
                log_prefix=log_prefix,
            )
            xml, xml_generation_failures = generate_xml(df, version_map)
            for failure in xml_generation_failures:
                context.log.warning(
                    "%s: skipping XML generation due to parse error for agreement_uuid=%s: %s",
                    log_prefix,
                    failure.agreement_uuid,
                    failure.error,
                )

            if not xml:
                if scoped_uuids:
                    break
                last_uuid = agreement_uuids[-1]
                if single_batch_run:
                    break
                continue

            generated_agreement_uuids = [str(item.agreement_uuid) for item in xml]
            built_agreement_uuids.extend(generated_agreement_uuids)

            upsert_xml(xml, db.database, conn)
            _ = conn.execute(
                text(
                    f"""
                    UPDATE {xml_table} x
                    JOIN (
                        SELECT agreement_uuid, MAX(version) AS max_version
                        FROM {xml_table}
                        WHERE agreement_uuid IN :uuids
                        GROUP BY agreement_uuid
                    ) m ON x.agreement_uuid = m.agreement_uuid
                    SET x.latest = CASE
                        WHEN x.version = m.max_version THEN 1
                        ELSE 0
                    END
                    WHERE x.agreement_uuid IN :uuids
                    """
                ).bindparams(bindparam("uuids", expanding=True)),
                {"uuids": generated_agreement_uuids},
            )
            refreshed = refresh_latest_sections_search(
                conn,
                db.database,
                generated_agreement_uuids,
            )
            context.log.info(
                "%s: generated XML for %s agreements; refreshed latest_sections_search rows=%s",
                log_prefix,
                len(generated_agreement_uuids),
                refreshed,
            )

            if scoped_uuids:
                break

            last_uuid = agreement_uuids[-1]

        if single_batch_run:
            break

    return sorted(set(built_agreement_uuids))


@dg.asset(deps=[tagging_asset], name="04-01_build_xml")
def xml_asset(
    context: AssetExecutionContext,
    db: DBResource,
    pipeline_config: PipelineConfig,
) -> List[str]:
    """
    Assemble tagged sections into XML documents.

    Re-creates XML for agreements where tagged_outputs have been updated since the last XML creation.
    Maintains version numbers and tracks creation dates.
    
    Args:
        context: Dagster execution context.
        db: Database resource for connection.
        pipeline_config: Pipeline configuration.
    """
    context.log.info("Running XML generation")
    built_agreement_uuids = _run_xml_build_for_agreements(
        context,
        db=db,
        pipeline_config=pipeline_config,
        target_agreement_uuids=None,
        log_prefix="xml_asset",
    )
    return built_agreement_uuids


def _select_cleanup_c_scope(
    *,
    db: DBResource,
    pipeline_config: PipelineConfig,
) -> List[str]:
    agreement_batch_size = pipeline_config.xml_agreement_batch_size
    single_batch_run = pipeline_config.runs_single_batch()
    engine = db.get_engine()
    schema = db.database
    last_uuid = ""
    selected_agreement_uuids: List[str] = []

    while True:
        with engine.begin() as conn:
            agreement_uuids = [
                str(row)
                for row in conn.execute(
                    text(canonical_fresh_xml_build_queue_sql(schema)),
                    {"limit": agreement_batch_size, "last_uuid": last_uuid},
                ).scalars().all()
            ]

        if not agreement_uuids:
            break

        selected_agreement_uuids.extend(agreement_uuids)
        last_uuid = agreement_uuids[-1]

        if single_batch_run:
            break

    return sorted(set(selected_agreement_uuids))


@dg.asset(
    name="04-01_regular_ingest_build_xml",
    ins={"tagged_agreement_uuids": dg.AssetIn(key=regular_ingest_tagging_asset.key)},
)
def regular_ingest_xml_asset(
    context: AssetExecutionContext,
    db: DBResource,
    pipeline_config: PipelineConfig,
    tagged_agreement_uuids: List[str],
) -> List[str]:
    scope_uuids = load_active_scope_for_job(
        context,
        db=db,
        job_name="regular_ingest",
        fallback_agreement_uuids=tagged_agreement_uuids,
    )

    def _build_xml() -> List[str]:
        built_agreement_uuids = _run_xml_build_for_agreements(
            context,
            db=db,
            pipeline_config=pipeline_config,
            target_agreement_uuids=scope_uuids,
            log_prefix="regular_ingest_xml_asset",
        )
        return built_agreement_uuids

    return run_managed_stage(
        context=context,
        db=db,
        job_name="regular_ingest",
        stage_name="regular_ingest_build_xml",
        log_prefix="regular_ingest_xml_asset",
        skip_if_completed=True,
        skip_value=scope_uuids,
        body=_build_xml,
    )


@dg.asset(
    name="04-03_ingestion_cleanup_a_build_xml",
    ins={"tagged_agreement_uuids": dg.AssetIn(key=ingestion_cleanup_a_tagging_asset.key)},
)
def ingestion_cleanup_a_xml_asset(
    context: AssetExecutionContext,
    db: DBResource,
    pipeline_config: PipelineConfig,
    tagged_agreement_uuids: List[str],
) -> List[str]:
    scope_uuids = load_active_scope_for_job(
        context,
        db=db,
        job_name="ingestion_cleanup_a",
        fallback_agreement_uuids=tagged_agreement_uuids,
    )

    def _build_xml() -> List[str]:
        built_agreement_uuids = _run_xml_build_for_agreements(
            context,
            db=db,
            pipeline_config=pipeline_config,
            target_agreement_uuids=scope_uuids,
            log_prefix="ingestion_cleanup_a_xml_asset",
        )
        return built_agreement_uuids

    return run_managed_stage(
        context=context,
        db=db,
        job_name="ingestion_cleanup_a",
        stage_name="ingestion_cleanup_a_build_xml",
        log_prefix="ingestion_cleanup_a_xml_asset",
        skip_if_completed=True,
        skip_value=scope_uuids,
        body=_build_xml,
    )


@dg.asset(name="04-05_ingestion_cleanup_c_build_xml")
def ingestion_cleanup_c_xml_asset(
    context: AssetExecutionContext,
    db: DBResource,
    pipeline_config: PipelineConfig,
) -> List[str]:
    selected_scope = _select_cleanup_c_scope(
        db=db,
        pipeline_config=pipeline_config,
    )
    logical_run = start_or_resume_logical_run(
        context,
        db=db,
        pipeline_config=pipeline_config,
        job_name="ingestion_cleanup_c",
        initial_stage="ingestion_cleanup_c_build_xml",
        selected_agreement_uuids=selected_scope,
    )
    scope_uuids = logical_run.agreement_uuids if logical_run is not None else []

    def _build_xml() -> List[str]:
        built_agreement_uuids = _run_xml_build_for_agreements(
            context,
            db=db,
            pipeline_config=pipeline_config,
            target_agreement_uuids=scope_uuids,
            log_prefix="ingestion_cleanup_c_xml_asset",
        )
        return built_agreement_uuids

    return run_managed_stage(
        context=context,
        db=db,
        job_name="ingestion_cleanup_c",
        stage_name="ingestion_cleanup_c_build_xml",
        log_prefix="ingestion_cleanup_c_xml_asset",
        skip_if_completed=True,
        skip_value=[],
        body=_build_xml,
    )


@dg.asset(
    name="04-02_verify_xml",
    ins={"built_xml_agreement_uuids": dg.AssetIn(key=xml_asset.key)},
)
def xml_verify_asset(
    context: AssetExecutionContext,
    db: DBResource,
    pipeline_config: PipelineConfig,
    built_xml_agreement_uuids: List[str],
) -> List[str]:
    agreement_batch_size = pipeline_config.xml_agreement_batch_size
    llm_verification_enabled = _xml_llm_verification_enabled(pipeline_config)
    resume_openai_batches = (
        pipeline_config.resume_openai_batches and llm_verification_enabled
    )
    target_agreement_uuids = sorted(set(built_xml_agreement_uuids))

    engine = db.get_engine()
    schema = db.database
    xml_table = f"{schema}.xml"
    client = _oai_client() if llm_verification_enabled else None

    with engine.begin() as conn:
        assert_tables_exist(conn, schema=schema, table_names=("xml_verify_batches", "xml_status_reasons"))

    if resume_openai_batches:
        assert client is not None
        with engine.begin() as conn:
            stranded_batch = _fetch_unpulled_xml_verify_batch(
                conn,
                schema,
                batch_scope=XML_VERIFY_BATCH_SCOPE_DEFAULT,
            )
        if stranded_batch is not None:
            try:
                stranded_agreement_uuids = _load_xml_verify_batch_agreement_uuids(
                    client,
                    stranded_batch,
                )
            except Exception as e:
                context.log.warning(
                    "xml_verify_asset: failed to load agreement scope for unpulled batch %s: %s",
                    stranded_batch["batch_id"],
                    e,
                )
            else:
                target_scope = set(target_agreement_uuids)
                stranded_scope = set(stranded_agreement_uuids)
                if not target_scope or target_scope != stranded_scope:
                    return _resume_xml_verify_batch(
                        context,
                        engine,
                        client,
                        schema=schema,
                        xml_table=xml_table,
                        batch_scope=XML_VERIFY_BATCH_SCOPE_DEFAULT,
                        batch_row=stranded_batch,
                        agreement_uuids=stranded_agreement_uuids,
                        log_prefix="xml_verify_asset",
                        hard_invalid_updated=0,
                    )

    if not target_agreement_uuids:
        context.log.info("xml_verify_asset: no upstream agreements from xml_asset.")
        return []
    if len(target_agreement_uuids) > agreement_batch_size:
        raise ValueError(
            "xml_verify_asset received more upstream agreements than xml_agreement_batch_size; "
            + "run-scoped XML verification accepts at most one upstream XML batch."
        )

    queue_q = text(canonical_fresh_xml_verify_queue_sql(schema, scoped=True)).bindparams(
        bindparam("auuids", expanding=True)
    )
    with engine.begin() as conn:
        eligible_uuids = conn.execute(
            queue_q,
            {"lim": agreement_batch_size, "auuids": target_agreement_uuids},
        ).scalars().all()
    if not eligible_uuids:
        context.log.info(
            "xml_verify_asset: no upstream-selected XML rows with status IS NULL, latest=1, and ai_repair_attempted=0."
        )
        return []

    select_q = text(
        f"""
        SELECT agreement_uuid, version, xml
        FROM {xml_table}
        WHERE agreement_uuid IN :auuids
          AND latest = 1
        ORDER BY agreement_uuid ASC
        """
    ).bindparams(bindparam("auuids", expanding=True))
    with engine.begin() as conn:
        rows = conn.execute(
            select_q,
            {"auuids": tuple(eligible_uuids)},
        ).mappings().fetchall()

    selected_for_verify = [str(row["agreement_uuid"]) for row in rows]

    lines, direct_verify_rows, hard_invalid_rows = _classify_rows_for_verify(
        rows,
        llm_verification_enabled=llm_verification_enabled,
        include_toc_context=True,
    )

    hard_invalid_updated = 0
    if hard_invalid_rows:
        xml_status_reasons_table = f"{schema}.xml_status_reasons"
        with engine.begin() as conn:
            for row in hard_invalid_rows:
                hard_invalid_updated += _set_xml_status_with_reasons(
                    conn,
                    xml_table,
                    xml_status_reasons_table,
                    agreement_uuid=str(row["agreement_uuid"]),
                    version=int(row["version"]),
                    status="invalid",
                    reason_rows=list(row["reason_rows"]),
                )

        sample_reasons = ", ".join(
            f"{r['agreement_uuid']}@v{r['version']}[{r['reason_rows'][0]['reason_code']}]: {r['reason_rows'][0]['reason_detail']}"
            for r in hard_invalid_rows[:3]
        )
        context.log.info(
            "xml_verify_asset: hard-rule invalidated %s XML rows before LLM. samples=%s",
            len(hard_invalid_rows),
            sample_reasons,
        )
        reason_counts: Dict[str, int] = {}
        for row in hard_invalid_rows:
            reason_codes = {
                str(reason_row["reason_code"])
                for reason_row in list(row["reason_rows"])
            }
            for reason_code in reason_codes:
                reason_counts[reason_code] = reason_counts.get(reason_code, 0) + 1
        context.log.info(
            "xml_verify_asset: hard-rule reason counts=%s",
            reason_counts,
        )

    if not llm_verification_enabled:
        direct_verified_updated = 0
        if direct_verify_rows:
            with engine.begin() as conn:
                direct_verified_updated = _mark_xml_rows_verified(
                    conn,
                    xml_table,
                    f"{schema}.xml_status_reasons",
                    rows=direct_verify_rows,
                )
        context.log.info(
            "xml_verify_asset: bypassed LLM verification by config; directly verified=%s, hard_invalid_updated=%s",
            direct_verified_updated,
            hard_invalid_updated,
        )
        return selected_for_verify

    if not lines:
        context.log.info(
            "xml_verify_asset: no LLM submissions required after hard-rule checks; hard_invalid_updated=%s",
            hard_invalid_updated,
        )
        return selected_for_verify

    llm_targets = sorted({_parse_custom_id(str(line["custom_id"])) for line in lines})
    if not llm_targets:
        raise ValueError("xml_verify_asset: no (agreement_uuid, version) targets derived from LLM lines.")
    verify_batch_key = agreement_version_batch_key(llm_targets)
    context.log.info(
        "xml_verify_asset: selected agreements=%s, llm_requests=%s, hard_invalid=%s",
        len(selected_for_verify),
        len(lines),
        len(hard_invalid_rows),
    )
    assert client is not None

    if resume_openai_batches:
        with engine.begin() as conn:
            existing_batch = _fetch_unpulled_xml_verify_batch(
                conn,
                schema,
                batch_scope=XML_VERIFY_BATCH_SCOPE_DEFAULT,
                batch_key=verify_batch_key,
            )
        if existing_batch is not None:
            context.log.info(
                "xml_verify_asset: resuming matching unpulled batch %s for batch_key=%s.",
                existing_batch["batch_id"],
                verify_batch_key[:12],
            )
            return _resume_xml_verify_batch(
                context,
                engine,
                client,
                schema=schema,
                xml_table=xml_table,
                batch_scope=XML_VERIFY_BATCH_SCOPE_DEFAULT,
                batch_row=existing_batch,
                agreement_uuids=selected_for_verify,
                log_prefix="xml_verify_asset",
                hard_invalid_updated=hard_invalid_updated,
            )

    jsonl_buf = io.StringIO()
    for line in lines:
        _ = jsonl_buf.write(json.dumps(line, ensure_ascii=False) + "\n")
    jsonl_bytes = io.BytesIO(jsonl_buf.getvalue().encode("utf-8"))
    jsonl_bytes.name = "xml_verify_requests.jsonl"

    input_file = client.files.create(purpose="batch", file=jsonl_bytes)
    completion_window = "24h"
    batch = create_responses_batch_once(
        client,
        input_file_id=input_file.id,
        completion_window=completion_window,
    )
    with engine.begin() as conn:
        _upsert_xml_verify_batch_row(
            conn,
            schema,
            batch=batch,
            completion_window=completion_window,
            request_total=len(lines),
            batch_scope=XML_VERIFY_BATCH_SCOPE_DEFAULT,
            batch_key=verify_batch_key,
        )
    context.log.info(
        f"xml_verify_asset: created batch {batch.id} with {len(lines)} requests; polling until complete."
    )

    final_batch = poll_batch_until_terminal(
        context,
        client,
        batch.id,
        log_prefix="xml_verify_asset",
    )
    with engine.begin() as conn:
        _upsert_xml_verify_batch_row(
            conn,
            schema,
            batch=final_batch,
            completion_window=completion_window,
            request_total=len(lines),
            batch_scope=XML_VERIFY_BATCH_SCOPE_DEFAULT,
            batch_key=verify_batch_key,
        )

    if final_batch.status != "completed":
        context.log.warning(
            f"xml_verify_asset: batch {final_batch.id} ended with status={final_batch.status}; no status updates applied."
        )
        with engine.begin() as conn:
            _mark_xml_verify_batch_pulled(conn, schema, final_batch.id)
        return selected_for_verify

    updated, parse_errors = _apply_xml_verify_batch_output(
        context=context,
        engine=engine,
        client=client,
        xml_table=xml_table,
        xml_status_reasons_table=f"{schema}.xml_status_reasons",
        batch=final_batch,
        log_prefix="xml_verify_asset",
    )
    with engine.begin() as conn:
        _mark_xml_verify_batch_pulled(conn, schema, final_batch.id)
    context.log.info(
        f"xml_verify_asset: batch {final_batch.id} completed; updated={updated}, parse_errors={parse_errors}, hard_invalid_updated={hard_invalid_updated}"
    )

    return selected_for_verify


def _run_scoped_fresh_xml_verify(
    context: AssetExecutionContext,
    db: DBResource,
    pipeline_config: PipelineConfig,
    *,
    target_scope: List[str],
    job_name: str,
    stage_name: str,
    log_prefix: str,
    empty_scope_message: str,
    no_eligible_message: str,
    request_filename_prefix: str,
    mark_stage_on_empty_scope: bool = False,
    mark_stage_on_no_eligible: bool = False,
) -> List[str]:
    agreement_batch_size = pipeline_config.xml_agreement_batch_size
    llm_verification_enabled = _xml_llm_verification_enabled(pipeline_config)
    resume_openai_batches = (
        pipeline_config.resume_openai_batches and llm_verification_enabled
    )
    target_agreement_uuids = sorted(set(target_scope))

    engine = db.get_engine()
    schema = db.database
    xml_table = f"{schema}.xml"
    client = _oai_client() if llm_verification_enabled else None

    with engine.begin() as conn:
        assert_tables_exist(conn, schema=schema, table_names=("xml_verify_batches", "xml_status_reasons"))

    should_skip, current_stage = should_skip_managed_stage(
        context=context,
        db=db,
        job_name=job_name,
        stage_name=stage_name,
    )
    if should_skip:
        context.log.info("%s: skipping because logical run already reached %s.", log_prefix, current_stage)
        return []

    if not target_agreement_uuids:
        context.log.info(empty_scope_message)
        if mark_stage_on_empty_scope:
            mark_logical_run_stage_completed(context=context, db=db, job_name=job_name, stage_name=stage_name)
        return []

    queue_q = text(canonical_fresh_xml_verify_queue_sql(schema, scoped=True)).bindparams(
        bindparam("auuids", expanding=True)
    )
    with engine.begin() as conn:
        eligible_uuids = [
            str(row)
            for row in conn.execute(
                queue_q,
                {"lim": max(agreement_batch_size, len(target_agreement_uuids)), "auuids": target_agreement_uuids},
            ).scalars().all()
        ]
    if not eligible_uuids:
        context.log.info(no_eligible_message)
        if mark_stage_on_no_eligible:
            mark_logical_run_stage_completed(context=context, db=db, job_name=job_name, stage_name=stage_name)
        return []

    select_q = text(
        f"""
        SELECT agreement_uuid, version, xml
        FROM {xml_table}
        WHERE agreement_uuid IN :auuids
          AND latest = 1
        ORDER BY agreement_uuid ASC
        """
    ).bindparams(bindparam("auuids", expanding=True))

    verified_agreement_uuids: set[str] = set()
    for start in range(0, len(eligible_uuids), agreement_batch_size):
        chunk_uuids = eligible_uuids[start : start + agreement_batch_size]
        with engine.begin() as conn:
            rows = conn.execute(select_q, {"auuids": tuple(chunk_uuids)}).mappings().fetchall()

        selected_for_verify = [str(row["agreement_uuid"]) for row in rows]
        lines, direct_verify_rows, hard_invalid_rows = _classify_rows_for_verify(
            rows,
            llm_verification_enabled=llm_verification_enabled,
            include_toc_context=True,
        )

        hard_invalid_updated = 0
        if hard_invalid_rows:
            xml_status_reasons_table = f"{schema}.xml_status_reasons"
            with engine.begin() as conn:
                for row in hard_invalid_rows:
                    hard_invalid_updated += _set_xml_status_with_reasons(
                        conn,
                        xml_table,
                        xml_status_reasons_table,
                        agreement_uuid=str(row["agreement_uuid"]),
                        version=int(row["version"]),
                        status="invalid",
                        reason_rows=list(row["reason_rows"]),
                    )

        if not llm_verification_enabled:
            if direct_verify_rows:
                with engine.begin() as conn:
                    _ = _mark_xml_rows_verified(
                        conn,
                        xml_table,
                        f"{schema}.xml_status_reasons",
                        rows=direct_verify_rows,
                    )
            with engine.begin() as conn:
                verified_agreement_uuids.update(
                    _fetch_latest_verified_agreement_uuids(
                        conn,
                        xml_table=xml_table,
                        agreement_uuids=selected_for_verify,
                    )
                )
            continue

        if not lines:
            with engine.begin() as conn:
                verified_agreement_uuids.update(
                    _fetch_latest_verified_agreement_uuids(
                        conn,
                        xml_table=xml_table,
                        agreement_uuids=selected_for_verify,
                    )
                )
            continue

        llm_targets = sorted({_parse_custom_id(str(line["custom_id"])) for line in lines})
        if not llm_targets:
            raise ValueError(f"{log_prefix}: no (agreement_uuid, version) targets derived from LLM lines.")
        active_run = load_active_logical_run(context=context, db=db, job_name=job_name)
        verify_batch_key = build_logical_batch_key(
            logical_run_id=None if active_run is None else str(active_run["logical_run_id"]),
            stage_name=stage_name,
            default_key=agreement_version_batch_key(llm_targets),
        )
        assert client is not None

        if resume_openai_batches:
            with engine.begin() as conn:
                existing_batch = _fetch_unpulled_xml_verify_batch(
                    conn,
                    schema,
                    batch_scope=XML_VERIFY_BATCH_SCOPE_DEFAULT,
                    batch_key=verify_batch_key,
                )
            if existing_batch is not None:
                _ = _resume_xml_verify_batch(
                    context,
                    engine,
                    client,
                    schema=schema,
                    xml_table=xml_table,
                    batch_scope=XML_VERIFY_BATCH_SCOPE_DEFAULT,
                    batch_row=existing_batch,
                    agreement_uuids=selected_for_verify,
                    log_prefix=log_prefix,
                    hard_invalid_updated=hard_invalid_updated,
                )
                with engine.begin() as conn:
                    verified_agreement_uuids.update(
                        _fetch_latest_verified_agreement_uuids(
                            conn,
                            xml_table=xml_table,
                            agreement_uuids=selected_for_verify,
                        )
                    )
                continue

        jsonl_buf = io.StringIO()
        for line in lines:
            _ = jsonl_buf.write(json.dumps(line, ensure_ascii=False) + "\n")
        jsonl_bytes = io.BytesIO(jsonl_buf.getvalue().encode("utf-8"))
        jsonl_bytes.name = f"{request_filename_prefix}_{start}.jsonl"

        input_file = client.files.create(purpose="batch", file=jsonl_bytes)
        completion_window = "24h"
        batch = create_responses_batch_once(
            client,
            input_file_id=input_file.id,
            completion_window=completion_window,
        )
        with engine.begin() as conn:
            _upsert_xml_verify_batch_row(
                conn,
                schema,
                batch=batch,
                completion_window=completion_window,
                request_total=len(lines),
                batch_scope=XML_VERIFY_BATCH_SCOPE_DEFAULT,
                batch_key=verify_batch_key,
            )

        final_batch = poll_batch_until_terminal(context, client, batch.id, log_prefix=log_prefix)
        with engine.begin() as conn:
            _upsert_xml_verify_batch_row(
                conn,
                schema,
                batch=final_batch,
                completion_window=completion_window,
                request_total=len(lines),
                batch_scope=XML_VERIFY_BATCH_SCOPE_DEFAULT,
                batch_key=verify_batch_key,
            )

        if final_batch.status == "completed":
            _ = _apply_xml_verify_batch_output(
                context=context,
                engine=engine,
                client=client,
                xml_table=xml_table,
                xml_status_reasons_table=f"{schema}.xml_status_reasons",
                batch=final_batch,
                log_prefix=log_prefix,
            )
        else:
            context.log.warning(
                "%s: batch %s ended with status=%s; no status updates applied.",
                log_prefix,
                final_batch.id,
                final_batch.status,
            )
        with engine.begin() as conn:
            _mark_xml_verify_batch_pulled(conn, schema, final_batch.id)
        with engine.begin() as conn:
            verified_agreement_uuids.update(
                _fetch_latest_verified_agreement_uuids(
                    conn,
                    xml_table=xml_table,
                    agreement_uuids=selected_for_verify,
                )
            )

    mark_logical_run_stage_completed(context=context, db=db, job_name=job_name, stage_name=stage_name)
    return sorted(verified_agreement_uuids)


@dg.asset(
    name="04-02_regular_ingest_verify_xml",
    ins={"built_xml_agreement_uuids": dg.AssetIn(key=regular_ingest_xml_asset.key)},
)
def regular_ingest_xml_verify_asset(
    context: AssetExecutionContext,
    db: DBResource,
    pipeline_config: PipelineConfig,
    built_xml_agreement_uuids: List[str],
) -> List[str]:
    return _run_scoped_fresh_xml_verify(
        context,
        db,
        pipeline_config,
        target_scope=load_active_scope_for_job(
            context,
            db=db,
            job_name="regular_ingest",
            fallback_agreement_uuids=built_xml_agreement_uuids,
        ),
        job_name="regular_ingest",
        stage_name="regular_ingest_verify_xml",
        log_prefix="regular_ingest_xml_verify_asset",
        empty_scope_message="regular_ingest_xml_verify_asset: no upstream agreements from regular_ingest_xml_asset.",
        no_eligible_message=(
            "regular_ingest_xml_verify_asset: no upstream-selected XML rows with status IS NULL, latest=1, and ai_repair_attempted=0."
        ),
        request_filename_prefix="regular_ingest_xml_verify_requests",
        mark_stage_on_no_eligible=True,
    )


@dg.asset(
    name="04-04_ingestion_cleanup_a_verify_xml",
    ins={"built_xml_agreement_uuids": dg.AssetIn(key=ingestion_cleanup_a_xml_asset.key)},
)
def ingestion_cleanup_a_xml_verify_asset(
    context: AssetExecutionContext,
    db: DBResource,
    pipeline_config: PipelineConfig,
    built_xml_agreement_uuids: List[str],
) -> List[str]:
    return _run_scoped_fresh_xml_verify(
        context,
        db,
        pipeline_config,
        target_scope=load_active_scope_for_job(
            context,
            db=db,
            job_name="ingestion_cleanup_a",
            fallback_agreement_uuids=built_xml_agreement_uuids,
        ),
        job_name="ingestion_cleanup_a",
        stage_name="ingestion_cleanup_a_verify_xml",
        log_prefix="ingestion_cleanup_a_xml_verify_asset",
        empty_scope_message="ingestion_cleanup_a_xml_verify_asset: no upstream agreements from ingestion_cleanup_a_xml_asset.",
        no_eligible_message=(
            "ingestion_cleanup_a_xml_verify_asset: no upstream-selected XML rows with status IS NULL, latest=1, and ai_repair_attempted=0."
        ),
        request_filename_prefix="ingestion_cleanup_a_xml_verify_requests",
        mark_stage_on_no_eligible=True,
    )


@dg.asset(
    name="04-06_ingestion_cleanup_c_verify_xml",
    ins={"built_xml_agreement_uuids": dg.AssetIn(key=ingestion_cleanup_c_xml_asset.key)},
)
def ingestion_cleanup_c_xml_verify_asset(
    context: AssetExecutionContext,
    db: DBResource,
    pipeline_config: PipelineConfig,
    built_xml_agreement_uuids: List[str],
) -> List[str]:
    return _run_scoped_fresh_xml_verify(
        context,
        db,
        pipeline_config,
        target_scope=load_active_scope_for_job(
            context,
            db=db,
            job_name="ingestion_cleanup_c",
            fallback_agreement_uuids=built_xml_agreement_uuids,
        ),
        job_name="ingestion_cleanup_c",
        stage_name="ingestion_cleanup_c_verify_xml",
        log_prefix="ingestion_cleanup_c_xml_verify_asset",
        empty_scope_message="ingestion_cleanup_c_xml_verify_asset: no agreements in the active cleanup scope.",
        no_eligible_message=(
            "ingestion_cleanup_c_xml_verify_asset: no active-scope XML rows with status IS NULL, latest=1, and ai_repair_attempted=0."
        ),
        request_filename_prefix="ingestion_cleanup_c_xml_verify_requests",
        mark_stage_on_empty_scope=True,
        mark_stage_on_no_eligible=True,
    )
