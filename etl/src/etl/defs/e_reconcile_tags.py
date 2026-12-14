# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false, reportAny=false, reportDeprecated=false, reportExplicitAny=false
from typing import List

import dagster as dg
from dagster import AssetExecutionContext
from sqlalchemy import bindparam, text
from sqlalchemy.engine import Connection

from etl.defs.d_ai_repair_asset import (
    apply_source_text_bypasses_for_agreements,
    ai_repair_poll_asset,
    ingestion_cleanup_a_ai_repair_poll_asset,
    ingestion_cleanup_b_ai_repair_poll_asset,
    regular_ingest_ai_repair_poll_asset,
)
from etl.defs.resources import DBResource, PipelineConfig
from etl.utils.logical_job_runs import load_active_scope_for_job, run_managed_stage


def _stored_repair_request_ids_for_scope(
    conn: Connection,
    schema: str,
    agreement_uuids: List[str],
) -> set[str]:
    """Completed full-page and source-text requests for the scope's current invalid XML.

    The poll hands reconcile only the request ids it stored in the same Dagster
    run, so output that an earlier, failed attempt stored would never be merged.
    These are the requests the poll would have handed over:
    completed, for an agreement in scope, at that agreement's latest XML version
    (the version in the request id), while that XML is still invalid. A stored
    full-page output is also skipped when its page's tags were written after
    that XML was built: the output was made from older text, and local backfill
    scripts rewrite tagged_text_corrected without touching ai_repair_full_pages.
    """
    ai_repair_requests_table = f"{schema}.ai_repair_requests"
    ai_repair_source_verdicts_table = f"{schema}.ai_repair_source_verdicts"
    pages_table = f"{schema}.pages"
    tagged_outputs_table = f"{schema}.tagged_outputs"
    xml_table = f"{schema}.xml"
    full_request_ids = (
        conn.execute(
            text(
                f"""
                SELECT r.request_id
                FROM {ai_repair_requests_table} r
                JOIN {pages_table} p
                    ON p.page_uuid = r.page_uuid
                JOIN {tagged_outputs_table} t
                    ON t.page_uuid = r.page_uuid
                JOIN {xml_table} x
                    ON x.agreement_uuid = p.agreement_uuid
                   AND x.latest = 1
                WHERE p.agreement_uuid IN :auuids
                  AND r.status = 'completed'
                  AND r.mode = 'full'
                  AND x.status = 'invalid'
                  AND CAST(SUBSTRING_INDEX(r.request_id, '::', -1) AS UNSIGNED) = x.version
                  AND (t.updated_date IS NULL OR t.updated_date <= x.created_date)
                """
            ).bindparams(bindparam("auuids", expanding=True)),
            {"auuids": agreement_uuids},
        )
        .scalars()
        .all()
    )
    source_request_ids = (
        conn.execute(
            text(
                f"""
                SELECT r.request_id
                FROM {ai_repair_source_verdicts_table} v
                JOIN {ai_repair_requests_table} r
                    ON r.request_id = v.request_id
                JOIN {xml_table} x
                    ON x.agreement_uuid = v.agreement_uuid
                   AND x.latest = 1
                WHERE v.agreement_uuid IN :auuids
                  AND r.status = 'completed'
                  -- Defensive: a verdict row is written only for a source request.
                  AND r.mode = 'source'
                  AND x.status = 'invalid'
                  AND v.xml_version = x.version
                """
            ).bindparams(bindparam("auuids", expanding=True)),
            {"auuids": agreement_uuids},
        )
        .scalars()
        .all()
    )
    return {str(request_id) for request_id in [*full_request_ids, *source_request_ids]}


def _agreements_with_tags_newer_than_latest_xml(
    conn: Connection,
    schema: str,
    agreement_uuids: List[str],
) -> set[str]:
    """Agreements whose body tags changed after their latest XML was built.

    Same test as has_stale_body_tags in canonical_components_cte_sql: a rebuild
    of these agreements is pending, so their current XML must not be verified.
    """
    if not agreement_uuids:
        return set()
    rows = (
        conn.execute(
            text(
                f"""
                SELECT DISTINCT p.agreement_uuid
                FROM {schema}.pages p
                JOIN {schema}.tagged_outputs t
                    ON t.page_uuid = p.page_uuid
                JOIN {schema}.xml x
                    ON x.agreement_uuid = p.agreement_uuid
                   AND x.latest = 1
                WHERE p.agreement_uuid IN :auuids
                  AND COALESCE(p.gold_label, p.source_page_type) = 'body'
                  AND t.updated_date > x.created_date
                """
            ).bindparams(bindparam("auuids", expanding=True)),
            {"auuids": agreement_uuids},
        )
        .scalars()
        .all()
    )
    return {str(agreement_uuid) for agreement_uuid in rows}


def _reconcile_tags_for_requests(
    context: AssetExecutionContext,
    db: DBResource,
    pipeline_config: PipelineConfig,
    polled_request_ids: List[str],
    *,
    log_prefix: str,
    managed_job_name: str | None = None,
) -> List[str]:
    """
    Merge full-page AI outputs into corrected tagged text and update
    pdx.tagged_outputs.tagged_text_corrected.
    Existing corrected text is overwritten when new AI-repair output differs.
    Excerpt rulings are ignored in the XML-repair flow.

    With managed_job_name, the requests stored for the logical run's scope are
    merged too, so a resume or a re-execution still merges output that an
    earlier poll applied. Merging a request twice changes nothing.
    """
    engine = db.get_engine()
    schema = db.database
    pages_table = f"{schema}.pages"
    xml_table = f"{schema}.xml"
    tagged_outputs_table = f"{schema}.tagged_outputs"
    ai_repair_requests_table = f"{schema}.ai_repair_requests"
    ai_repair_full_pages_table = f"{schema}.ai_repair_full_pages"
    ai_repair_source_verdicts_table = f"{schema}.ai_repair_source_verdicts"

    scope_agreement_uuids: List[str] = []
    if managed_job_name is not None:
        scope_agreement_uuids = load_active_scope_for_job(
            context,
            db=db,
            job_name=managed_job_name,
            fallback_agreement_uuids=[],
        )
    if not polled_request_ids and not scope_agreement_uuids:
        context.log.info("%s: no upstream successful full-page request IDs from poll.", log_prefix)
        return []

    with engine.begin() as conn:
        request_ids = set(polled_request_ids)
        if scope_agreement_uuids:
            stored_request_ids = _stored_repair_request_ids_for_scope(conn, schema, scope_agreement_uuids)
            context.log.info(
                "%s: request IDs from poll=%s, stored for the run's %s scope agreements=%s, not from poll=%s",
                log_prefix,
                len(request_ids),
                len(scope_agreement_uuids),
                len(stored_request_ids),
                len(stored_request_ids - request_ids),
            )
            request_ids |= stored_request_ids
        target_request_ids = sorted(request_ids)
        if not target_request_ids:
            context.log.info("%s: no completed full-page or source-text requests for this run.", log_prefix)
            return []

        full_rows = (
            conn.execute(
                text(
                    f"""
                    SELECT
                        p.agreement_uuid,
                        p.page_uuid,
                        f.tagged_text
                    FROM {ai_repair_requests_table} r
                    JOIN {pages_table} p
                        ON p.page_uuid = r.page_uuid
                    JOIN {xml_table} x
                        ON x.agreement_uuid = p.agreement_uuid
                       AND x.latest = 1
                    JOIN {ai_repair_full_pages_table} f
                        ON f.request_id = r.request_id
                    WHERE r.request_id IN :rids
                      AND r.status = 'completed'
                      AND r.mode = 'full'
                      AND CAST(SUBSTRING_INDEX(r.request_id, '::', -1) AS UNSIGNED) = x.version
                    ORDER BY p.agreement_uuid, p.page_uuid
                    """
                ).bindparams(bindparam("rids", expanding=True)),
                {"rids": tuple(target_request_ids)},
            )
            .mappings()
            .fetchall()
        )

        source_verdict_rows = (
            conn.execute(
                text(
                    f"""
                    SELECT DISTINCT v.agreement_uuid
                    FROM {ai_repair_requests_table} r
                    JOIN {ai_repair_source_verdicts_table} v
                        ON v.request_id = r.request_id
                    WHERE r.request_id IN :rids
                      AND r.status = 'completed'
                      AND r.mode = 'source'
                    ORDER BY v.agreement_uuid
                    """
                ).bindparams(bindparam("rids", expanding=True)),
                {"rids": tuple(target_request_ids)},
            )
            .mappings()
            .fetchall()
        )
        source_verdict_agreement_uuids = {
            str(row["agreement_uuid"]) for row in source_verdict_rows
        }

        if not full_rows and not source_verdict_agreement_uuids:
            context.log.info(
                "%s: no completed full-page outputs or source-text verdicts for upstream agreements.",
                log_prefix,
            )
            return []

        pending_rebuild_agreement_uuids: set[str] = set()
        if managed_job_name is not None:
            # A request merged by an earlier attempt leaves no row changed now, so
            # updated_agreements misses its agreement; its stale tags still show it.
            pending_rebuild_agreement_uuids = _agreements_with_tags_newer_than_latest_xml(
                conn,
                schema,
                sorted(source_verdict_agreement_uuids),
            )

        update_corrected = text(
            f"""
            UPDATE {tagged_outputs_table}
            SET tagged_text_corrected = :txt
            WHERE page_uuid = :pid
              AND NOT (tagged_text_corrected <=> :txt)
            """
        )
        pages_considered = 0
        pages_updated = 0
        updated_agreements: set[str] = set()
        for row in full_rows:
            pages_considered += 1
            agreement_uuid = str(row["agreement_uuid"])
            page_uuid = str(row["page_uuid"])
            tagged_text = str(row["tagged_text"] or "")
            result = conn.execute(update_corrected, {"pid": page_uuid, "txt": tagged_text})
            if int(result.rowcount or 0) > 0:
                pages_updated += 1
                updated_agreements.add(agreement_uuid)

        context.log.info(
            "Batch statistics: full-pages considered=%s, updated=%s, unchanged=%s",
            pages_considered,
            pages_updated,
            pages_considered - pages_updated,
        )
        bypass_candidates = sorted(
            source_verdict_agreement_uuids - updated_agreements - pending_rebuild_agreement_uuids
        )
        source_bypassed = apply_source_text_bypasses_for_agreements(
            conn,
            schema,
            bypass_candidates,
        )
        if source_verdict_agreement_uuids:
            context.log.info(
                "%s: source-text verdict agreements=%s bypassed_without_tag_updates=%s",
                log_prefix,
                len(source_verdict_agreement_uuids),
                source_bypassed,
            )

    return sorted(updated_agreements)


@dg.asset(
    name="05-03_reconcile_tags",
    ins={"polled_request_ids": dg.AssetIn(key=ai_repair_poll_asset.key)},
)
def reconcile_tags(
    context: AssetExecutionContext,
    db: DBResource,
    pipeline_config: PipelineConfig,
    polled_request_ids: List[str],
) -> List[str]:
    return _reconcile_tags_for_requests(
        context,
        db,
        pipeline_config,
        polled_request_ids,
        log_prefix="reconcile_tags",
    )


@dg.asset(
    name="05-03_regular_ingest_reconcile_tags",
    ins={"polled_request_ids": dg.AssetIn(key=regular_ingest_ai_repair_poll_asset.key)},
)
def regular_ingest_reconcile_tags(
    context: AssetExecutionContext,
    db: DBResource,
    pipeline_config: PipelineConfig,
    polled_request_ids: List[str],
) -> List[str]:
    return run_managed_stage(
        context=context,
        db=db,
        job_name="regular_ingest",
        stage_name="regular_ingest_reconcile_tags",
        log_prefix="regular_ingest_reconcile_tags",
        # This stage re-runs on resume today; a separate change decides whether it should skip.
        skip_if_completed=False,
        skip_value=[],
        body=lambda: _reconcile_tags_for_requests(
            context,
            db,
            pipeline_config,
            polled_request_ids,
            log_prefix="regular_ingest_reconcile_tags",
            managed_job_name="regular_ingest",
        ),
    )


@dg.asset(
    name="05-08_ingestion_cleanup_a_reconcile_tags",
    ins={"polled_request_ids": dg.AssetIn(key=ingestion_cleanup_a_ai_repair_poll_asset.key)},
)
def ingestion_cleanup_a_reconcile_tags(
    context: AssetExecutionContext,
    db: DBResource,
    pipeline_config: PipelineConfig,
    polled_request_ids: List[str],
) -> List[str]:
    return run_managed_stage(
        context=context,
        db=db,
        job_name="ingestion_cleanup_a",
        stage_name="ingestion_cleanup_a_reconcile_tags",
        log_prefix="ingestion_cleanup_a_reconcile_tags",
        # This stage re-runs on resume today; a separate change decides whether it should skip.
        skip_if_completed=False,
        skip_value=[],
        body=lambda: _reconcile_tags_for_requests(
            context,
            db,
            pipeline_config,
            polled_request_ids,
            log_prefix="ingestion_cleanup_a_reconcile_tags",
            managed_job_name="ingestion_cleanup_a",
        ),
    )


@dg.asset(
    name="05-12_ingestion_cleanup_b_reconcile_tags",
    ins={"polled_request_ids": dg.AssetIn(key=ingestion_cleanup_b_ai_repair_poll_asset.key)},
)
def ingestion_cleanup_b_reconcile_tags(
    context: AssetExecutionContext,
    db: DBResource,
    pipeline_config: PipelineConfig,
    polled_request_ids: List[str],
) -> List[str]:
    return run_managed_stage(
        context=context,
        db=db,
        job_name="ingestion_cleanup_b",
        stage_name="ingestion_cleanup_b_reconcile_tags",
        log_prefix="ingestion_cleanup_b_reconcile_tags",
        skip_if_completed=True,
        skip_value=[],
        body=lambda: _reconcile_tags_for_requests(
            context,
            db,
            pipeline_config,
            polled_request_ids,
            log_prefix="ingestion_cleanup_b_reconcile_tags",
            managed_job_name="ingestion_cleanup_b",
        ),
    )
