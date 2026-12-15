"""Post-repair XML rebuild and verification assets for the repair cycle job."""
# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false, reportAny=false, reportDeprecated=false, reportPrivateUsage=false, reportExplicitAny=false

from typing import List, Tuple

import dagster as dg
import pandas as pd
from dagster import AssetExecutionContext
from sqlalchemy import bindparam, text

from etl.defs.d_ai_repair_asset import apply_source_text_bypasses_for_agreements
from etl.defs.e_reconcile_tags import (
    ingestion_cleanup_a_reconcile_tags,
    ingestion_cleanup_b_reconcile_tags,
    reconcile_tags,
    regular_ingest_reconcile_tags,
)
from etl.defs.f_xml_asset import (
    XML_VERIFY_BATCH_SCOPE_REPAIR,
    _fetch_latest_verified_agreement_uuids,
    _fetch_unpulled_xml_verify_batch,
    _fetch_xml_verify_queue,
    _mark_xml_verify_batch_pulled,
    _oai_client,
    _run_xml_verify,
    _verify_xml_rows,
)
from etl.defs.resources import DBResource, PipelineConfig
from etl.domain.f_xml import generate_xml
from etl.domain.xml_df_repairs import apply_safe_xml_tag_repairs_to_df
from etl.utils.db_utils import upsert_xml
from etl.utils.batch_keys import agreement_version_batch_key
from etl.utils.logical_job_runs import (
    build_logical_batch_key,
    load_active_logical_run,
    load_active_scope_for_job,
    mark_logical_run_stage_completed,
    should_skip_managed_stage,
)
from etl.utils.latest_sections_search import refresh_latest_sections_search
from etl.utils.pipeline_state_sql import (
    canonical_post_repair_build_queue_sql,
)
from etl.utils.schema_guards import assert_tables_exist


def _close_unpulled_verify_batches_of_stage(
    context: AssetExecutionContext,
    db: DBResource,
    *,
    job_name: str,
    stage_name: str,
    log_prefix: str,
) -> list[str]:
    """Mark pulled the logical run's own unpulled verify batches for this stage, unapplied.

    Used only with xml_enable_llm_verification off: the hard rules have just decided
    the stage's rows, so an earlier batch's answers must not be applied over them,
    and the batch must not stay unpulled.
    """
    active_run = load_active_logical_run(context=context, db=db, job_name=job_name)
    if active_run is None:
        return []
    key_prefix = build_logical_batch_key(
        logical_run_id=str(active_run["logical_run_id"]),
        stage_name=stage_name,
        default_key=None,
    )
    assert key_prefix is not None
    engine = db.get_engine()
    schema = db.database
    with engine.begin() as conn:
        batch_ids = [
            str(batch_id)
            for batch_id in conn.execute(
                text(
                    f"""
                    SELECT batch_id
                    FROM {schema}.xml_verify_batches
                    WHERE pulled = 0
                      AND batch_scope = :batch_scope
                      AND (batch_key = :key_prefix OR batch_key LIKE :key_like)
                    ORDER BY created_at ASC
                    """
                ),
                {
                    "batch_scope": XML_VERIFY_BATCH_SCOPE_REPAIR,
                    "key_prefix": key_prefix,
                    "key_like": f"{key_prefix}:%",
                },
            ).scalars()
        ]
        for batch_id in batch_ids:
            _mark_xml_verify_batch_pulled(conn, schema, batch_id)
    for batch_id in batch_ids:
        context.log.warning(
            "%s: marked verify batch %s pulled without applying its result, because LLM verification is off "
            + "and the hard rules decided its rows.",
            log_prefix,
            batch_id,
        )
    return batch_ids


def _run_managed_post_repair_verify(
    context: AssetExecutionContext,
    db: DBResource,
    pipeline_config: PipelineConfig,
    *,
    upstream_agreement_uuids: List[str],
    job_name: str,
    request_filename: str,
) -> List[str]:
    """Verify a logical run's rebuilt XML in one batch.

    The stage is marked completed only when this run decided its rows: with LLM
    verification off, or after a completed batch was applied. Returns the
    agreements whose latest XML is verified afterwards.
    """
    stage_name = f"{job_name}_post_repair_verify_xml"
    log_prefix = f"{job_name}_post_repair_verify_xml_asset"
    should_skip, current_stage = should_skip_managed_stage(
        context=context,
        db=db,
        job_name=job_name,
        stage_name=stage_name,
    )
    if should_skip:
        context.log.info("%s: skipping because logical run already reached %s.", log_prefix, current_stage)
        return []
    agreement_batch_size = pipeline_config.xml_agreement_batch_size
    llm_verification_enabled = pipeline_config.xml_enable_llm_verification
    resume_openai_batches = pipeline_config.resume_openai_batches and llm_verification_enabled
    target_agreement_uuids = load_active_scope_for_job(
        context,
        db=db,
        job_name=job_name,
        fallback_agreement_uuids=upstream_agreement_uuids,
    )
    target_agreement_uuids = sorted(set(target_agreement_uuids))

    engine = db.get_engine()
    schema = db.database
    xml_table = f"{schema}.xml"

    with engine.begin() as conn:
        assert_tables_exist(conn, schema=schema, table_names=("xml_verify_batches", "xml_status_reasons"))

    if not target_agreement_uuids:
        context.log.info("%s: no upstream agreements from %s_post_repair_build_xml_asset.", log_prefix, job_name)
        return []

    eligible_uuids = _fetch_xml_verify_queue(
        engine,
        schema,
        batch_scope=XML_VERIFY_BATCH_SCOPE_REPAIR,
        target_agreement_uuids=target_agreement_uuids,
        limit=max(agreement_batch_size, len(target_agreement_uuids)),
    )
    if not eligible_uuids:
        context.log.info(
            "%s: no upstream-selected latest ai_repair_attempted XML rows with status IS NULL.",
            log_prefix,
        )
        return []
    # Built only when there is work and the model check is on: an empty run, and a
    # run with xml_enable_llm_verification off, must pass with billed providers off.
    client = _oai_client() if llm_verification_enabled else None

    def _batch_key(llm_targets: List[Tuple[str, int]]) -> str | None:
        active_run = load_active_logical_run(context=context, db=db, job_name=job_name)
        return build_logical_batch_key(
            logical_run_id=None if active_run is None else str(active_run["logical_run_id"]),
            stage_name=stage_name,
            default_key=agreement_version_batch_key(llm_targets),
        )

    selected_for_verify, batch_applied = _verify_xml_rows(
        context,
        engine,
        client,
        schema=schema,
        agreement_uuids=eligible_uuids,
        llm_verification_enabled=llm_verification_enabled,
        resume_openai_batches=resume_openai_batches,
        batch_scope=XML_VERIFY_BATCH_SCOPE_REPAIR,
        batch_key_for=_batch_key,
        request_filename=request_filename,
        log_prefix=log_prefix,
        source_text_bypass=lambda conn, uuids: apply_source_text_bypasses_for_agreements(conn, schema, uuids),
    )
    if not llm_verification_enabled:
        _ = _close_unpulled_verify_batches_of_stage(
            context,
            db,
            job_name=job_name,
            stage_name=stage_name,
            log_prefix=log_prefix,
        )
    if not llm_verification_enabled or batch_applied:
        mark_logical_run_stage_completed(context=context, db=db, job_name=job_name, stage_name=stage_name)
    with engine.begin() as conn:
        return _fetch_latest_verified_agreement_uuids(
            conn,
            xml_table=xml_table,
            agreement_uuids=selected_for_verify,
        )


@dg.asset(
    name="05-04_post_repair_build_xml",
    ins={"reconciled_agreement_uuids": dg.AssetIn(key=reconcile_tags.key)},
)
def post_repair_build_xml_asset(
    context: AssetExecutionContext,
    db: DBResource,
    pipeline_config: PipelineConfig,
    reconciled_agreement_uuids: List[str],
) -> List[str]:
    """
    Rebuild XML only for agreements that:
      - currently have latest XML marked invalid,
      - have been attempted by AI repair, and
      - have newer tagged outputs than that invalid XML version.
    """
    agreement_batch_size = pipeline_config.xml_agreement_batch_size
    target_agreement_uuids = sorted(set(reconciled_agreement_uuids))
    scoped_limit = max(agreement_batch_size, len(target_agreement_uuids))
    if not target_agreement_uuids:
        context.log.info("post_repair_build_xml_asset: no upstream agreements from reconcile_tags.")
        return []
    if len(target_agreement_uuids) > agreement_batch_size:
        context.log.info(
            "post_repair_build_xml_asset: upstream scope has %s agreements, exceeding xml_agreement_batch_size=%s; "
            + "processing the full run-scoped repair set.",
            len(target_agreement_uuids),
            agreement_batch_size,
        )

    engine = db.get_engine()
    schema = db.database
    agreements_table = f"{schema}.agreements"
    pages_table = f"{schema}.pages"
    tagged_outputs_table = f"{schema}.tagged_outputs"
    xml_table = f"{schema}.xml"

    # With LLM verification off no verify asset pulls a repair batch, so a leftover
    # one must not hold back the rebuilds.
    if pipeline_config.resume_openai_batches and pipeline_config.xml_enable_llm_verification:
        with engine.begin() as conn:
            stranded_verify_batch = _fetch_unpulled_xml_verify_batch(
                conn,
                schema,
                batch_scope=XML_VERIFY_BATCH_SCOPE_REPAIR,
            )
        if stranded_verify_batch is not None:
            context.log.info(
                "post_repair_build_xml_asset: deferring new rebuilds because unpulled verify batch %s is waiting to resume.",
                stranded_verify_batch["batch_id"],
            )
            return []

    with engine.begin() as conn:
        agreement_uuids = (
            conn.execute(
                text(canonical_post_repair_build_queue_sql(schema, scoped=True)).bindparams(
                    bindparam("target_uuids", expanding=True)
                ),
                {"limit": scoped_limit, "target_uuids": target_agreement_uuids},
            )
            .scalars()
            .all()
        )

        if not agreement_uuids:
            return []

        rows = (
            conn.execute(
                text(
                    f"""
                    SELECT
                        p.agreement_uuid,
                        p.page_uuid,
                        p.page_order,
                        p.raw_page_content,
                        COALESCE(p.gold_label, p.source_page_type) AS source_page_type,
                        CASE
                            WHEN COALESCE(p.gold_label, p.source_page_type) = 'body' THEN
                                COALESCE(
                                    tgo.tagged_text_gold,
                                    tgo.tagged_text_corrected,
                                    tgo.tagged_text,
                                    p.processed_page_content
                                )
                            ELSE p.processed_page_content
                        END AS tagged_output,
                        url,
                        acquirer,
                        target,
                        filing_date,
                        source_is_txt,
                        source_is_html
                    FROM {pages_table} p
                    JOIN {agreements_table} a
                        ON p.agreement_uuid = a.agreement_uuid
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
            text(
                f"""
                SELECT agreement_uuid, MAX(version) AS max_version
                FROM {xml_table}
                WHERE agreement_uuid IN :uuids
                GROUP BY agreement_uuid
                """
            ),
            {"uuids": tuple(agreement_uuids)},
        ).mappings().fetchall()
        version_map = {
            str(row["agreement_uuid"]): int(row["max_version"]) + 1
            for row in existing_versions
        }

        df = apply_safe_xml_tag_repairs_to_df(
            df,
            context=context,
            log_prefix="post_repair_build_xml_asset",
        )
        xml, xml_generation_failures = generate_xml(df, version_map)
        for failure in xml_generation_failures:
            context.log.warning(
                "post_repair_build_xml_asset: skipping XML generation due to parse error for agreement_uuid=%s: %s",
                failure.agreement_uuid,
                failure.error,
            )

        if not xml:
            context.log.warning(
                "post_repair_build_xml_asset: all %s agreements failed XML parsing for this batch.",
                len(agreement_uuids),
            )
            return []

        generated_agreement_uuids = [str(item.agreement_uuid) for item in xml]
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
        marked = conn.execute(
            text(
                f"""
                UPDATE {xml_table}
                SET ai_repair_attempted = 1
                WHERE agreement_uuid IN :uuids
                  AND latest = 1
                  AND NOT (ai_repair_attempted <=> 1)
                """
            ).bindparams(bindparam("uuids", expanding=True)),
            {"uuids": generated_agreement_uuids},
        ).rowcount or 0
        refreshed = refresh_latest_sections_search(
            conn,
            db.database,
            generated_agreement_uuids,
        )
        context.log.info(
            "post_repair_build_xml_asset: generated XML for %s agreements; marked ai_repair_attempted on %s latest rows; refreshed latest_sections_search rows=%s.",
            len(generated_agreement_uuids),
            int(marked),
            refreshed,
        )

    return sorted(set(generated_agreement_uuids))


@dg.asset(
    name="05-05_post_repair_verify_xml",
    ins={"rebuilt_agreement_uuids": dg.AssetIn(key=post_repair_build_xml_asset.key)},
)
def post_repair_verify_xml_asset(
    context: AssetExecutionContext,
    db: DBResource,
    pipeline_config: PipelineConfig,
    rebuilt_agreement_uuids: List[str],
) -> List[str]:
    """
    Verify only latest XML rows that came through the AI-repair cycle.
    """
    schema = db.database
    return _run_xml_verify(
        context,
        db,
        pipeline_config,
        upstream_agreement_uuids=rebuilt_agreement_uuids,
        batch_scope=XML_VERIFY_BATCH_SCOPE_REPAIR,
        log_prefix="post_repair_verify_xml_asset",
        request_filename="post_repair_xml_verify_requests.jsonl",
        empty_scope_message="post_repair_verify_xml_asset: no upstream agreements from post_repair_build_xml_asset.",
        no_eligible_message=(
            "post_repair_verify_xml_asset: no upstream-selected latest ai_repair_attempted XML rows with status IS NULL."
        ),
        source_text_bypass=lambda conn, uuids: apply_source_text_bypasses_for_agreements(conn, schema, uuids),
    )


@dg.asset(
    name="05-04_regular_ingest_post_repair_build_xml",
    ins={"reconciled_agreement_uuids": dg.AssetIn(key=regular_ingest_reconcile_tags.key)},
)
def regular_ingest_post_repair_build_xml_asset(
    context: AssetExecutionContext,
    db: DBResource,
    pipeline_config: PipelineConfig,
    reconciled_agreement_uuids: List[str],
) -> List[str]:
    should_skip, current_stage = should_skip_managed_stage(
        context=context,
        db=db,
        job_name="regular_ingest",
        stage_name="regular_ingest_post_repair_build_xml",
    )
    if should_skip:
        context.log.info(
            "regular_ingest_post_repair_build_xml_asset: skipping because logical run already reached %s.",
            current_stage,
        )
        return []
    agreement_batch_size = pipeline_config.xml_agreement_batch_size
    target_agreement_uuids = load_active_scope_for_job(
        context,
        db=db,
        job_name="regular_ingest",
        fallback_agreement_uuids=reconciled_agreement_uuids,
    )
    target_agreement_uuids = sorted(set(target_agreement_uuids))
    scoped_limit = max(agreement_batch_size, len(target_agreement_uuids))
    if not target_agreement_uuids:
        context.log.info("regular_ingest_post_repair_build_xml_asset: no upstream agreements from reconcile_tags.")
        return []

    engine = db.get_engine()
    schema = db.database
    agreements_table = f"{schema}.agreements"
    pages_table = f"{schema}.pages"
    tagged_outputs_table = f"{schema}.tagged_outputs"
    xml_table = f"{schema}.xml"

    with engine.begin() as conn:
        agreement_uuids = (
            conn.execute(
                text(canonical_post_repair_build_queue_sql(schema, scoped=True)).bindparams(
                    bindparam("target_uuids", expanding=True)
                ),
                {"limit": scoped_limit, "target_uuids": target_agreement_uuids},
            )
            .scalars()
            .all()
        )
        if not agreement_uuids:
            return []

        rows = (
            conn.execute(
                text(
                    f"""
                    SELECT
                        p.agreement_uuid,
                        p.page_uuid,
                        p.page_order,
                        p.raw_page_content,
                        COALESCE(p.gold_label, p.source_page_type) AS source_page_type,
                        CASE
                            WHEN COALESCE(p.gold_label, p.source_page_type) = 'body' THEN
                                COALESCE(
                                    tgo.tagged_text_gold,
                                    tgo.tagged_text_corrected,
                                    tgo.tagged_text,
                                    p.processed_page_content
                                )
                            ELSE p.processed_page_content
                        END AS tagged_output,
                        url,
                        acquirer,
                        target,
                        filing_date,
                        source_is_txt,
                        source_is_html
                    FROM {pages_table} p
                    JOIN {agreements_table} a
                        ON p.agreement_uuid = a.agreement_uuid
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
            text(
                f"""
                SELECT agreement_uuid, MAX(version) AS max_version
                FROM {xml_table}
                WHERE agreement_uuid IN :uuids
                GROUP BY agreement_uuid
                """
            ),
            {"uuids": tuple(agreement_uuids)},
        ).mappings().fetchall()
        version_map = {
            str(row["agreement_uuid"]): int(row["max_version"]) + 1
            for row in existing_versions
        }

        df = apply_safe_xml_tag_repairs_to_df(
            df,
            context=context,
            log_prefix="regular_ingest_post_repair_build_xml_asset",
        )
        xml, xml_generation_failures = generate_xml(df, version_map)
        for failure in xml_generation_failures:
            context.log.warning(
                "regular_ingest_post_repair_build_xml_asset: skipping XML generation due to parse error for agreement_uuid=%s: %s",
                failure.agreement_uuid,
                failure.error,
            )
        if not xml:
            return []

        generated_agreement_uuids = [str(item.agreement_uuid) for item in xml]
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
        _ = conn.execute(
            text(
                f"""
                UPDATE {xml_table}
                SET ai_repair_attempted = 1
                WHERE agreement_uuid IN :uuids
                  AND latest = 1
                  AND NOT (ai_repair_attempted <=> 1)
                """
            ).bindparams(bindparam("uuids", expanding=True)),
            {"uuids": generated_agreement_uuids},
        )
        _ = refresh_latest_sections_search(conn, db.database, generated_agreement_uuids)

    mark_logical_run_stage_completed(
        context=context,
        db=db,
        job_name="regular_ingest",
        stage_name="regular_ingest_post_repair_build_xml",
    )
    return sorted(set(generated_agreement_uuids))


@dg.asset(
    name="05-05_regular_ingest_post_repair_verify_xml",
    ins={"rebuilt_agreement_uuids": dg.AssetIn(key=regular_ingest_post_repair_build_xml_asset.key)},
)
def regular_ingest_post_repair_verify_xml_asset(
    context: AssetExecutionContext,
    db: DBResource,
    pipeline_config: PipelineConfig,
    rebuilt_agreement_uuids: List[str],
) -> List[str]:
    return _run_managed_post_repair_verify(
        context,
        db,
        pipeline_config,
        upstream_agreement_uuids=rebuilt_agreement_uuids,
        job_name="regular_ingest",
        request_filename="regular_ingest_post_repair_xml_verify_requests.jsonl",
    )


@dg.asset(
    name="05-09_ingestion_cleanup_a_post_repair_build_xml",
    ins={"reconciled_agreement_uuids": dg.AssetIn(key=ingestion_cleanup_a_reconcile_tags.key)},
)
def ingestion_cleanup_a_post_repair_build_xml_asset(
    context: AssetExecutionContext,
    db: DBResource,
    pipeline_config: PipelineConfig,
    reconciled_agreement_uuids: List[str],
) -> List[str]:
    should_skip, current_stage = should_skip_managed_stage(
        context=context,
        db=db,
        job_name="ingestion_cleanup_a",
        stage_name="ingestion_cleanup_a_post_repair_build_xml",
    )
    if should_skip:
        context.log.info(
            "ingestion_cleanup_a_post_repair_build_xml_asset: skipping because logical run already reached %s.",
            current_stage,
        )
        return []
    agreement_batch_size = pipeline_config.xml_agreement_batch_size
    target_agreement_uuids = load_active_scope_for_job(
        context,
        db=db,
        job_name="ingestion_cleanup_a",
        fallback_agreement_uuids=reconciled_agreement_uuids,
    )
    target_agreement_uuids = sorted(set(target_agreement_uuids))
    scoped_limit = max(agreement_batch_size, len(target_agreement_uuids))
    if not target_agreement_uuids:
        context.log.info("ingestion_cleanup_a_post_repair_build_xml_asset: no upstream agreements from ingestion_cleanup_a_reconcile_tags.")
        return []

    engine = db.get_engine()
    schema = db.database
    agreements_table = f"{schema}.agreements"
    pages_table = f"{schema}.pages"
    tagged_outputs_table = f"{schema}.tagged_outputs"
    xml_table = f"{schema}.xml"

    with engine.begin() as conn:
        agreement_uuids = (
            conn.execute(
                text(canonical_post_repair_build_queue_sql(schema, scoped=True)).bindparams(
                    bindparam("target_uuids", expanding=True)
                ),
                {"limit": scoped_limit, "target_uuids": target_agreement_uuids},
            )
            .scalars()
            .all()
        )
        if not agreement_uuids:
            return []

        rows = (
            conn.execute(
                text(
                    f"""
                    SELECT
                        p.agreement_uuid,
                        p.page_uuid,
                        p.page_order,
                        p.raw_page_content,
                        COALESCE(p.gold_label, p.source_page_type) AS source_page_type,
                        CASE
                            WHEN COALESCE(p.gold_label, p.source_page_type) = 'body' THEN
                                COALESCE(
                                    tgo.tagged_text_gold,
                                    tgo.tagged_text_corrected,
                                    tgo.tagged_text,
                                    p.processed_page_content
                                )
                            ELSE p.processed_page_content
                        END AS tagged_output,
                        url,
                        acquirer,
                        target,
                        filing_date,
                        source_is_txt,
                        source_is_html
                    FROM {pages_table} p
                    JOIN {agreements_table} a
                        ON p.agreement_uuid = a.agreement_uuid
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
            text(
                f"""
                SELECT agreement_uuid, MAX(version) AS max_version
                FROM {xml_table}
                WHERE agreement_uuid IN :uuids
                GROUP BY agreement_uuid
                """
            ),
            {"uuids": tuple(agreement_uuids)},
        ).mappings().fetchall()
        version_map = {
            str(row["agreement_uuid"]): int(row["max_version"]) + 1
            for row in existing_versions
        }

        df = apply_safe_xml_tag_repairs_to_df(
            df,
            context=context,
            log_prefix="ingestion_cleanup_a_post_repair_build_xml_asset",
        )
        xml, xml_generation_failures = generate_xml(df, version_map)
        for failure in xml_generation_failures:
            context.log.warning(
                "ingestion_cleanup_a_post_repair_build_xml_asset: skipping XML generation due to parse error for agreement_uuid=%s: %s",
                failure.agreement_uuid,
                failure.error,
            )
        if not xml:
            return []

        generated_agreement_uuids = [str(item.agreement_uuid) for item in xml]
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
        _ = conn.execute(
            text(
                f"""
                UPDATE {xml_table}
                SET ai_repair_attempted = 1
                WHERE agreement_uuid IN :uuids
                  AND latest = 1
                  AND NOT (ai_repair_attempted <=> 1)
                """
            ).bindparams(bindparam("uuids", expanding=True)),
            {"uuids": generated_agreement_uuids},
        )
        _ = refresh_latest_sections_search(conn, db.database, generated_agreement_uuids)

    mark_logical_run_stage_completed(
        context=context,
        db=db,
        job_name="ingestion_cleanup_a",
        stage_name="ingestion_cleanup_a_post_repair_build_xml",
    )
    return sorted(set(generated_agreement_uuids))


@dg.asset(
    name="05-10_ingestion_cleanup_a_post_repair_verify_xml",
    ins={"rebuilt_agreement_uuids": dg.AssetIn(key=ingestion_cleanup_a_post_repair_build_xml_asset.key)},
)
def ingestion_cleanup_a_post_repair_verify_xml_asset(
    context: AssetExecutionContext,
    db: DBResource,
    pipeline_config: PipelineConfig,
    rebuilt_agreement_uuids: List[str],
) -> List[str]:
    return _run_managed_post_repair_verify(
        context,
        db,
        pipeline_config,
        upstream_agreement_uuids=rebuilt_agreement_uuids,
        job_name="ingestion_cleanup_a",
        request_filename="ingestion_cleanup_a_post_repair_verify_requests.jsonl",
    )


@dg.asset(
    name="05-13_ingestion_cleanup_b_post_repair_build_xml",
    ins={"reconciled_agreement_uuids": dg.AssetIn(key=ingestion_cleanup_b_reconcile_tags.key)},
)
def ingestion_cleanup_b_post_repair_build_xml_asset(
    context: AssetExecutionContext,
    db: DBResource,
    pipeline_config: PipelineConfig,
    reconciled_agreement_uuids: List[str],
) -> List[str]:
    should_skip, current_stage = should_skip_managed_stage(
        context=context,
        db=db,
        job_name="ingestion_cleanup_b",
        stage_name="ingestion_cleanup_b_post_repair_build_xml",
    )
    if should_skip:
        context.log.info(
            "ingestion_cleanup_b_post_repair_build_xml_asset: skipping because logical run already reached %s.",
            current_stage,
        )
        return []
    agreement_batch_size = pipeline_config.xml_agreement_batch_size
    target_agreement_uuids = load_active_scope_for_job(
        context,
        db=db,
        job_name="ingestion_cleanup_b",
        fallback_agreement_uuids=reconciled_agreement_uuids,
    )
    target_agreement_uuids = sorted(set(target_agreement_uuids))
    scoped_limit = max(agreement_batch_size, len(target_agreement_uuids))
    if not target_agreement_uuids:
        context.log.info("ingestion_cleanup_b_post_repair_build_xml_asset: no upstream agreements from ingestion_cleanup_b_reconcile_tags.")
        return []

    engine = db.get_engine()
    schema = db.database
    agreements_table = f"{schema}.agreements"
    pages_table = f"{schema}.pages"
    tagged_outputs_table = f"{schema}.tagged_outputs"
    xml_table = f"{schema}.xml"

    with engine.begin() as conn:
        agreement_uuids = (
            conn.execute(
                text(canonical_post_repair_build_queue_sql(schema, scoped=True)).bindparams(
                    bindparam("target_uuids", expanding=True)
                ),
                {"limit": scoped_limit, "target_uuids": target_agreement_uuids},
            )
            .scalars()
            .all()
        )
        if not agreement_uuids:
            return []

        rows = (
            conn.execute(
                text(
                    f"""
                    SELECT
                        p.agreement_uuid,
                        p.page_uuid,
                        p.page_order,
                        p.raw_page_content,
                        COALESCE(p.gold_label, p.source_page_type) AS source_page_type,
                        CASE
                            WHEN COALESCE(p.gold_label, p.source_page_type) = 'body' THEN
                                COALESCE(
                                    tgo.tagged_text_gold,
                                    tgo.tagged_text_corrected,
                                    tgo.tagged_text,
                                    p.processed_page_content
                                )
                            ELSE p.processed_page_content
                        END AS tagged_output,
                        url,
                        acquirer,
                        target,
                        filing_date,
                        source_is_txt,
                        source_is_html
                    FROM {pages_table} p
                    JOIN {agreements_table} a
                        ON p.agreement_uuid = a.agreement_uuid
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
            text(
                f"""
                SELECT agreement_uuid, MAX(version) AS max_version
                FROM {xml_table}
                WHERE agreement_uuid IN :uuids
                GROUP BY agreement_uuid
                """
            ),
            {"uuids": tuple(agreement_uuids)},
        ).mappings().fetchall()
        version_map = {
            str(row["agreement_uuid"]): int(row["max_version"]) + 1
            for row in existing_versions
        }

        df = apply_safe_xml_tag_repairs_to_df(
            df,
            context=context,
            log_prefix="ingestion_cleanup_b_post_repair_build_xml_asset",
        )
        xml, xml_generation_failures = generate_xml(df, version_map)
        for failure in xml_generation_failures:
            context.log.warning(
                "ingestion_cleanup_b_post_repair_build_xml_asset: skipping XML generation due to parse error for agreement_uuid=%s: %s",
                failure.agreement_uuid,
                failure.error,
            )
        if not xml:
            return []

        generated_agreement_uuids = [str(item.agreement_uuid) for item in xml]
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
        _ = conn.execute(
            text(
                f"""
                UPDATE {xml_table}
                SET ai_repair_attempted = 1
                WHERE agreement_uuid IN :uuids
                  AND latest = 1
                  AND NOT (ai_repair_attempted <=> 1)
                """
            ).bindparams(bindparam("uuids", expanding=True)),
            {"uuids": generated_agreement_uuids},
        )
        _ = refresh_latest_sections_search(conn, db.database, generated_agreement_uuids)

    mark_logical_run_stage_completed(
        context=context,
        db=db,
        job_name="ingestion_cleanup_b",
        stage_name="ingestion_cleanup_b_post_repair_build_xml",
    )
    return sorted(set(generated_agreement_uuids))


@dg.asset(
    name="05-14_ingestion_cleanup_b_post_repair_verify_xml",
    ins={"rebuilt_agreement_uuids": dg.AssetIn(key=ingestion_cleanup_b_post_repair_build_xml_asset.key)},
)
def ingestion_cleanup_b_post_repair_verify_xml_asset(
    context: AssetExecutionContext,
    db: DBResource,
    pipeline_config: PipelineConfig,
    rebuilt_agreement_uuids: List[str],
) -> List[str]:
    return _run_managed_post_repair_verify(
        context,
        db,
        pipeline_config,
        upstream_agreement_uuids=rebuilt_agreement_uuids,
        job_name="ingestion_cleanup_b",
        request_filename="ingestion_cleanup_b_post_repair_verify_requests.jsonl",
    )
