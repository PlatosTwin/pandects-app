from collections.abc import Sequence
from typing import cast

import dagster as dg
from dagster import AssetExecutionContext
from sqlalchemy import bindparam, text

from etl.defs.e_reconcile_tags import reconcile_tags
from etl.defs.f_xml_asset import (
    ingestion_cleanup_c_xml_verify_asset,
    ingestion_cleanup_a_xml_verify_asset,
    regular_ingest_xml_verify_asset,
    xml_verify_asset,
)
from etl.defs.f_xml_repair_cycle_asset import (
    ingestion_cleanup_a_post_repair_verify_xml_asset,
    ingestion_cleanup_b_post_repair_verify_xml_asset,
    post_repair_verify_xml_asset,
    regular_ingest_post_repair_verify_xml_asset,
)
from etl.defs.resources import DBResource, PipelineConfig
from etl.domain.g_sections import extract_sections_from_xml
from etl.utils.db_utils import delete_stale_sections, upsert_sections
from etl.utils.logical_job_runs import (
    load_active_scope_for_job,
    run_managed_stage,
    start_or_resume_logical_run,
)
from etl.utils.latest_sections_search import refresh_latest_sections_search
from etl.utils.notices_sections import taxonomy_label_tables_present
from etl.utils.pipeline_state_sql import canonical_fresh_sections_queue_sql
from etl.utils.section_text_search import refresh_section_text_search
from etl.utils.served_taxonomy import (
    move_labels_of_reused_article_uuids,
    move_labels_to_rebuilt_sections,
    refresh_section_standard_ids,
    refresh_tax_clauses,
    refresh_xml_standard_ids,
)


def _select_sections_cleanup_scope(
    *,
    db: DBResource,
    pipeline_config: PipelineConfig,
) -> list[str]:
    agreement_batch_size = pipeline_config.xml_agreement_batch_size
    single_batch_run = pipeline_config.runs_single_batch()
    engine = db.get_engine()
    schema = db.database
    last_uuid = ""
    selected_agreement_uuids: list[str] = []

    while True:
        with engine.begin() as conn:
            agreement_uuids = [
                str(row)
                for row in cast(
                    "Sequence[object]",
                    conn.execute(
                        text(canonical_fresh_sections_queue_sql(schema)),
                        {"last_uuid": last_uuid, "lim": agreement_batch_size},
                    ).scalars().all(),
                )
            ]

        if not agreement_uuids:
            break

        selected_agreement_uuids.extend(agreement_uuids)
        last_uuid = agreement_uuids[-1]

        if single_batch_run:
            break

    return sorted(set(selected_agreement_uuids))


def _run_sections_for_agreements(
    context: AssetExecutionContext,
    db: DBResource,
    pipeline_config: PipelineConfig,
    *,
    target_agreement_uuids: list[str] | None,
    log_prefix: str,
) -> list[str]:
    agreement_batch_size = pipeline_config.xml_agreement_batch_size
    single_batch_run = pipeline_config.runs_single_batch()

    engine = db.get_engine()
    schema = db.database
    xml_table = f"{schema}.xml"
    last_uuid = ""
    processed_agreement_uuids: list[str] = []

    explicit_scope = target_agreement_uuids is not None
    scoped_uuids = sorted(set(target_agreement_uuids or []))
    if explicit_scope and not scoped_uuids:
        context.log.info("%s: explicit empty scope; no section extraction work to run.", log_prefix)
        return []
    use_scope = len(scoped_uuids) > 0
    scoped_limit = max(agreement_batch_size, len(scoped_uuids))
    if use_scope and len(scoped_uuids) > agreement_batch_size:
        context.log.info(
            "%s: upstream scope has %s agreements, exceeding xml_agreement_batch_size=%s; "
            + "processing the full run-scoped XML set.",
            log_prefix,
            len(scoped_uuids),
            agreement_batch_size,
        )

    while True:
        with engine.begin() as conn:
            agreement_uuids: Sequence[str]
            if use_scope:
                agreement_uuids = (
                    conn.execute(
                        text(canonical_fresh_sections_queue_sql(schema, scoped=True)).bindparams(
                            bindparam("auuids", expanding=True)
                        ),
                        {"auuids": tuple(scoped_uuids), "lim": scoped_limit},
                    )
                    .scalars()
                    .all()
                )
            else:
                agreement_uuids = (
                    conn.execute(
                        text(canonical_fresh_sections_queue_sql(schema, scoped=False)),
                        {"last_uuid": last_uuid, "lim": agreement_batch_size},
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
                        SELECT m.xml, m.agreement_uuid, m.version AS xml_version
                        FROM {xml_table} AS m
                        WHERE m.agreement_uuid IN :auuids
                          AND m.latest = 1
                        ORDER BY m.agreement_uuid
                        """
                    ).bindparams(bindparam("auuids", expanding=True)),
                    {"auuids": tuple(agreement_uuids)},
                )
                .mappings()
                .fetchall()
            )

            staged: list[dict[str, object]] = []
            for r in rows:
                xml_str = cast(str, r["xml"])
                agr_uuid = str(r["agreement_uuid"])  # pyright: ignore[reportAny]
                xml_version = cast(int, r["xml_version"])
                secs = extract_sections_from_xml(xml_str)
                for s in secs:
                    staged.append(
                        {
                            "agreement_uuid": agr_uuid,
                            "section_uuid": s["section_uuid"],
                            "article_title": s["article_title"],
                            "article_title_normed": s["article_title_normed"],
                            "article_order": s.get("article_order"),
                            "section_title": s["section_title"],
                            "section_title_normed": s["section_title_normed"],
                            "section_order": s.get("section_order"),
                            "xml_content": s["xml_content"],
                            "xml_version": xml_version,
                        }
                    )
                processed_agreement_uuids.append(agr_uuid)

            if staged:
                has_labels = taxonomy_label_tables_present(conn, db.database)
                # Before the upsert: it overwrites the text that the labels describe.
                article_labels_moved, article_labels_deleted = (
                    move_labels_of_reused_article_uuids(conn, db.database, staged) if has_labels else (0, 0)
                )
                upsert_sections(staged, db.database, conn)
                agreement_versions = {str(s["agreement_uuid"]): cast(int, s["xml_version"]) for s in staged}
                # Before the stale delete: a section whose uuid changed keeps its taxonomy labels.
                labels_moved = (
                    move_labels_to_rebuilt_sections(conn, db.database, agreement_versions) if has_labels else 0
                )
                stale_deleted = delete_stale_sections(agreement_versions, db.database, conn)
                xml_labeled = 0
                if has_labels:
                    rebuilt = sorted(agreement_versions)
                    _ = refresh_section_standard_ids(conn, db.database, rebuilt)
                    _ = refresh_tax_clauses(conn, db.database, rebuilt)
                    xml_labeled = refresh_xml_standard_ids(conn, db.database, rebuilt)
                context.log.info(
                    "%s: upserted %s sections from %s agreements (deleted %s stale sections; "
                    + "moved the taxonomy labels of %s renamed sections; of articles with a repeated heading, "
                    + "moved %s and deleted %s; wrote standardId in %s XMLs)",
                    log_prefix,
                    len(staged),
                    len(rows),
                    stale_deleted,
                    labels_moved,
                    article_labels_moved,
                    article_labels_deleted,
                    xml_labeled,
                )
            if rows:
                refreshed = refresh_latest_sections_search(conn, db.database, agreement_uuids)
                text_refreshed = refresh_section_text_search(
                    conn,
                    db.database,
                    [str(agreement_uuid) for agreement_uuid in agreement_uuids],
                )
                context.log.info(
                    "%s: refreshed latest_sections_search for %s agreements "
                    + "(%s metadata rows, %s text rows).",
                    log_prefix,
                    len(agreement_uuids),
                    refreshed,
                    text_refreshed,
                )

            if use_scope:
                break

            last_uuid = str(agreement_uuids[-1])

        if single_batch_run:
            break

    return sorted(set(processed_agreement_uuids))


@dg.asset(deps=[xml_verify_asset, reconcile_tags, post_repair_verify_xml_asset], name="06_sections_asset")
def sections_asset(
    context: AssetExecutionContext,
    db: DBResource,
    pipeline_config: PipelineConfig,
) -> list[str]:
    # Backward-compatible manual sections run (not run-scoped).
    return _run_sections_for_agreements(
        context,
        db,
        pipeline_config,
        target_agreement_uuids=None,
        log_prefix="sections_asset",
    )


@dg.asset(
    name="06-01_sections_from_fresh_xml",
    ins={"verified_fresh_agreement_uuids": dg.AssetIn(key=xml_verify_asset.key)},
)
def sections_from_fresh_xml_asset(
    context: AssetExecutionContext,
    db: DBResource,
    pipeline_config: PipelineConfig,
    verified_fresh_agreement_uuids: list[str],
) -> list[str]:
    scoped_uuids = sorted(set(verified_fresh_agreement_uuids))
    if len(scoped_uuids) > pipeline_config.xml_agreement_batch_size:
        context.log.warning(
            "sections_from_fresh_xml_asset: upstream agreement scope has %s uuids, "
            + "which exceeds xml_agreement_batch_size=%s; falling back to canonical sections queue.",
            len(scoped_uuids),
            pipeline_config.xml_agreement_batch_size,
        )
        target_agreement_uuids = None
    else:
        target_agreement_uuids = scoped_uuids or None
    return _run_sections_for_agreements(
        context,
        db,
        pipeline_config,
        target_agreement_uuids=target_agreement_uuids,
        log_prefix="sections_from_fresh_xml_asset",
    )


@dg.asset(
    name="06-01_regular_ingest_sections_from_fresh_xml",
    ins={"verified_fresh_agreement_uuids": dg.AssetIn(key=regular_ingest_xml_verify_asset.key)},
)
def regular_ingest_sections_from_fresh_xml_asset(
    context: AssetExecutionContext,
    db: DBResource,
    pipeline_config: PipelineConfig,
    verified_fresh_agreement_uuids: list[str],
) -> list[str]:
    return run_managed_stage(
        context=context,
        db=db,
        job_name="regular_ingest",
        stage_name="regular_ingest_sections_from_fresh_xml",
        log_prefix="regular_ingest_sections_from_fresh_xml_asset",
        skip_if_completed=True,
        skip_value=[],
        body=lambda: _run_sections_for_agreements(
            context,
            db,
            pipeline_config,
            target_agreement_uuids=load_active_scope_for_job(
                context,
                db=db,
                job_name="regular_ingest",
                fallback_agreement_uuids=verified_fresh_agreement_uuids,
            ),
            log_prefix="regular_ingest_sections_from_fresh_xml_asset",
        ),
    )


@dg.asset(
    name="06-02_sections_from_repair_xml",
    ins={"verified_repair_agreement_uuids": dg.AssetIn(key=post_repair_verify_xml_asset.key)},
)
def sections_from_repair_xml_asset(
    context: AssetExecutionContext,
    db: DBResource,
    pipeline_config: PipelineConfig,
    verified_repair_agreement_uuids: list[str],
) -> list[str]:
    return _run_sections_for_agreements(
        context,
        db,
        pipeline_config,
        target_agreement_uuids=verified_repair_agreement_uuids,
        log_prefix="sections_from_repair_xml_asset",
    )


@dg.asset(
    name="06-02_regular_ingest_sections_from_repair_xml",
    ins={"verified_repair_agreement_uuids": dg.AssetIn(key=regular_ingest_post_repair_verify_xml_asset.key)},
)
def regular_ingest_sections_from_repair_xml_asset(
    context: AssetExecutionContext,
    db: DBResource,
    pipeline_config: PipelineConfig,
    verified_repair_agreement_uuids: list[str],
) -> list[str]:
    return run_managed_stage(
        context=context,
        db=db,
        job_name="regular_ingest",
        stage_name="regular_ingest_sections_from_repair_xml",
        log_prefix="regular_ingest_sections_from_repair_xml_asset",
        skip_if_completed=True,
        skip_value=[],
        body=lambda: _run_sections_for_agreements(
            context,
            db,
            pipeline_config,
            target_agreement_uuids=load_active_scope_for_job(
                context,
                db=db,
                job_name="regular_ingest",
                fallback_agreement_uuids=verified_repair_agreement_uuids,
            ),
            log_prefix="regular_ingest_sections_from_repair_xml_asset",
        ),
    )


@dg.asset(
    name="06-03_ingestion_cleanup_a_sections_from_fresh_xml",
    ins={"verified_fresh_agreement_uuids": dg.AssetIn(key=ingestion_cleanup_a_xml_verify_asset.key)},
)
def ingestion_cleanup_a_sections_from_fresh_xml_asset(
    context: AssetExecutionContext,
    db: DBResource,
    pipeline_config: PipelineConfig,
    verified_fresh_agreement_uuids: list[str],
) -> list[str]:
    return run_managed_stage(
        context=context,
        db=db,
        job_name="ingestion_cleanup_a",
        stage_name="ingestion_cleanup_a_sections_from_fresh_xml",
        log_prefix="ingestion_cleanup_a_sections_from_fresh_xml_asset",
        skip_if_completed=True,
        skip_value=[],
        body=lambda: _run_sections_for_agreements(
            context,
            db,
            pipeline_config,
            target_agreement_uuids=load_active_scope_for_job(
                context,
                db=db,
                job_name="ingestion_cleanup_a",
                fallback_agreement_uuids=verified_fresh_agreement_uuids,
            ),
            log_prefix="ingestion_cleanup_a_sections_from_fresh_xml_asset",
        ),
    )


@dg.asset(
    name="06-04_ingestion_cleanup_a_sections_from_repair_xml",
    ins={"verified_repair_agreement_uuids": dg.AssetIn(key=ingestion_cleanup_a_post_repair_verify_xml_asset.key)},
)
def ingestion_cleanup_a_sections_from_repair_xml_asset(
    context: AssetExecutionContext,
    db: DBResource,
    pipeline_config: PipelineConfig,
    verified_repair_agreement_uuids: list[str],
) -> list[str]:
    return run_managed_stage(
        context=context,
        db=db,
        job_name="ingestion_cleanup_a",
        stage_name="ingestion_cleanup_a_sections_from_repair_xml",
        log_prefix="ingestion_cleanup_a_sections_from_repair_xml_asset",
        skip_if_completed=True,
        skip_value=[],
        body=lambda: _run_sections_for_agreements(
            context,
            db,
            pipeline_config,
            target_agreement_uuids=load_active_scope_for_job(
                context,
                db=db,
                job_name="ingestion_cleanup_a",
                fallback_agreement_uuids=verified_repair_agreement_uuids,
            ),
            log_prefix="ingestion_cleanup_a_sections_from_repair_xml_asset",
        ),
    )


@dg.asset(
    name="06-05_ingestion_cleanup_b_sections_from_repair_xml",
    ins={"verified_repair_agreement_uuids": dg.AssetIn(key=ingestion_cleanup_b_post_repair_verify_xml_asset.key)},
)
def ingestion_cleanup_b_sections_from_repair_xml_asset(
    context: AssetExecutionContext,
    db: DBResource,
    pipeline_config: PipelineConfig,
    verified_repair_agreement_uuids: list[str],
) -> list[str]:
    return run_managed_stage(
        context=context,
        db=db,
        job_name="ingestion_cleanup_b",
        stage_name="ingestion_cleanup_b_sections_from_repair_xml",
        log_prefix="ingestion_cleanup_b_sections_from_repair_xml_asset",
        skip_if_completed=True,
        skip_value=[],
        body=lambda: _run_sections_for_agreements(
            context,
            db,
            pipeline_config,
            target_agreement_uuids=load_active_scope_for_job(
                context,
                db=db,
                job_name="ingestion_cleanup_b",
                fallback_agreement_uuids=verified_repair_agreement_uuids,
            ),
            log_prefix="ingestion_cleanup_b_sections_from_repair_xml_asset",
        ),
    )


@dg.asset(
    name="06-06_ingestion_cleanup_c_sections_asset",
    ins={"verified_agreement_uuids": dg.AssetIn(key=ingestion_cleanup_c_xml_verify_asset.key)},
)
def ingestion_cleanup_c_sections_asset(
    context: AssetExecutionContext,
    db: DBResource,
    pipeline_config: PipelineConfig,
    verified_agreement_uuids: list[str],
) -> list[str]:
    scope_uuids = load_active_scope_for_job(
        context,
        db=db,
        job_name="ingestion_cleanup_c",
        fallback_agreement_uuids=verified_agreement_uuids,
    )

    return run_managed_stage(
        context=context,
        db=db,
        job_name="ingestion_cleanup_c",
        stage_name="ingestion_cleanup_c_sections",
        log_prefix="ingestion_cleanup_c_sections_asset",
        skip_if_completed=True,
        skip_value=[],
        body=lambda: _run_sections_for_agreements(
            context,
            db,
            pipeline_config,
            target_agreement_uuids=scope_uuids,
            log_prefix="ingestion_cleanup_c_sections_asset",
        ),
    )


@dg.asset(name="06-07_ingestion_cleanup_d_sections_asset")
def ingestion_cleanup_d_sections_asset(
    context: AssetExecutionContext,
    db: DBResource,
    pipeline_config: PipelineConfig,
) -> list[str]:
    selected_scope = _select_sections_cleanup_scope(
        db=db,
        pipeline_config=pipeline_config,
    )
    logical_run = start_or_resume_logical_run(
        context,
        db=db,
        pipeline_config=pipeline_config,
        job_name="ingestion_cleanup_d",
        initial_stage="ingestion_cleanup_d_sections",
        selected_agreement_uuids=selected_scope,
    )
    scope_uuids = logical_run.agreement_uuids if logical_run is not None else []

    return run_managed_stage(
        context=context,
        db=db,
        job_name="ingestion_cleanup_d",
        stage_name="ingestion_cleanup_d_sections",
        log_prefix="ingestion_cleanup_d_sections_asset",
        skip_if_completed=True,
        skip_value=[],
        body=lambda: _run_sections_for_agreements(
            context,
            db,
            pipeline_config,
            target_agreement_uuids=scope_uuids,
            log_prefix="ingestion_cleanup_d_sections_asset",
        ),
    )
