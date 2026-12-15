"""Apply NER tagging to processed pages and persist outputs."""

from collections.abc import Sequence
from typing import cast

import dagster as dg
from dagster import AssetExecutionContext
from sqlalchemy import bindparam, text

from etl.defs.b_pre_processing_asset import (
    pre_processing_asset,
    regular_ingest_pre_processing_asset,
)
from etl.defs.resources import DBResource, PipelineConfig, TaggingModel
from etl.domain.c_tagging import (
    TaggingModelProtocol,
    TaggingRow,
    tag,
)
from etl.domain.protocols import ContextProtocol as TaggingContext
from etl.utils.db_utils import insert_new_tags
from etl.utils.logical_job_runs import (
    load_active_scope_for_job,
    run_managed_stage,
    start_or_resume_logical_run,
)
from etl.utils.pipeline_state_sql import canonical_tagging_queue_sql


def _run_tagging_for_agreements(
    context: AssetExecutionContext,
    *,
    db: DBResource,
    tagging_model: TaggingModel,
    pipeline_config: PipelineConfig,
    target_agreement_uuids: list[str] | None,
    log_prefix: str,
) -> list[str]:
    explicit_scope = target_agreement_uuids is not None
    inference_model = cast(
        TaggingModelProtocol, cast(object, tagging_model.model())
    )

    agreement_batch_size = pipeline_config.tagging_agreement_batch_size
    single_batch_run = pipeline_config.runs_single_batch()

    last_uuid = ""
    engine = db.get_engine()
    schema = db.database
    pages_table = f"{schema}.pages"
    tagged_outputs_table = f"{schema}.tagged_outputs"
    scoped_uuids = sorted(set(target_agreement_uuids or []))
    if explicit_scope and not scoped_uuids:
        context.log.info("%s: explicit empty scope; nothing to tag.", log_prefix)
        return []
    processed_agreement_uuids: set[str] = set()

    # Each batch reads in one short transaction, tags with no connection
    # open, and writes in a second short transaction, so NER inference never
    # holds a connection or an InnoDB snapshot.
    while True:
        with engine.begin() as conn:
            agreement_uuids: Sequence[str]
            if scoped_uuids:
                agreement_uuids = (
                    conn.execute(
                        text(canonical_tagging_queue_sql(schema, scoped=True)).bindparams(
                            bindparam("auuids", expanding=True)
                        ),
                        {
                            "auuids": tuple(scoped_uuids),
                            "batch_size": max(agreement_batch_size, len(scoped_uuids)),
                        },
                    )
                    .scalars()
                    .all()
                )
            else:
                agreement_uuids = (
                    conn.execute(
                        text(canonical_tagging_queue_sql(schema)),
                        {"last_uuid": last_uuid, "batch_size": agreement_batch_size},
                    )
                    .scalars()
                    .all()
                )
            if not agreement_uuids:
                break

            rows_mapping = (
                conn.execute(
                    text(
                        f"""
                        SELECT
                            p.agreement_uuid,
                            p.page_uuid,
                            p.processed_page_content
                        FROM {pages_table} p
                        LEFT JOIN {tagged_outputs_table} t
                            ON t.page_uuid = p.page_uuid
                        WHERE p.agreement_uuid IN :uuids
                          AND COALESCE(p.gold_label, p.source_page_type) = 'body'
                          AND p.processed_page_content IS NOT NULL
                          AND t.page_uuid IS NULL
                        ORDER BY p.agreement_uuid ASC, p.page_order ASC, p.page_uuid ASC
                        """
                    ).bindparams(bindparam("uuids", expanding=True)),
                    {"uuids": agreement_uuids},
                )
                .mappings()
                .fetchall()
            )

        if not rows_mapping:
            if scoped_uuids:
                break
            last_uuid = str(agreement_uuids[-1])
            continue

        rows: list[TaggingRow] = [
            cast(TaggingRow, cast(object, dict(r))) for r in rows_mapping
        ]
        tagged_pages = tag(
            rows, inference_model, cast(TaggingContext, cast(object, context))
        )

        try:
            with engine.begin() as conn:
                insert_new_tags(tagged_pages, db.database, conn)
        except Exception:
            context.log.exception("%s: error upserting tags", log_prefix)
            raise
        processed_agreement_uuids.update(
            str(row["agreement_uuid"])  # pyright: ignore[reportAny]
            for row in rows_mapping
            if row.get("agreement_uuid") is not None
        )
        context.log.info("%s: successfully tagged %s pages", log_prefix, len(tagged_pages))

        if scoped_uuids:
            break

        last_uuid = str(agreement_uuids[-1])

        if single_batch_run:
            break

    return sorted(processed_agreement_uuids)


def _select_tagging_scope(
    *,
    db: DBResource,
    pipeline_config: PipelineConfig,
) -> list[str]:
    agreement_batch_size = pipeline_config.tagging_agreement_batch_size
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
                        text(canonical_tagging_queue_sql(schema)),
                        {"last_uuid": last_uuid, "batch_size": agreement_batch_size},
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


@dg.asset(deps=[pre_processing_asset], name="03_tagging_asset")
def tagging_asset(
    context: AssetExecutionContext,
    db: DBResource,
    tagging_model: TaggingModel,
    pipeline_config: PipelineConfig,
) -> None:
    """Apply NER tagging to processed pages.

    Args:
        context: Dagster execution context.
        db: Database resource for connection.
        tagging_model: Model for page tagging.
        pipeline_config: Pipeline configuration.
    """
    context.log.info("Running tagging")
    processed_agreement_uuids = _run_tagging_for_agreements(
        context,
        db=db,
        tagging_model=tagging_model,
        pipeline_config=pipeline_config,
        target_agreement_uuids=None,
        log_prefix="tagging_asset",
    )
    context.log.info("tagging_asset: processed %s agreements", len(processed_agreement_uuids))


@dg.asset(
    name="03-01_regular_ingest_tagging_asset",
    ins={"pre_processed_agreement_uuids": dg.AssetIn(key=regular_ingest_pre_processing_asset.key)},
)
def regular_ingest_tagging_asset(
    context: AssetExecutionContext,
    db: DBResource,
    tagging_model: TaggingModel,
    pipeline_config: PipelineConfig,
    pre_processed_agreement_uuids: list[str],
) -> list[str]:
    scope_uuids = load_active_scope_for_job(
        context,
        db=db,
        job_name="regular_ingest",
        fallback_agreement_uuids=pre_processed_agreement_uuids,
    )

    def _tag() -> list[str]:
        processed_agreement_uuids = _run_tagging_for_agreements(
            context,
            db=db,
            tagging_model=tagging_model,
            pipeline_config=pipeline_config,
            target_agreement_uuids=scope_uuids,
            log_prefix="regular_ingest_tagging_asset",
        )
        return processed_agreement_uuids

    return run_managed_stage(
        context=context,
        db=db,
        job_name="regular_ingest",
        stage_name="regular_ingest_tagging",
        log_prefix="regular_ingest_tagging_asset",
        skip_if_completed=True,
        skip_value=scope_uuids,
        body=_tag,
    )


@dg.asset(name="03-02_ingestion_cleanup_a_tagging_asset")
def ingestion_cleanup_a_tagging_asset(
    context: AssetExecutionContext,
    db: DBResource,
    tagging_model: TaggingModel,
    pipeline_config: PipelineConfig,
) -> list[str]:
    selected_scope = _select_tagging_scope(
        db=db,
        pipeline_config=pipeline_config,
    )
    logical_run = start_or_resume_logical_run(
        context,
        db=db,
        pipeline_config=pipeline_config,
        job_name="ingestion_cleanup_a",
        initial_stage="ingestion_cleanup_a_tagging",
        selected_agreement_uuids=selected_scope,
    )
    scope_uuids = logical_run.agreement_uuids if logical_run is not None else []

    def _tag() -> list[str]:
        processed_agreement_uuids = _run_tagging_for_agreements(
            context,
            db=db,
            tagging_model=tagging_model,
            pipeline_config=pipeline_config,
            target_agreement_uuids=scope_uuids,
            log_prefix="ingestion_cleanup_a_tagging_asset",
        )
        return processed_agreement_uuids

    return run_managed_stage(
        context=context,
        db=db,
        job_name="ingestion_cleanup_a",
        stage_name="ingestion_cleanup_a_tagging",
        log_prefix="ingestion_cleanup_a_tagging_asset",
        skip_if_completed=True,
        skip_value=scope_uuids,
        body=_tag,
    )
