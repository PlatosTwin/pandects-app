"""Persisted logical run state for resumable ETL jobs.

The step-facing functions live here, so tests that patch
etl.utils.logical_job_runs.<name> still reach the calls between them.
"""
# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false, reportAny=false, reportDeprecated=false, reportExplicitAny=false, reportPrivateUsage=false

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, TypeVar
from uuid import uuid4

from dagster import AssetExecutionContext
from sqlalchemy import text

from etl.defs.resources import DBResource, PipelineConfig
from etl.utils.logical_job_runs.ownership import (
    _current_dagster_run_id as _current_dagster_run_id,
    _dagster_root_run_id as _dagster_root_run_id,
    _DAGSTER_RESUME_RETRY_TAG as _DAGSTER_RESUME_RETRY_TAG,
    _is_resume_retry_dagster_run as _is_resume_retry_dagster_run,
    _fetch_unfinished_run_for_reexecuted_dagster_run as _fetch_unfinished_run_for_reexecuted_dagster_run,
    _owned_by_other_live_dagster_run as _owned_by_other_live_dagster_run,
    _warned_live_owner_pairs as _warned_live_owner_pairs,
    _warn_owned_by_other_live_dagster_run as _warn_owned_by_other_live_dagster_run,
    _claim_logical_run_for_context as _claim_logical_run_for_context,
    _load_logical_run_for_progress as _load_logical_run_for_progress,
    _dagster_run_is_alive as _dagster_run_is_alive,
    _reconcile_orphaned_running_runs as _reconcile_orphaned_running_runs,
    _fetch_resumable_logical_run_for_context as _fetch_resumable_logical_run_for_context,
    _log_resume_banner as _log_resume_banner,
)
from etl.utils.logical_job_runs.stages import (
    MANAGED_LOGICAL_JOB_NAMES as MANAGED_LOGICAL_JOB_NAMES,
    MANAGED_JOB_STAGE_SEQUENCE as MANAGED_JOB_STAGE_SEQUENCE,
    normalize_managed_stage_name as normalize_managed_stage_name,
    _stage_index as _stage_index,
    _stage_sort_key as _stage_sort_key,
    _infer_completed_stages_from_current_stage as _infer_completed_stages_from_current_stage,
    _decode_completed_stages as _decode_completed_stages,
    _encode_completed_stages as _encode_completed_stages,
    _highest_completed_stage as _highest_completed_stage,
)
from etl.utils.logical_job_runs.store import (
    LOGICAL_RUN_STATUS_RUNNING as LOGICAL_RUN_STATUS_RUNNING,
    LOGICAL_RUN_STATUS_COMPLETED as LOGICAL_RUN_STATUS_COMPLETED,
    LOGICAL_RUN_STATUS_FAILED as LOGICAL_RUN_STATUS_FAILED,
    LOGICAL_RUN_STATUS_ABANDONED as LOGICAL_RUN_STATUS_ABANDONED,
    _SCOPE_INSERT_CHUNK_SIZE as _SCOPE_INSERT_CHUNK_SIZE,
    _COMPLETED_STAGES_MIGRATION as _COMPLETED_STAGES_MIGRATION,
    _hydrate_logical_run_row as _hydrate_logical_run_row,
    _insert_agreement_scope as _insert_agreement_scope,
    assert_logical_job_run_tables_exist as assert_logical_job_run_tables_exist,
    fetch_active_logical_run as fetch_active_logical_run,
    _resumable_logical_runs as _resumable_logical_runs,
    _fetch_running_run_for_dagster_run as _fetch_running_run_for_dagster_run,
    _claim_logical_run_row as _claim_logical_run_row,
    load_logical_run_scope as load_logical_run_scope,
    fetch_agreement_uuids_in_unfinished_logical_runs as fetch_agreement_uuids_in_unfinished_logical_runs,
    has_unfinished_logical_run as has_unfinished_logical_run,
    _abandon_active_runs as _abandon_active_runs,
)
from etl.utils.sql_dialect import qualified_table


_StageResult = TypeVar("_StageResult")


@dataclass(frozen=True)
class LogicalJobRun:
    logical_run_id: str
    job_name: str
    status: str
    current_stage: str | None
    completed_stages: list[str]
    agreement_uuids: list[str]
    resumed_existing: bool


def _pipeline_config_payload(pipeline_config: PipelineConfig) -> str | None:
    dump_fn = getattr(pipeline_config, "model_dump", None)
    if callable(dump_fn):
        return json.dumps(dump_fn(mode="json"), sort_keys=True)
    return None


def load_active_logical_run(
    *,
    db: DBResource,
    job_name: str,
    context: AssetExecutionContext | None = None,
) -> dict[str, Any] | None:
    """The logical run whose progress a step should use.

    Asset code passes its context so the run is chosen by Dagster-run
    ownership (see _claim_logical_run_for_context); without it, the newest
    RUNNING logical run of the job is returned.
    """
    engine = db.get_engine()
    schema = db.database
    with engine.begin() as conn:
        assert_logical_job_run_tables_exist(conn, schema=schema)
        return _load_logical_run_for_progress(conn, schema=schema, job_name=job_name, context=context)


def start_or_resume_logical_run(
    context: AssetExecutionContext,
    *,
    db: DBResource,
    pipeline_config: PipelineConfig,
    job_name: str,
    initial_stage: str,
    selected_agreement_uuids: list[str],
    start_beside_live_runs: bool = False,
) -> LogicalJobRun | None:
    """Start, resume or continue the logical run for a managed job's step.

    In resume mode this raises if another live Dagster run owns an unfinished
    logical run of the job. A caller that has already done irreversible
    scoping work since an earlier call found nothing to resume (regular
    ingest staging) passes start_beside_live_runs=True, so the work it just
    did gets its own logical run instead of being stranded.
    """
    if job_name not in MANAGED_LOGICAL_JOB_NAMES:
        raise ValueError(f"Unsupported logical job name: {job_name}")

    scope = sorted({str(agreement_uuid) for agreement_uuid in selected_agreement_uuids if agreement_uuid})
    engine = db.get_engine()
    schema = db.database

    with engine.begin() as conn:
        assert_logical_job_run_tables_exist(conn, schema=schema)
        _reconcile_orphaned_running_runs(context, conn, schema=schema, job_name=job_name)
        continuing_reexecuted_run = False
        if pipeline_config.resume_logical_runs and not pipeline_config.force_new_logical_run:
            existing_run = _fetch_resumable_logical_run_for_context(
                context,
                conn,
                schema=schema,
                job_name=job_name,
                start_beside_live_runs=start_beside_live_runs,
            )
        else:
            # Every managed step of a Dagster run calls this. Starting fresh
            # applies only to the first one; later steps of the same Dagster
            # run must continue the logical run it started, not abandon it.
            existing_run = _fetch_running_run_for_dagster_run(
                conn,
                schema=schema,
                job_name=job_name,
                dagster_run_id=_current_dagster_run_id(context),
            )
            if existing_run is None:
                existing_run = _fetch_unfinished_run_for_reexecuted_dagster_run(
                    context,
                    conn,
                    schema=schema,
                    job_name=job_name,
                )
                continuing_reexecuted_run = existing_run is not None
        if existing_run is not None:
            logical_run_id = str(existing_run["logical_run_id"])
            resumed_scope = load_logical_run_scope(conn, schema=schema, logical_run_id=logical_run_id)
            _log_resume_banner(
                context,
                job_name=job_name,
                existing_run=existing_run,
                resumed_scope=resumed_scope,
                continuing_reexecuted_run=continuing_reexecuted_run,
            )
            current_run_id = _current_dagster_run_id(context)
            if current_run_id is not None and not _claim_logical_run_row(
                conn,
                schema=schema,
                logical_run=existing_run,
                dagster_run_id=current_run_id,
            ):
                raise RuntimeError(
                    f"{job_name}: logical run {logical_run_id} was claimed by another Dagster run while this "
                    + "run was resuming it; relaunch once that run finishes."
                )
            return LogicalJobRun(
                logical_run_id=logical_run_id,
                job_name=job_name,
                status=LOGICAL_RUN_STATUS_RUNNING,
                current_stage=str(existing_run["current_stage"]) if existing_run.get("current_stage") is not None else None,
                completed_stages=list(existing_run.get("completed_stages", [])),
                agreement_uuids=resumed_scope,
                resumed_existing=True,
            )

        if pipeline_config.force_new_logical_run:
            _abandon_active_runs(conn, schema=schema, job_name=job_name)

        if not scope:
            return None

        logical_run_id = str(uuid4())
        insert_columns = [
            "logical_run_id",
            "job_name",
            "status",
            "current_stage",
            "completed_stages_json",
            "dagster_run_id",
            "config_json",
            "scope_size",
            "started_at",
            "updated_at",
            "finished_at",
        ]
        insert_values = [
            ":logical_run_id",
            ":job_name",
            ":status",
            ":current_stage",
            ":completed_stages_json",
            ":dagster_run_id",
            ":config_json",
            ":scope_size",
            "CURRENT_TIMESTAMP",
            "CURRENT_TIMESTAMP",
            "NULL",
        ]
        params: dict[str, Any] = {
            "logical_run_id": logical_run_id,
            "job_name": job_name,
            "status": LOGICAL_RUN_STATUS_RUNNING,
            "current_stage": initial_stage,
            "completed_stages_json": json.dumps([]),
            "dagster_run_id": _current_dagster_run_id(context),
            "config_json": _pipeline_config_payload(pipeline_config),
            "scope_size": len(scope),
        }
        _ = conn.execute(
            text(
                f"""
                INSERT INTO {qualified_table(schema, "pipeline_job_runs", conn)} (
                    {", ".join(insert_columns)}
                ) VALUES (
                    {", ".join(insert_values)}
                )
                """
            ),
            params,
        )
        _insert_agreement_scope(
            conn,
            schema=schema,
            logical_run_id=logical_run_id,
            agreement_uuids=scope,
        )
        return LogicalJobRun(
            logical_run_id=logical_run_id,
            job_name=job_name,
            status=LOGICAL_RUN_STATUS_RUNNING,
            current_stage=initial_stage,
            completed_stages=[],
            agreement_uuids=scope,
            resumed_existing=False,
        )


def load_active_scope_for_job(
    context: AssetExecutionContext,
    *,
    db: DBResource,
    job_name: str,
    fallback_agreement_uuids: list[str],
) -> list[str]:
    fallback_scope = sorted({str(agreement_uuid) for agreement_uuid in fallback_agreement_uuids if agreement_uuid})
    engine = db.get_engine()
    schema = db.database
    with engine.begin() as conn:
        assert_logical_job_run_tables_exist(conn, schema=schema)
        active_run = _claim_logical_run_for_context(context, conn, schema=schema, job_name=job_name)
        if active_run is None:
            return fallback_scope
        logical_run_id = str(active_run["logical_run_id"])
        return load_logical_run_scope(conn, schema=schema, logical_run_id=logical_run_id)


def build_logical_batch_scope_tag(job_name: str, stage_name: str, logical_run_id: str | None) -> str | None:
    if not logical_run_id:
        return None
    return f"{job_name}:{stage_name}:{logical_run_id}"


def build_logical_batch_key(*, logical_run_id: str | None, stage_name: str, default_key: str | None) -> str | None:
    if logical_run_id is None:
        return default_key
    if default_key:
        return f"{logical_run_id}:{stage_name}:{default_key}"
    return f"{logical_run_id}:{stage_name}"


def mark_logical_run_failed(
    *,
    db: DBResource,
    job_name: str,
    stage_name: str | None,
    dagster_run_id: str | None = None,
) -> None:
    engine = db.get_engine()
    schema = db.database
    with engine.begin() as conn:
        assert_logical_job_run_tables_exist(conn, schema=schema)
        logical_run_id: str | None = None
        if dagster_run_id:
            row = conn.execute(
                text(
                    f"""
                    SELECT logical_run_id
                    FROM {qualified_table(schema, "pipeline_job_runs", conn)}
                    WHERE job_name = :job_name
                      AND status = :running_status
                      AND dagster_run_id = :dagster_run_id
                    ORDER BY started_at DESC, logical_run_id DESC
                    LIMIT 1
                    """
                ),
                {
                    "job_name": job_name,
                    "running_status": LOGICAL_RUN_STATUS_RUNNING,
                    "dagster_run_id": dagster_run_id,
                },
            ).scalar()
            if row is not None:
                logical_run_id = str(row)

        if logical_run_id is None:
            active_run = fetch_active_logical_run(conn, schema=schema, job_name=job_name)
            if active_run is None:
                return
            owner_run_id = active_run.get("dagster_run_id")
            if dagster_run_id and owner_run_id and str(owner_run_id) != dagster_run_id:
                # The failing run never owned a logical run; the active one
                # belongs to another Dagster run. If that run is alive it is
                # still making progress, and if it is dead the next start
                # step reconciles it, so recording our stage on it would only
                # mislabel where it stopped.
                return
            logical_run_id = str(active_run["logical_run_id"])

        normalized_stage_name = normalize_managed_stage_name(stage_name)
        _ = conn.execute(
            text(
                f"""
                UPDATE {qualified_table(schema, "pipeline_job_runs", conn)}
                SET current_stage = :current_stage,
                    status = :failed_status,
                    updated_at = CURRENT_TIMESTAMP,
                    finished_at = CURRENT_TIMESTAMP
                WHERE logical_run_id = :logical_run_id
                """
            ),
            {
                "logical_run_id": logical_run_id,
                "current_stage": normalized_stage_name,
                "failed_status": LOGICAL_RUN_STATUS_FAILED,
            },
        )


def should_skip_managed_stage(
    *,
    db: DBResource,
    job_name: str,
    stage_name: str,
    context: AssetExecutionContext | None = None,
) -> tuple[bool, str | None]:
    stage_sequence = MANAGED_JOB_STAGE_SEQUENCE.get(job_name)
    if stage_sequence is None or stage_name not in stage_sequence:
        return False, None

    active_run = load_active_logical_run(db=db, job_name=job_name, context=context)
    if active_run is None:
        return False, None

    current_stage = active_run.get("current_stage")
    completed_stages = {
        stage
        for stage in active_run.get("completed_stages", [])
        if isinstance(stage, str) and stage in stage_sequence
    }
    if stage_name in completed_stages:
        return True, current_stage

    # Backward compatibility for logical runs recorded before completed_stages_json
    # was populated consistently. If a legacy run has no explicit completed-stage
    # history but has already advanced to a later stage, skip any earlier stage.
    current_stage_index = _stage_index(job_name, str(current_stage) if current_stage is not None else None)
    target_stage_index = _stage_index(job_name, stage_name)
    if not completed_stages and current_stage_index > target_stage_index >= 0:
        return True, current_stage

    return False, current_stage


def mark_logical_run_stage_completed(
    *,
    db: DBResource,
    job_name: str,
    stage_name: str,
    complete_run: bool = False,
    context: AssetExecutionContext | None = None,
) -> None:
    engine = db.get_engine()
    schema = db.database
    with engine.begin() as conn:
        assert_logical_job_run_tables_exist(conn, schema=schema)
        active_run = _load_logical_run_for_progress(conn, schema=schema, job_name=job_name, context=context)
        if active_run is None:
            return
        normalized_stage_name = normalize_managed_stage_name(stage_name)
        completed_stages = {
            stage
            for stage in active_run.get("completed_stages", [])
            if isinstance(stage, str)
        }
        if normalized_stage_name is not None:
            completed_stages.add(normalized_stage_name)
        next_stage_name = _highest_completed_stage(job_name, completed_stages) or normalized_stage_name
        params: dict[str, Any] = {
            "logical_run_id": str(active_run["logical_run_id"]),
            "current_stage": next_stage_name,
        }
        set_clauses = [
            "current_stage = :current_stage",
            "updated_at = CURRENT_TIMESTAMP",
        ]
        if complete_run:
            set_clauses.extend(
                [
                    "status = :completed_status",
                    "finished_at = CURRENT_TIMESTAMP",
                ]
            )
        params["completed_stages_json"] = _encode_completed_stages(job_name, completed_stages)
        set_clauses.insert(1, "completed_stages_json = :completed_stages_json")
        if complete_run:
            params["completed_status"] = LOGICAL_RUN_STATUS_COMPLETED
        _ = conn.execute(
            text(
                f"""
                UPDATE {qualified_table(schema, "pipeline_job_runs", conn)}
                SET {", ".join(set_clauses)}
                WHERE logical_run_id = :logical_run_id
                """
            ),
            params,
        )


def run_managed_stage(
    *,
    context: AssetExecutionContext,
    db: DBResource,
    job_name: str,
    stage_name: str,
    log_prefix: str,
    skip_if_completed: bool,
    skip_value: _StageResult,
    body: Callable[[], _StageResult],
) -> _StageResult:
    """Run one managed stage: skip it on resume, else run body and mark the stage completed.

    The stage is marked only after body returns, so a failing body leaves it open.
    """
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
            return skip_value
    result = body()
    mark_logical_run_stage_completed(
        context=context,
        db=db,
        job_name=job_name,
        stage_name=stage_name,
    )
    return result
