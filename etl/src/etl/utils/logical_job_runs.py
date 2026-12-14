"""Persisted logical run state for resumable ETL jobs."""
# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false, reportAny=false, reportDeprecated=false, reportExplicitAny=false

from __future__ import annotations

import json
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any, TypeVar
from uuid import uuid4

from dagster import AssetExecutionContext
from sqlalchemy import bindparam, text

from etl.defs.resources import DBResource, PipelineConfig
from etl.utils.schema_guards import assert_tables_exist

_StageResult = TypeVar("_StageResult")

LOGICAL_RUN_STATUS_RUNNING = "RUNNING"
LOGICAL_RUN_STATUS_COMPLETED = "COMPLETED"
LOGICAL_RUN_STATUS_FAILED = "FAILED"
LOGICAL_RUN_STATUS_ABANDONED = "ABANDONED"

_SCOPE_INSERT_CHUNK_SIZE = 1000

MANAGED_LOGICAL_JOB_NAMES = {
    "regular_ingest",
    "ingestion_cleanup_a",
    "ingestion_cleanup_b",
    "ingestion_cleanup_c",
    "ingestion_cleanup_d",
}

MANAGED_JOB_STAGE_SEQUENCE: dict[str, tuple[str, ...]] = {
    "regular_ingest": (
        "regular_ingest_staging",
        "regular_ingest_pre_processing",
        "regular_ingest_tagging",
        "regular_ingest_build_xml",
        "regular_ingest_verify_xml",
        "regular_ingest_ai_repair_enqueue",
        "regular_ingest_ai_repair_poll",
        "regular_ingest_reconcile_tags",
        "regular_ingest_post_repair_build_xml",
        "regular_ingest_post_repair_verify_xml",
        "regular_ingest_sections_from_fresh_xml",
        "regular_ingest_sections_from_repair_xml",
        "regular_ingest_taxonomy_llm",
        "regular_ingest_tax_module",
        "regular_ingest_taxonomy_gold_backfill",
        "regular_ingest_tx_metadata_offline",
        "regular_ingest_tx_metadata_web_search",
    ),
    "ingestion_cleanup_a": (
        "ingestion_cleanup_a_tagging",
        "ingestion_cleanup_a_build_xml",
        "ingestion_cleanup_a_verify_xml",
        "ingestion_cleanup_a_sections_from_fresh_xml",
        "ingestion_cleanup_a_ai_repair_enqueue",
        "ingestion_cleanup_a_ai_repair_poll",
        "ingestion_cleanup_a_reconcile_tags",
        "ingestion_cleanup_a_post_repair_build_xml",
        "ingestion_cleanup_a_post_repair_verify_xml",
        "ingestion_cleanup_a_sections_from_repair_xml",
        "ingestion_cleanup_a_taxonomy_llm",
        "ingestion_cleanup_a_tax_module",
        "ingestion_cleanup_a_taxonomy_gold_backfill",
        "ingestion_cleanup_a_tx_metadata_offline",
        "ingestion_cleanup_a_tx_metadata_web_search",
    ),
    "ingestion_cleanup_b": (
        "ingestion_cleanup_b_ai_repair_enqueue",
        "ingestion_cleanup_b_ai_repair_poll",
        "ingestion_cleanup_b_reconcile_tags",
        "ingestion_cleanup_b_post_repair_build_xml",
        "ingestion_cleanup_b_post_repair_verify_xml",
        "ingestion_cleanup_b_sections_from_repair_xml",
        "ingestion_cleanup_b_taxonomy_llm",
        "ingestion_cleanup_b_tax_module",
        "ingestion_cleanup_b_taxonomy_gold_backfill",
        "ingestion_cleanup_b_tx_metadata_offline",
        "ingestion_cleanup_b_tx_metadata_web_search",
    ),
    "ingestion_cleanup_c": (
        "ingestion_cleanup_c_build_xml",
        "ingestion_cleanup_c_verify_xml",
        "ingestion_cleanup_c_sections",
        "ingestion_cleanup_c_taxonomy_llm",
        "ingestion_cleanup_c_tax_module",
        "ingestion_cleanup_c_taxonomy_gold_backfill",
        "ingestion_cleanup_c_tx_metadata_offline",
        "ingestion_cleanup_c_tx_metadata_web_search",
    ),
    "ingestion_cleanup_d": (
        "ingestion_cleanup_d_sections",
        "ingestion_cleanup_d_taxonomy_llm",
        "ingestion_cleanup_d_tax_module",
        "ingestion_cleanup_d_taxonomy_gold_backfill",
        "ingestion_cleanup_d_tx_metadata_offline",
        "ingestion_cleanup_d_tx_metadata_web_search",
    ),
}


def normalize_managed_stage_name(stage_name: str | None) -> str | None:
    if not stage_name:
        return None
    tokens = [token for token in str(stage_name).split("_") if token]
    while tokens and tokens[0].isdigit():
        _ = tokens.pop(0)
    if not tokens:
        return None
    normalized = "_".join(tokens)
    if normalized.endswith("_asset"):
        normalized = normalized[: -len("_asset")]
    return normalized or None


def _stage_index(job_name: str, stage_name: str | None) -> int:
    stage_sequence = MANAGED_JOB_STAGE_SEQUENCE.get(job_name)
    normalized = normalize_managed_stage_name(stage_name)
    if stage_sequence is None or normalized not in stage_sequence:
        return -1
    return stage_sequence.index(normalized)


@dataclass(frozen=True)
class LogicalJobRun:
    logical_run_id: str
    job_name: str
    status: str
    current_stage: str | None
    completed_stages: list[str]
    agreement_uuids: list[str]
    resumed_existing: bool


def _is_sqlite_bind(bind: Any) -> bool:
    return str(getattr(getattr(bind, "dialect", None), "name", "") or "").lower() == "sqlite"


def _job_runs_table(schema: str, bind: Any | None = None) -> str:
    if bind is not None and _is_sqlite_bind(bind):
        return "pipeline_job_runs"
    return f"{schema}.pipeline_job_runs"


def _job_run_agreements_table(schema: str, bind: Any | None = None) -> str:
    if bind is not None and _is_sqlite_bind(bind):
        return "pipeline_job_run_agreements"
    return f"{schema}.pipeline_job_run_agreements"


def _job_runs_has_column(conn: Any, *, schema: str, column_name: str) -> bool:
    table_name = _job_runs_table(schema, conn)
    if _is_sqlite_bind(conn):
        rows = conn.execute(text(f"PRAGMA table_info({table_name})")).mappings().all()
        return any(str(row.get("name") or "") == column_name for row in rows)
    row = conn.execute(
        text(
            """
            SELECT 1
            FROM information_schema.columns
            WHERE table_schema = :schema
              AND table_name = :table_name
              AND column_name = :column_name
            LIMIT 1
            """
        ),
        {
            "schema": schema,
            "table_name": table_name.split(".")[-1],
            "column_name": column_name,
        },
    ).first()
    return row is not None


def _job_runs_completed_stages_expr(conn: Any, *, schema: str) -> str:
    if _job_runs_has_column(conn, schema=schema, column_name="completed_stages_json"):
        return "completed_stages_json"
    return "NULL AS completed_stages_json"


def _stage_sort_key(job_name: str, stage_name: str) -> tuple[int, str]:
    return (_stage_index(job_name, stage_name), stage_name)


def _infer_completed_stages_from_current_stage(job_name: str, current_stage: str | None) -> list[str]:
    normalized_stage = normalize_managed_stage_name(current_stage)
    stage_sequence = MANAGED_JOB_STAGE_SEQUENCE.get(job_name)
    if normalized_stage is None or stage_sequence is None or normalized_stage not in stage_sequence:
        return []
    stage_idx = stage_sequence.index(normalized_stage)
    return list(stage_sequence[: stage_idx + 1])


def _decode_completed_stages(
    *,
    job_name: str,
    raw_value: Any,
    current_stage: str | None,
) -> list[str]:
    if isinstance(raw_value, str) and raw_value.strip():
        try:
            parsed = json.loads(raw_value)
        except json.JSONDecodeError:
            parsed = None
        if isinstance(parsed, list):
            normalized = {
                stage_name
                for item in parsed
                for stage_name in [normalize_managed_stage_name(str(item))]
                if stage_name
            }
            return sorted(normalized, key=lambda stage_name: _stage_sort_key(job_name, stage_name))
    return _infer_completed_stages_from_current_stage(job_name, current_stage)


def _encode_completed_stages(job_name: str, completed_stages: set[str]) -> str:
    normalized: set[str] = set()
    for stage_name in completed_stages:
        normalized_stage = normalize_managed_stage_name(stage_name)
        if normalized_stage:
            normalized.add(normalized_stage)
    return json.dumps(sorted(normalized, key=lambda stage_name: _stage_sort_key(job_name, stage_name)))


def _highest_completed_stage(job_name: str, completed_stages: set[str]) -> str | None:
    if not completed_stages:
        return None
    return sorted(completed_stages, key=lambda stage_name: _stage_sort_key(job_name, stage_name))[-1]


def _hydrate_logical_run_row(job_name: str, row: dict[str, Any]) -> dict[str, Any]:
    hydrated = dict(row)
    current_stage_raw = hydrated.get("current_stage")
    current_stage = normalize_managed_stage_name(str(current_stage_raw) if current_stage_raw is not None else None)
    hydrated["current_stage"] = current_stage
    hydrated["completed_stages"] = _decode_completed_stages(
        job_name=job_name,
        raw_value=hydrated.get("completed_stages_json"),
        current_stage=current_stage,
    )
    return hydrated


def _pipeline_config_payload(pipeline_config: PipelineConfig) -> str | None:
    dump_fn = getattr(pipeline_config, "model_dump", None)
    if callable(dump_fn):
        return json.dumps(dump_fn(mode="json"), sort_keys=True)
    return None


def _current_dagster_run_id(context: AssetExecutionContext) -> str | None:
    run_id = getattr(context, "run_id", None)
    return str(run_id) if run_id else None


def _insert_agreement_scope(
    conn: Any,
    *,
    schema: str,
    logical_run_id: str,
    agreement_uuids: list[str],
) -> None:
    table_name = _job_run_agreements_table(schema, conn)
    if _is_sqlite_bind(conn):
        insert_sql = text(
            f"""
            INSERT OR IGNORE INTO {table_name} (
                logical_run_id,
                agreement_uuid,
                scope_position
            ) VALUES (
                :logical_run_id,
                :agreement_uuid,
                :scope_position
            )
            """
        )
    else:
        insert_sql = text(
            f"""
            INSERT INTO {table_name} (
                logical_run_id,
                agreement_uuid,
                scope_position
            ) VALUES (
                :logical_run_id,
                :agreement_uuid,
                :scope_position
            )
            ON DUPLICATE KEY UPDATE
                scope_position = VALUES(scope_position)
            """
        )

    rows = [
        {
            "logical_run_id": logical_run_id,
            "agreement_uuid": agreement_uuid,
            "scope_position": idx,
        }
        for idx, agreement_uuid in enumerate(agreement_uuids)
    ]
    for start in range(0, len(rows), _SCOPE_INSERT_CHUNK_SIZE):
        _ = conn.execute(insert_sql, rows[start : start + _SCOPE_INSERT_CHUNK_SIZE])


def assert_logical_job_run_tables_exist(conn: Any, *, schema: str) -> None:
    if not hasattr(conn, "execute"):
        return

    if _is_sqlite_bind(conn):
        expected_names = ("pipeline_job_runs", "pipeline_job_run_agreements")
        existing = set(
            conn.execute(
                text(
                    """
                    SELECT name
                    FROM sqlite_master
                    WHERE type = 'table'
                      AND name IN :table_names
                    """
                ).bindparams(bindparam("table_names", expanding=True)),
                {"table_names": list(expected_names)},
            ).scalars().all()
        )
        missing = [name for name in expected_names if name not in existing]
        if missing:
            missing_csv = ", ".join(missing)
            raise RuntimeError(
                f"Missing required table(s) in schema '{schema}': {missing_csv}. "
                + "Create these tables via migrations before running this asset."
            )
        return

    assert_tables_exist(
        conn,
        schema=schema,
        table_names=("pipeline_job_runs", "pipeline_job_run_agreements"),
    )


def fetch_active_logical_run(conn: Any, *, schema: str, job_name: str) -> dict[str, Any] | None:
    completed_stages_expr = _job_runs_completed_stages_expr(conn, schema=schema)
    row = conn.execute(
        text(
            f"""
            SELECT logical_run_id, job_name, status, current_stage, dagster_run_id, {completed_stages_expr}
            FROM {_job_runs_table(schema, conn)}
            WHERE job_name = :job_name
              AND status = :status
            ORDER BY started_at DESC, logical_run_id DESC
            LIMIT 1
            """
        ),
        {
            "job_name": job_name,
            "status": LOGICAL_RUN_STATUS_RUNNING,
        },
    ).mappings().first()
    if row is None:
        return None
    return _hydrate_logical_run_row(job_name, dict(row))


def _resumable_logical_runs(conn: Any, *, schema: str, job_name: str) -> list[dict[str, Any]]:
    """Unfinished logical runs for a job, the one furthest along first."""
    completed_stages_expr = _job_runs_completed_stages_expr(conn, schema=schema)
    rows = [
        _hydrate_logical_run_row(job_name, dict(row))
        for row in conn.execute(
        text(
            f"""
            SELECT logical_run_id, job_name, status, current_stage, started_at, updated_at, scope_size, dagster_run_id, {completed_stages_expr}
            FROM {_job_runs_table(schema, conn)}
            WHERE job_name = :job_name
              AND status IN :resumable_statuses
            """
        ).bindparams(bindparam("resumable_statuses", expanding=True)),
        {
            "job_name": job_name,
            "resumable_statuses": [LOGICAL_RUN_STATUS_RUNNING, LOGICAL_RUN_STATUS_FAILED],
        },
    ).mappings().all()
    ]
    rows.sort(
        key=lambda row: (
            max(
                [_stage_index(job_name, row.get("current_stage"))]
                + [_stage_index(job_name, stage_name) for stage_name in row.get("completed_stages", [])]
            ),
            str(row.get("started_at") or ""),
            str(row.get("logical_run_id") or ""),
        ),
        reverse=True,
    )
    return rows


def _fetch_running_run_for_dagster_run(
    conn: Any,
    *,
    schema: str,
    job_name: str,
    dagster_run_id: str | None,
) -> dict[str, Any] | None:
    if not dagster_run_id:
        return None
    completed_stages_expr = _job_runs_completed_stages_expr(conn, schema=schema)
    row = conn.execute(
        text(
            f"""
            SELECT logical_run_id, job_name, status, current_stage, started_at, updated_at, scope_size, dagster_run_id, {completed_stages_expr}
            FROM {_job_runs_table(schema, conn)}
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
    ).mappings().first()
    if row is None:
        return None
    return _hydrate_logical_run_row(job_name, dict(row))


def _dagster_root_run_id(context: AssetExecutionContext, dagster_run_id: str) -> str | None:
    instance = getattr(context, "instance", None)
    get_run_by_id = getattr(instance, "get_run_by_id", None)
    if not callable(get_run_by_id):
        return None
    run = get_run_by_id(dagster_run_id)
    if run is None:
        return None
    root_run_id = getattr(run, "root_run_id", None) or getattr(run, "run_id", None)
    return str(root_run_id) if root_run_id else None


# Dagster sets this tag only on "re-execute from failure" runs and drops it
# when a later re-execution copies the parent's tags. "Re-execute all" and
# selected-step re-executions get parent and root run ids too but are meant
# to redo the work. "From asset failure" runs are not recognized: their tag
# (dagster/is_asset_resume_retry) is inherited by later re-executions, so it
# cannot tell a resume from a re-execute-all.
_DAGSTER_RESUME_RETRY_TAG = "dagster/is_resume_retry"


def _is_resume_retry_dagster_run(context: AssetExecutionContext) -> bool:
    tags = getattr(getattr(context, "run", None), "tags", None)
    if not isinstance(tags, Mapping):
        return False
    return tags.get(_DAGSTER_RESUME_RETRY_TAG) == "true"


def _fetch_unfinished_run_for_reexecuted_dagster_run(
    context: AssetExecutionContext,
    conn: Any,
    *,
    schema: str,
    job_name: str,
) -> dict[str, Any] | None:
    """The unfinished logical run owned by an earlier run of this re-execution family.

    A "re-execute from failure" run is a new Dagster run whose
    parent_run_id/root_run_id point back at the run it retries. It skips steps
    that already succeeded, so it must continue that run's logical run rather
    than start a fresh one, even when the copied config says to start fresh.
    A row whose owner is another Dagster run that is still alive (a concurrent
    sibling retry) is left to that run.
    """
    if not _is_resume_retry_dagster_run(context):
        return None
    dagster_run = getattr(context, "run", None)
    parent_run_id = getattr(dagster_run, "parent_run_id", None)
    root_run_id = getattr(dagster_run, "root_run_id", None)
    if not parent_run_id and not root_run_id:
        return None
    family_run_ids = {str(run_id) for run_id in (parent_run_id, root_run_id) if run_id}
    completed_stages_expr = _job_runs_completed_stages_expr(conn, schema=schema)
    rows = conn.execute(
        text(
            f"""
            SELECT logical_run_id, job_name, status, current_stage, started_at, updated_at, scope_size, dagster_run_id, {completed_stages_expr}
            FROM {_job_runs_table(schema, conn)}
            WHERE job_name = :job_name
              AND status IN :resumable_statuses
            ORDER BY started_at DESC, logical_run_id DESC
            """
        ).bindparams(bindparam("resumable_statuses", expanding=True)),
        {
            "job_name": job_name,
            "resumable_statuses": [LOGICAL_RUN_STATUS_RUNNING, LOGICAL_RUN_STATUS_FAILED],
        },
    ).mappings().all()
    for row in rows:
        owner_run_id = row.get("dagster_run_id")
        if not owner_run_id:
            continue
        # A row last touched by a sibling re-execution (e.g. a second retry
        # launched from the original run) shares our root run, not our parent.
        if str(owner_run_id) not in family_run_ids and not (
            root_run_id and _dagster_root_run_id(context, str(owner_run_id)) == str(root_run_id)
        ):
            continue
        if str(owner_run_id) != _current_dagster_run_id(context) and _dagster_run_is_alive(context, owner_run_id) is True:
            continue
        return _hydrate_logical_run_row(job_name, dict(row))
    return None


def _owned_by_other_live_dagster_run(context: AssetExecutionContext, logical_run: dict[str, Any]) -> bool:
    owner_run_id = logical_run.get("dagster_run_id")
    current_run_id = _current_dagster_run_id(context)
    return bool(
        owner_run_id
        and current_run_id is not None
        and str(owner_run_id) != current_run_id
        and _dagster_run_is_alive(context, owner_run_id) is True
    )


# (Dagster run id, logical run id) pairs already warned about, so each step's
# several progress lookups don't repeat the same warning.
_warned_live_owner_pairs: set[tuple[str | None, str]] = set()


def _warn_owned_by_other_live_dagster_run(
    context: AssetExecutionContext,
    *,
    job_name: str,
    logical_run: dict[str, Any],
) -> None:
    log = getattr(context, "log", None)
    if log is None:
        return
    warned_pair = (_current_dagster_run_id(context), str(logical_run["logical_run_id"]))
    if warned_pair in _warned_live_owner_pairs:
        return
    _warned_live_owner_pairs.add(warned_pair)
    log.warning(
        "%s: logical run %s belongs to Dagster run %s, which is still running; "
        + "this run will not take it over or touch its progress. If that Dagster run is "
        + "actually dead, terminate it in the Dagster UI.",
        job_name,
        str(logical_run["logical_run_id"]),
        logical_run.get("dagster_run_id"),
    )


def _claim_logical_run_row(
    conn: Any,
    *,
    schema: str,
    logical_run: dict[str, Any],
    dagster_run_id: str,
) -> bool:
    """Point a logical run at a Dagster run and mark it RUNNING.

    The update only applies if the row still has the owner it was read with,
    so two runs claiming the same row at once cannot both win.
    """
    expected_owner = logical_run.get("dagster_run_id")
    params: dict[str, Any] = {
        "logical_run_id": str(logical_run["logical_run_id"]),
        "dagster_run_id": dagster_run_id,
        "running_status": LOGICAL_RUN_STATUS_RUNNING,
    }
    if expected_owner is None:
        owner_condition = "dagster_run_id IS NULL"
    else:
        owner_condition = "dagster_run_id = :expected_owner"
        params["expected_owner"] = str(expected_owner)
    result = conn.execute(
        text(
            f"""
            UPDATE {_job_runs_table(schema, conn)}
            SET dagster_run_id = :dagster_run_id,
                status = :running_status,
                updated_at = CURRENT_TIMESTAMP,
                finished_at = NULL
            WHERE logical_run_id = :logical_run_id
              AND {owner_condition}
            """
        ),
        params,
    )
    # SQLite and the mysqldb dialect (which sets CLIENT_FOUND_ROWS) both
    # report matched rows, so re-claiming our own row unchanged still counts.
    return result.rowcount == 1


def _claim_logical_run_for_context(
    context: AssetExecutionContext,
    conn: Any,
    *,
    schema: str,
    job_name: str,
) -> dict[str, Any] | None:
    """The logical run this Dagster run's steps should read and record progress on.

    In order: the RUNNING logical run this Dagster run already owns; for a
    "re-execute from failure" run, the unfinished logical run it retries (a
    retry often starts past the step that calls start_or_resume_logical_run,
    so whichever managed step comes first revives it); otherwise the newest
    RUNNING logical run, unless another Dagster run that is still alive owns
    it. The chosen row is pointed at this Dagster run and marked RUNNING.
    """
    current_run_id = _current_dagster_run_id(context)
    logical_run = _fetch_running_run_for_dagster_run(
        conn,
        schema=schema,
        job_name=job_name,
        dagster_run_id=current_run_id,
    )
    if logical_run is not None:
        return logical_run
    logical_run = _fetch_unfinished_run_for_reexecuted_dagster_run(
        context,
        conn,
        schema=schema,
        job_name=job_name,
    )
    if logical_run is None:
        logical_run = fetch_active_logical_run(conn, schema=schema, job_name=job_name)
        if logical_run is None:
            return None
        if _owned_by_other_live_dagster_run(context, logical_run):
            _warn_owned_by_other_live_dagster_run(context, job_name=job_name, logical_run=logical_run)
            return None
    if current_run_id is not None:
        if not _claim_logical_run_row(conn, schema=schema, logical_run=logical_run, dagster_run_id=current_run_id):
            # Another Dagster run claimed it between our read and our update.
            return None
        logical_run = {
            **logical_run,
            "dagster_run_id": current_run_id,
            "status": LOGICAL_RUN_STATUS_RUNNING,
        }
    return logical_run


def _load_logical_run_for_progress(
    conn: Any,
    *,
    schema: str,
    job_name: str,
    context: AssetExecutionContext | None,
) -> dict[str, Any] | None:
    if context is None:
        return fetch_active_logical_run(conn, schema=schema, job_name=job_name)
    return _claim_logical_run_for_context(context, conn, schema=schema, job_name=job_name)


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


def load_logical_run_scope(conn: Any, *, schema: str, logical_run_id: str) -> list[str]:
    return [
        str(row)
        for row in conn.execute(
            text(
                f"""
                SELECT agreement_uuid
                FROM {_job_run_agreements_table(schema, conn)}
                WHERE logical_run_id = :logical_run_id
                ORDER BY scope_position ASC, agreement_uuid ASC
                """
            ),
            {"logical_run_id": logical_run_id},
        ).scalars().all()
    ]


def fetch_agreement_uuids_in_unfinished_logical_runs(conn: Any, *, schema: str) -> set[str]:
    """Agreements in the scope of any managed job's RUNNING or FAILED logical run.

    Such a run can still resume, and may have a batch in flight for these agreements.
    """
    rows = conn.execute(
        text(
            f"""
            SELECT DISTINCT a.agreement_uuid
            FROM {_job_run_agreements_table(schema, conn)} a
            JOIN {_job_runs_table(schema, conn)} r
                ON r.logical_run_id = a.logical_run_id
            WHERE r.status IN :statuses
            """
        ).bindparams(bindparam("statuses", expanding=True)),
        {"statuses": [LOGICAL_RUN_STATUS_RUNNING, LOGICAL_RUN_STATUS_FAILED]},
    ).scalars().all()
    return {str(row) for row in rows}


def has_unfinished_logical_run(conn: Any, *, schema: str, job_name: str) -> bool:
    """Whether the job has a RUNNING or FAILED logical run, which resume mode continues."""
    row = conn.execute(
        text(
            f"""
            SELECT 1
            FROM {_job_runs_table(schema, conn)}
            WHERE job_name = :job_name
              AND status IN :statuses
            LIMIT 1
            """
        ).bindparams(bindparam("statuses", expanding=True)),
        {"job_name": job_name, "statuses": [LOGICAL_RUN_STATUS_RUNNING, LOGICAL_RUN_STATUS_FAILED]},
    ).first()
    return row is not None


def _abandon_active_runs(
    conn: Any,
    *,
    schema: str,
    job_name: str,
) -> None:
    _ = conn.execute(
        text(
            f"""
            UPDATE {_job_runs_table(schema, conn)}
            SET status = :abandoned_status,
                finished_at = CURRENT_TIMESTAMP,
                updated_at = CURRENT_TIMESTAMP
            WHERE job_name = :job_name
              AND status IN :unfinished_statuses
            """
        ).bindparams(bindparam("unfinished_statuses", expanding=True)),
        {
            "job_name": job_name,
            "unfinished_statuses": [LOGICAL_RUN_STATUS_RUNNING, LOGICAL_RUN_STATUS_FAILED],
            "abandoned_status": LOGICAL_RUN_STATUS_ABANDONED,
        },
    )


def _dagster_run_is_alive(context: AssetExecutionContext, dagster_run_id: Any) -> bool | None:
    """Whether a Dagster run is still executing.

    Returns True/False when the Dagster instance can answer, or None when
    liveness cannot be determined (no instance available, e.g. unit tests). A
    run the instance has no record of is treated as not alive.
    """
    if not dagster_run_id:
        return None
    instance = getattr(context, "instance", None)
    if instance is None:
        return None
    get_run_by_id = getattr(instance, "get_run_by_id", None)
    if not callable(get_run_by_id):
        return None
    run = get_run_by_id(str(dagster_run_id))
    if run is None:
        return False
    is_finished = getattr(run, "is_finished", None)
    if not isinstance(is_finished, bool):
        return None
    return not is_finished


def _reconcile_orphaned_running_runs(
    context: AssetExecutionContext,
    conn: Any,
    *,
    schema: str,
    job_name: str,
) -> None:
    """Demote RUNNING logical runs whose Dagster worker is dead to FAILED.

    A hard-killed run worker (crash, SIGKILL, machine sleep) never fires the
    step failure hook, so its logical row is left in RUNNING forever and
    masquerades as an active run. We consult the Dagster instance and, only on
    positive evidence that the backing run is gone or already terminal, demote
    the row to FAILED so it no longer looks active. FAILED runs stay resumable,
    so this preserves progress rather than discarding it. Unknown liveness (no
    instance available) is left untouched.
    """
    current_run_id = _current_dagster_run_id(context)
    running_rows = conn.execute(
        text(
            f"""
            SELECT logical_run_id, dagster_run_id
            FROM {_job_runs_table(schema, conn)}
            WHERE job_name = :job_name
              AND status = :running_status
            """
        ),
        {"job_name": job_name, "running_status": LOGICAL_RUN_STATUS_RUNNING},
    ).mappings().all()
    for row in running_rows:
        dagster_run_id = row.get("dagster_run_id")
        if current_run_id is not None and str(dagster_run_id) == str(current_run_id):
            continue
        if _dagster_run_is_alive(context, dagster_run_id) is not False:
            continue
        _ = conn.execute(
            text(
                f"""
                UPDATE {_job_runs_table(schema, conn)}
                SET status = :failed_status,
                    finished_at = CURRENT_TIMESTAMP,
                    updated_at = CURRENT_TIMESTAMP
                WHERE logical_run_id = :logical_run_id
                """
            ),
            {
                "logical_run_id": str(row["logical_run_id"]),
                "failed_status": LOGICAL_RUN_STATUS_FAILED,
            },
        )
        log = getattr(context, "log", None)
        if log is not None:
            log.warning(
                "%s: reconciled orphaned logical run %s to FAILED "
                + "(its Dagster run %s is no longer alive); it remains resumable.",
                job_name,
                str(row["logical_run_id"]),
                dagster_run_id,
            )


def _fetch_resumable_logical_run_for_context(
    context: AssetExecutionContext,
    conn: Any,
    *,
    schema: str,
    job_name: str,
    start_beside_live_runs: bool = False,
) -> dict[str, Any] | None:
    """The logical run a resuming Dagster run should continue.

    Prefers the logical run this Dagster run already owns, then (for a
    "re-execute from failure" run) the one it retries, then the unfinished
    run furthest along. If another Dagster run that is still alive owns an
    unfinished logical run of this job, this raises instead: taking that row
    over would leave the other run recording progress on a row it no longer
    owns, and starting a second logical run would strand the first one's
    scope and re-pay batches already submitted under its batch keys.
    With start_beside_live_runs, such rows are skipped instead (see
    start_or_resume_logical_run).
    """
    owned_run = _fetch_running_run_for_dagster_run(
        conn,
        schema=schema,
        job_name=job_name,
        dagster_run_id=_current_dagster_run_id(context),
    ) or _fetch_unfinished_run_for_reexecuted_dagster_run(context, conn, schema=schema, job_name=job_name)
    if owned_run is not None:
        return owned_run
    resumable_runs = _resumable_logical_runs(conn, schema=schema, job_name=job_name)
    resumable_runs_not_live: list[dict[str, Any]] = []
    for logical_run in resumable_runs:
        if not _owned_by_other_live_dagster_run(context, logical_run):
            resumable_runs_not_live.append(logical_run)
        elif start_beside_live_runs:
            _warn_owned_by_other_live_dagster_run(context, job_name=job_name, logical_run=logical_run)
        else:
            raise RuntimeError(
                f"{job_name}: unfinished logical run {logical_run['logical_run_id']} belongs to Dagster run "
                + f"{logical_run.get('dagster_run_id')}, which is still running. Wait for that run to finish; "
                + "if it is actually dead, terminate it in the Dagster UI and relaunch (this run will then "
                + "resume it), or relaunch with pipeline_config force_new_logical_run=true to abandon it."
            )
    return resumable_runs_not_live[0] if resumable_runs_not_live else None


def _log_resume_banner(
    context: AssetExecutionContext,
    *,
    job_name: str,
    existing_run: dict[str, Any],
    resumed_scope: list[str],
    continuing_reexecuted_run: bool = False,
) -> None:
    log = getattr(context, "log", None)
    if log is None:
        return
    previous_dagster_run_id = existing_run.get("dagster_run_id")
    current_dagster_run_id = _current_dagster_run_id(context)
    same_dagster_run = (
        bool(previous_dagster_run_id)
        and current_dagster_run_id is not None
        and str(previous_dagster_run_id) == str(current_dagster_run_id)
    )
    if same_dagster_run and existing_run.get("status") == LOGICAL_RUN_STATUS_RUNNING:
        # An earlier step of this same Dagster run already started or resumed
        # the logical run and pointed it at our run id. The liveness check
        # would see our own run as "alive" and warn about a concurrent run
        # that does not exist, so keep this to a one-line info message instead.
        log.info(
            "%s: logical run %s already started or resumed earlier in this Dagster run; "
            + "continuing with the same %d-agreement scope.",
            job_name,
            str(existing_run.get("logical_run_id")),
            len(resumed_scope),
        )
        return
    worker_alive = None if same_dagster_run else _dagster_run_is_alive(context, previous_dagster_run_id)
    if same_dagster_run:
        worker_note = "an earlier step of this same Dagster run left it in this state"
    elif worker_alive is True:
        worker_note = (
            "WARNING: the previous run's worker still appears to be RUNNING - "
            "you may have two concurrent runs of this job"
        )
    elif worker_alive is False:
        worker_note = "previous worker is no longer alive (recovering an interrupted run)"
    else:
        worker_note = "previous worker liveness unknown"
    completed_stages = list(existing_run.get("completed_stages", []))
    current_stage = existing_run.get("current_stage")
    if continuing_reexecuted_run:
        fresh_hint = (
            "  This Dagster run re-executes the run that owned it from failure, so force_new_logical_run "
            + "and resume_logical_runs=false do not apply; re-execute all steps or launch a new run to start fresh."
        )
    else:
        fresh_hint = (
            "  To start fresh instead, relaunch with pipeline_config "
            + "force_new_logical_run=true (or resume_logical_runs=false)."
        )
    log.warning(
        "%s: RESUMING existing logical run %s instead of starting fresh.\n"
        + "  prior status: %s (%s)\n"
        + "  started: %s | last update: %s\n"
        + "  completed stages (%d): %s\n"
        + "  resuming at: %s\n"
        + "  scope: %d agreements carried over from the original run "
        + "(newly selected agreements are ignored while resuming)\n"
        + "%s",
        job_name,
        str(existing_run.get("logical_run_id")),
        str(existing_run.get("status") or ""),
        worker_note,
        existing_run.get("started_at"),
        existing_run.get("updated_at"),
        len(completed_stages),
        ", ".join(completed_stages) if completed_stages else "(none)",
        current_stage if current_stage is not None else "(initial stage)",
        len(resumed_scope),
        fresh_hint,
    )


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
            "dagster_run_id": _current_dagster_run_id(context),
            "config_json": _pipeline_config_payload(pipeline_config),
            "scope_size": len(scope),
        }
        if _job_runs_has_column(conn, schema=schema, column_name="completed_stages_json"):
            insert_columns.insert(4, "completed_stages_json")
            insert_values.insert(4, ":completed_stages_json")
            params["completed_stages_json"] = json.dumps([])
        _ = conn.execute(
            text(
                f"""
                INSERT INTO {_job_runs_table(schema, conn)} (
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
                    FROM {_job_runs_table(schema, conn)}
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
                UPDATE {_job_runs_table(schema, conn)}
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
        if _job_runs_has_column(conn, schema=schema, column_name="completed_stages_json"):
            params["completed_stages_json"] = _encode_completed_stages(job_name, completed_stages)
            set_clauses.insert(1, "completed_stages_json = :completed_stages_json")
        if complete_run:
            params["completed_status"] = LOGICAL_RUN_STATUS_COMPLETED
        _ = conn.execute(
            text(
                f"""
                UPDATE {_job_runs_table(schema, conn)}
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
