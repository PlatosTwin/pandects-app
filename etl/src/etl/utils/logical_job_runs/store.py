"""Reads and writes of the pipeline_job_runs and pipeline_job_run_agreements tables."""
# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false, reportAny=false, reportDeprecated=false, reportExplicitAny=false, reportPrivateUsage=false

from __future__ import annotations

from typing import Any

from sqlalchemy import bindparam, text
from sqlalchemy.engine import Connection

from etl.utils.logical_job_runs.stages import (
    _decode_completed_stages,
    normalize_managed_stage_name,
    _stage_index,
)
from etl.utils.schema_guards import assert_tables_exist
from etl.utils.sql_dialect import is_sqlite, qualified_table


LOGICAL_RUN_STATUS_RUNNING = "RUNNING"
LOGICAL_RUN_STATUS_COMPLETED = "COMPLETED"
LOGICAL_RUN_STATUS_FAILED = "FAILED"
LOGICAL_RUN_STATUS_ABANDONED = "ABANDONED"
_SCOPE_INSERT_CHUNK_SIZE = 1000
_COMPLETED_STAGES_MIGRATION = "etl/sql/migrations/20260409_pipeline_job_run_completed_stages.sql"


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


def _insert_agreement_scope(
    conn: Any,
    *,
    schema: str,
    logical_run_id: str,
    agreement_uuids: list[str],
    start_position: int = 0,
) -> None:
    table_name = qualified_table(schema, "pipeline_job_run_agreements", conn)
    if is_sqlite(conn):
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
        for idx, agreement_uuid in enumerate(agreement_uuids, start=start_position)
    ]
    for start in range(0, len(rows), _SCOPE_INSERT_CHUNK_SIZE):
        _ = conn.execute(insert_sql, rows[start : start + _SCOPE_INSERT_CHUNK_SIZE])


def checkpoint_staging_scope(
    conn: Connection,
    *,
    schema: str,
    logical_run_id: str,
    dagster_run_id: str,
    new_uuids: list[str],
) -> None:
    """Save new filings in the caller's transaction and recount after duplicate removal."""
    scope = qualified_table(schema, "pipeline_job_run_agreements", conn)
    runs = qualified_table(schema, "pipeline_job_runs", conn)
    if new_uuids:
        # Deleting a duplicate can leave gaps in a resumed run's positions.
        position = conn.execute(
            text(f"SELECT COALESCE(MAX(scope_position), -1) + 1 FROM {scope} WHERE logical_run_id = :id"),
            {"id": logical_run_id},
        ).scalar_one()
        _insert_agreement_scope(
            conn,
            schema=schema,
            logical_run_id=logical_run_id,
            agreement_uuids=new_uuids,
            start_position=int(position),
        )
    result = conn.execute(
        text(
            f"""
            UPDATE {runs}
            SET scope_size = (SELECT COUNT(*) FROM {scope} WHERE logical_run_id = :id),
                updated_at = CURRENT_TIMESTAMP
            WHERE logical_run_id = :id AND job_name = 'regular_ingest'
              AND dagster_run_id = :owner AND status = :running
            """
        ),
        {"id": logical_run_id, "owner": dagster_run_id, "running": LOGICAL_RUN_STATUS_RUNNING},
    )
    if result.rowcount != 1:
        raise RuntimeError(f"Lost ownership of regular ingest run {logical_run_id} while staging.")


def assert_logical_job_run_tables_exist(conn: Any, *, schema: str) -> None:
    if not hasattr(conn, "execute"):
        return

    if is_sqlite(conn):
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
        columns = conn.execute(text("PRAGMA table_info(pipeline_job_runs)")).mappings().all()
        has_completed_stages = any(str(row.get("name") or "") == "completed_stages_json" for row in columns)
    else:
        assert_tables_exist(
            conn,
            schema=schema,
            table_names=("pipeline_job_runs", "pipeline_job_run_agreements"),
        )
        has_completed_stages = (
            conn.execute(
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
                    "table_name": "pipeline_job_runs",
                    "column_name": "completed_stages_json",
                },
            ).first()
            is not None
        )
    if not has_completed_stages:
        raise RuntimeError(
            f"{qualified_table(schema, 'pipeline_job_runs', conn)} has no completed_stages_json column. "
            + f"Apply {_COMPLETED_STAGES_MIGRATION} before running this asset."
        )


def fetch_active_logical_run(conn: Any, *, schema: str, job_name: str) -> dict[str, Any] | None:
    row = conn.execute(
        text(
            f"""
            SELECT logical_run_id, job_name, status, current_stage, dagster_run_id, completed_stages_json
            FROM {qualified_table(schema, "pipeline_job_runs", conn)}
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
    rows = [
        _hydrate_logical_run_row(job_name, dict(row))
        for row in conn.execute(
        text(
            f"""
            SELECT logical_run_id, job_name, status, current_stage, started_at, updated_at, scope_size, dagster_run_id, completed_stages_json
            FROM {qualified_table(schema, "pipeline_job_runs", conn)}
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
    row = conn.execute(
        text(
            f"""
            SELECT logical_run_id, job_name, status, current_stage, started_at, updated_at, scope_size, dagster_run_id, completed_stages_json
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
    ).mappings().first()
    if row is None:
        return None
    return _hydrate_logical_run_row(job_name, dict(row))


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
            UPDATE {qualified_table(schema, "pipeline_job_runs", conn)}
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


def load_logical_run_scope(conn: Any, *, schema: str, logical_run_id: str) -> list[str]:
    return [
        str(row)
        for row in conn.execute(
            text(
                f"""
                SELECT agreement_uuid
                FROM {qualified_table(schema, "pipeline_job_run_agreements", conn)}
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
            FROM {qualified_table(schema, "pipeline_job_run_agreements", conn)} a
            JOIN {qualified_table(schema, "pipeline_job_runs", conn)} r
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
            FROM {qualified_table(schema, "pipeline_job_runs", conn)}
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
            UPDATE {qualified_table(schema, "pipeline_job_runs", conn)}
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
