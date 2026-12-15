"""Which Dagster run owns a logical run, and when another run may take it over."""
# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false, reportAny=false, reportDeprecated=false, reportExplicitAny=false, reportPrivateUsage=false

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from dagster import AssetExecutionContext
from sqlalchemy import bindparam, text

from etl.utils.logical_job_runs.store import (
    _claim_logical_run_row,
    fetch_active_logical_run,
    _fetch_running_run_for_dagster_run,
    _hydrate_logical_run_row,
    LOGICAL_RUN_STATUS_FAILED,
    LOGICAL_RUN_STATUS_RUNNING,
    _resumable_logical_runs,
)
from etl.utils.sql_dialect import qualified_table


def _current_dagster_run_id(context: AssetExecutionContext) -> str | None:
    run_id = getattr(context, "run_id", None)
    return str(run_id) if run_id else None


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
    rows = conn.execute(
        text(
            f"""
            SELECT logical_run_id, job_name, status, current_stage, started_at, updated_at, scope_size, dagster_run_id, completed_stages_json
            FROM {qualified_table(schema, "pipeline_job_runs", conn)}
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
            FROM {qualified_table(schema, "pipeline_job_runs", conn)}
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
                UPDATE {qualified_table(schema, "pipeline_job_runs", conn)}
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
