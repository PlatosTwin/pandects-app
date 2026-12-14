"""One runnable step per pipeline stage, each scoped to a list of agreement uuids.

`run_step` is the single entry point. For the uuids it is given it:

1. asks the stage's own queue SQL which of them the stage would take;
2. gives every other uuid a reason (`etl.agent.state`), so nothing is skipped silently;
3. on a real run, calls the same helper as the Dagster asset, one chunk at a time,
   and prints `PROGRESS <step> n/total` after each chunk;
4. asks the queue again and reports any uuid the stage still wants.

A step never widens its scope: the stage helpers are always called with an
explicit list. `queued_uuids` lists a stage's whole queue for the caller that
asks for the backlog on purpose.
"""
# pyright: reportAny=false, reportExplicitAny=false, reportPrivateUsage=false

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, cast

from dagster import AssetExecutionContext
from sqlalchemy import bindparam, text
from sqlalchemy.engine import Connection

from etl.agent.runtime import Runtime, WriterLockLost, run_with_lock_retry, writer_lock
from etl.agent.state import (
    AgreementState,
    chunked,
    fetch_states,
    not_in_pipeline_reason,
    page_gate_reason,
    pre_processing_reason,
    sections_reason,
    tagging_reason,
    verified_xml_reason,
    xml_build_reason,
    xml_verify_reason,
)
from etl.defs.resources import PipelineConfig, TaxonomyMode
from etl.utils.pipeline_state_sql import (
    canonical_fresh_sections_queue_sql,
    canonical_fresh_xml_build_queue_sql,
    canonical_fresh_xml_verify_queue_sql,
    canonical_pre_processing_queue_sql,
    canonical_tagging_queue_sql,
)

AGENT_JOB_NAME = "agent_cli"  # not a managed job: no logical-run state is read or written
ALL_ROWS = 10_000_000
STILL_QUEUED = "still in the stage's queue after the step ran; see the log"

EligibleFn = Callable[[Connection, str, "Sequence[str] | None"], list[str]]
RunFn = Callable[[Runtime, list[str]], list[str]]
ReasonFn = Callable[[AgreementState], str]
Printer = Callable[[str], None]


def _ctx(runtime: Runtime) -> AssetExecutionContext:
    return cast(AssetExecutionContext, cast(object, runtime.context))


def _canonical_queue(
    sql_for: Callable[..., str], limit_param: str
) -> EligibleFn:
    """Eligibility from a `canonical_*_queue_sql` function, scoped or whole-queue."""

    def eligible(conn: Connection, schema: str, uuids: Sequence[str] | None) -> list[str]:
        if uuids is None:
            rows = conn.execute(
                text(sql_for(schema)), {"last_uuid": "", limit_param: ALL_ROWS}
            ).scalars().all()
            return [str(u).lower() for u in rows]
        found: list[str] = []
        query = text(sql_for(schema, scoped=True)).bindparams(bindparam("auuids", expanding=True))
        for chunk in chunked(sorted(set(uuids))):
            rows = conn.execute(query, {"auuids": tuple(chunk), limit_param: ALL_ROWS}).scalars().all()
            found.extend(str(u).lower() for u in rows)
        return found

    return eligible


def _waits_for_verify(state: AgreementState) -> bool:
    """A built XML that only needs `xml_verify`: not yet verified and no tag changed since."""
    return (
        state.has_latest_xml
        and state.latest_xml_status is None
        and not state.latest_xml_ai_repair_attempted
        and not state.has_stale_body_tags
    )


def _xml_build_eligible(conn: Connection, schema: str, uuids: Sequence[str] | None) -> list[str]:
    """The XML build queue without the agreements whose XML is built and waits for verify.

    The Dagster queue keeps those because one Dagster run builds and verifies
    together. An agent runs the two as separate steps, so a second build would
    only add another unverified version.
    """
    queued = _canonical_queue(canonical_fresh_xml_build_queue_sql, "limit")(conn, schema, uuids)
    if not queued:
        return []
    states = fetch_states(conn, schema, queued)
    return [u for u in queued if not _waits_for_verify(states[u])]


def _reader_index_eligible(conn: Connection, schema: str, uuids: Sequence[str] | None) -> list[str]:
    from etl.defs.l_reader_index_asset import reader_index_queue_sql
    from etl.domain.reader_index import ENRICHER_VERSION

    if uuids is None:
        rows = conn.execute(
            text(reader_index_queue_sql(schema)),
            {"enricher_version": ENRICHER_VERSION, "last_uuid": "", "lim": ALL_ROWS},
        ).scalars().all()
        return [str(u).lower() for u in rows]
    found: list[str] = []
    query = text(reader_index_queue_sql(schema, scoped=True)).bindparams(bindparam("auuids", expanding=True))
    for chunk in chunked(sorted(set(uuids))):
        rows = conn.execute(
            query, {"enricher_version": ENRICHER_VERSION, "auuids": tuple(chunk), "lim": ALL_ROWS}
        ).scalars().all()
        found.extend(str(u).lower() for u in rows)
    return found


def _gold_backfill_eligible(conn: Connection, schema: str, uuids: Sequence[str] | None) -> list[str]:
    from etl.defs.h_taxonomy_asset import _select_agreement_batch

    def select(scoped: list[str] | None) -> list[str]:
        return _select_agreement_batch(
            conn,
            sections_table=f"{schema}.sections",
            xml_table=f"{schema}.xml",
            mode=TaxonomyMode.GOLD_BACKFILL,
            last_uuid="",
            agreement_batch_size=ALL_ROWS,
            section_title_regex=None,
            scoped_uuids=scoped,
        )

    if uuids is None:
        return select(None)
    found: list[str] = []
    for chunk in chunked(sorted(set(uuids))):
        found.extend(select(chunk))
    return found


def _run_pre_processing(runtime: Runtime, uuids: list[str]) -> list[str]:
    from etl.defs.b_pre_processing_asset import _run_pre_processing_from_scratch

    return _run_pre_processing_from_scratch(
        _ctx(runtime),
        db=runtime.db,
        pipeline_config=runtime.pipeline_config,
        classifier_model=runtime.classifier_model,
        review_model=runtime.review_model,
        target_agreement_uuids=uuids,
        log_prefix="agent pre_processing",
    )


def _run_tagging(runtime: Runtime, uuids: list[str]) -> list[str]:
    from etl.defs.c_tagging_asset import _run_tagging_for_agreements

    return _run_tagging_for_agreements(
        _ctx(runtime),
        db=runtime.db,
        tagging_model=runtime.tagging_model,
        pipeline_config=runtime.pipeline_config,
        target_agreement_uuids=uuids,
        log_prefix="agent tagging",
    )


def _run_xml_build(runtime: Runtime, uuids: list[str]) -> list[str]:
    from etl.defs.f_xml_asset import _run_xml_build_for_agreements

    return list(
        _run_xml_build_for_agreements(
            _ctx(runtime),
            db=runtime.db,
            pipeline_config=runtime.pipeline_config,
            target_agreement_uuids=uuids,
            log_prefix="agent xml_build",
        )
    )


def _run_xml_verify(runtime: Runtime, uuids: list[str]) -> list[str]:
    from etl.defs.f_xml_asset import _run_scoped_fresh_xml_verify

    return list(
        _run_scoped_fresh_xml_verify(
            _ctx(runtime),
            runtime.db,
            runtime.pipeline_config,
            target_scope=uuids,
            job_name=AGENT_JOB_NAME,
            stage_name="agent_xml_verify",
            log_prefix="agent xml_verify",
            empty_scope_message="agent xml_verify: empty scope.",
            no_eligible_message="agent xml_verify: no XML in scope waits for verification.",
            request_filename_prefix="agent_xml_verify",
        )
    )


def _run_sections(runtime: Runtime, uuids: list[str]) -> list[str]:
    from etl.defs.g_sections_asset import _run_sections_for_agreements

    return list(
        _run_sections_for_agreements(
            _ctx(runtime),
            runtime.db,
            runtime.pipeline_config,
            target_agreement_uuids=uuids,
            log_prefix="agent sections",
        )
    )


def _run_gold_backfill(runtime: Runtime, uuids: list[str]) -> list[str]:
    from etl.defs.h_taxonomy_asset import _apply_gold_backfill, _fetch_gold_rows

    schema = runtime.db.database
    with runtime.db.get_engine().begin() as conn:
        rows = _fetch_gold_rows(
            conn,
            sections_table=f"{schema}.sections",
            xml_table=f"{schema}.xml",
            agreement_uuids=uuids,
        )
        _, done = _apply_gold_backfill(_ctx(runtime), conn, db=runtime.db, gold_rows=rows)
    return list(done)


def _run_reader_index_step(runtime: Runtime, uuids: list[str]) -> list[str]:
    from etl.defs.l_reader_index_asset import _run_reader_index

    return list(
        _run_reader_index(
            _ctx(runtime),
            runtime.db,
            runtime.pipeline_config,
            log_prefix="agent reader_index",
            target_agreement_uuids=uuids,
        )
    )


def _pre_processing_outcome(state: AgreementState) -> str:
    if state.is_not_paginated:
        return "no pages written: held by the pagination gate (paginated = 0)"
    gate = page_gate_reason(state)
    return f"{state.page_count} pages" + (f"; {gate}" if gate else "")


def _xml_verify_outcome(state: AgreementState) -> str:
    if state.latest_xml_status == "invalid":
        return f"invalid: {state.latest_xml_reason_code}"
    return str(state.latest_xml_status)


@dataclass(frozen=True)
class StepSpec:
    name: str
    summary: str
    eligible: EligibleFn
    run: RunFn
    reason: ReasonFn
    chunk_size: Callable[[PipelineConfig], int]
    # False for a step whose queue does not empty when the step succeeds.
    queue_drains: bool = True
    # What the step left behind for one agreement, read after the run.
    outcome: ReasonFn | None = None
    # Why an agreement is still in the queue after the run, when the step can say more.
    still_queued: ReasonFn | None = None


STEPS: dict[str, StepSpec] = {
    spec.name: spec
    for spec in (
        StepSpec(
            name="pre_processing",
            summary="Fetch each filing, split it into pages, classify page types (CRF + TypeSafe).",
            eligible=_canonical_queue(canonical_pre_processing_queue_sql, "batch_size"),
            run=_run_pre_processing,
            reason=pre_processing_reason,
            chunk_size=lambda c: c.pre_processing_agreement_batch_size,
            outcome=_pre_processing_outcome,
        ),
        StepSpec(
            name="tagging",
            summary="NER-tag the untagged body pages.",
            eligible=_canonical_queue(canonical_tagging_queue_sql, "batch_size"),
            run=_run_tagging,
            reason=tagging_reason,
            chunk_size=lambda c: min(c.tagging_agreement_batch_size, 25),
        ),
        StepSpec(
            name="xml_build",
            summary="Build agreement XML from the tagged pages.",
            eligible=_xml_build_eligible,
            run=_run_xml_build,
            reason=xml_build_reason,
            chunk_size=lambda c: max(c.xml_agreement_batch_size, 50),
            outcome=lambda s: f"XML version {s.latest_xml_version} built; run xml_verify next",
            still_queued=lambda s: (
                "no XML was built; see the log"
                if not s.has_latest_xml
                else "the XML was not rebuilt; see the log"
            ),
        ),
        StepSpec(
            name="xml_verify",
            summary="Verify built XML with the hard rules (no model call).",
            eligible=_canonical_queue(canonical_fresh_xml_verify_queue_sql, "lim"),
            run=_run_xml_verify,
            reason=xml_verify_reason,
            chunk_size=lambda c: max(c.xml_agreement_batch_size, 50),
            outcome=_xml_verify_outcome,
        ),
        StepSpec(
            name="sections",
            summary="Cut verified XML into sections and refresh the section search rows.",
            eligible=_canonical_queue(canonical_fresh_sections_queue_sql, "lim"),
            run=_run_sections,
            reason=sections_reason,
            chunk_size=lambda c: max(c.xml_agreement_batch_size, 50),
            outcome=lambda s: f"{s.latest_section_count} sections",
            still_queued=lambda s: (
                "the verified XML gave no sections; see the log"
                if s.latest_xml_status == "verified" and s.latest_section_count == 0
                else STILL_QUEUED
            ),
        ),
        StepSpec(
            name="taxonomy_gold_backfill",
            summary="Copy section gold labels into the XML (standardId) and the section search rows.",
            eligible=_gold_backfill_eligible,
            run=_run_gold_backfill,
            reason=lambda s: (
                "no section of the latest verified XML has a gold taxonomy label"
                if s.latest_xml_status == "verified"
                else verified_xml_reason(s)
            ),
            chunk_size=lambda _c: 20,
            queue_drains=False,
        ),
        StepSpec(
            name="reader_index",
            summary="Build the reader index (outline, defined terms, cross-references).",
            eligible=_reader_index_eligible,
            run=_run_reader_index_step,
            reason=lambda s: (
                "reader index is current for the latest verified XML"
                if s.latest_xml_status == "verified"
                else verified_xml_reason(s)
            ),
            chunk_size=lambda c: max(c.xml_agreement_batch_size, 50),
        ),
    )
}


@dataclass
class StepResult:
    """Machine-readable result of one step. Every requested uuid lands in exactly one of
    `done`, `skipped`, `failed` or, on a dry run, `would_run`.

    For a stage with a queue, `done` means the agreement left that queue. An
    agreement the stage still wants after the run is in `failed`.
    """

    step: str
    dry_run: bool
    requested: int
    would_run: list[str] = field(default_factory=list)
    done: list[str] = field(default_factory=list)
    skipped: dict[str, str] = field(default_factory=dict)
    failed: dict[str, str] = field(default_factory=dict)
    # What the step left behind, for the steps that report it (for example the XML status).
    outcomes: dict[str, str] = field(default_factory=dict)
    # Set when the step stopped before it reached every chunk.
    aborted: str | None = None
    started_at: str = ""
    finished_at: str = ""

    @property
    def ok(self) -> bool:
        return not self.failed

    def counts(self) -> dict[str, int]:
        return {
            "requested": self.requested,
            "would_run": len(self.would_run),
            "done": len(self.done),
            "skipped": len(self.skipped),
            "failed": len(self.failed),
        }

    def to_json(self) -> dict[str, Any]:
        return {
            "step": self.step,
            "dry_run": self.dry_run,
            "ok": self.ok,
            "counts": self.counts(),
            "would_run": self.would_run,
            "done": self.done,
            "skipped": self.skipped,
            "failed": self.failed,
            "outcomes": self.outcomes,
            "aborted": self.aborted,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
        }


def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def queued_uuids(runtime: Runtime, step: str) -> list[str]:
    """Every agreement the stage's queue holds. Only for a caller that asks for the backlog."""
    spec = STEPS[step]
    with runtime.db.get_engine().connect() as conn:
        return sorted(spec.eligible(conn, runtime.db.database, None))


def normalize_uuids(agreement_uuids: Sequence[str]) -> list[str]:
    """Lowercase, trimmed, unique and sorted. The database compares uuids without case."""
    return sorted({u.strip().lower() for u in agreement_uuids if u.strip()})


def plan_step(runtime: Runtime, spec: StepSpec, agreement_uuids: Sequence[str]) -> tuple[list[str], dict[str, str]]:
    """Split the uuids into those the stage would take and those it would not, with reasons."""
    uuids = normalize_uuids(agreement_uuids)
    schema = runtime.db.database
    with runtime.db.get_engine().connect() as conn:
        eligible = set(spec.eligible(conn, schema, uuids)) if uuids else set()
        rest = [u for u in uuids if u not in eligible]
        states = fetch_states(conn, schema, rest) if rest else {}
    skipped = {u: not_in_pipeline_reason(states[u]) or spec.reason(states[u]) for u in rest}
    return sorted(eligible), skipped


def run_step(
    runtime: Runtime,
    step: str,
    agreement_uuids: Sequence[str],
    *,
    dry_run: bool,
    chunk_size: int | None = None,
    wait_lock_seconds: int = 0,
    emit: Printer = print,
) -> StepResult:
    spec = STEPS[step]
    agreement_uuids = normalize_uuids(agreement_uuids)
    result = StepResult(step=step, dry_run=dry_run, requested=len(agreement_uuids), started_at=_now())
    eligible, result.skipped = plan_step(runtime, spec, agreement_uuids)
    total = len(eligible)
    if dry_run:
        result.would_run = eligible
        emit(f"PROGRESS {step} 0/{total} dry_run=1 skipped={len(result.skipped)}")
        result.finished_at = _now()
        return result
    if not eligible:
        emit(f"PROGRESS {step} 0/0 skipped={len(result.skipped)}")
        result.finished_at = _now()
        return result

    size = max(1, chunk_size or spec.chunk_size(runtime.pipeline_config))
    log = runtime.context.log
    processed = 0
    with writer_lock(runtime.db, holder=f"step {step}", wait_seconds=wait_lock_seconds) as lock:
        # Plan again under the lock: another step may have moved agreements while this one waited.
        eligible, result.skipped = plan_step(runtime, spec, agreement_uuids)
        total = len(eligible)
        emit(f"PROGRESS {step} 0/{total}")
        chunks = list(chunked(eligible, size))
        for index, chunk in enumerate(chunks):
            try:
                lock.ensure_held()
            except WriterLockLost as exc:
                log.error("step %s stopped: %s", step, exc)
                result.aborted = str(exc)
                not_run = [u for later in chunks[index:] for u in later]
                result.failed.update({u: f"not run: {exc}" for u in not_run})
                break
            try:
                done = run_with_lock_retry(
                    lambda chunk=chunk: spec.run(runtime, chunk), log=log, what=f"step {step}"
                )
            except Exception as exc:  # noqa: BLE001 - one bad chunk must not hide the rest
                log.exception("step %s: chunk of %s failed", step, len(chunk))
                message = f"{type(exc).__name__}: {exc}"[:500]
                result.failed.update({u: message for u in chunk})
            else:
                try:
                    result.failed.update(_settle_chunk(runtime, spec, chunk, set(done), result))
                except Exception as exc:  # noqa: BLE001 - the chunk's work is committed; keep the record
                    log.exception("step %s: could not check the result of a chunk of %s", step, len(chunk))
                    message = (
                        "the step ran but its result could not be checked "
                        + f"({type(exc).__name__}: {exc}); run `status` on this agreement"
                    )[:500]
                    settled = set(result.done)
                    result.failed.update({u: message for u in chunk if u not in settled})
            processed += len(chunk)
            emit(f"PROGRESS {step} {processed}/{total} done={len(result.done)} failed={len(result.failed)}")
    result.finished_at = _now()
    return result


def _settle_chunk(
    runtime: Runtime, spec: StepSpec, chunk: list[str], returned: set[str], result: StepResult
) -> dict[str, str]:
    """Record which agreements of a finished chunk are done; return the ones that are not."""
    schema = runtime.db.database
    with runtime.db.get_engine().connect() as conn:
        if spec.queue_drains:
            still = set(spec.eligible(conn, schema, chunk))
            done = [u for u in chunk if u not in still]
            failed = {u: STILL_QUEUED for u in chunk if u in still}
            if spec.still_queued is not None and failed:
                states = fetch_states(conn, schema, sorted(failed))
                failed = {u: spec.still_queued(states[u]) for u in failed}
        else:
            done = [u for u in chunk if u in returned]
            failed = {u: "the step returned without processing this agreement; see the log" for u in chunk if u not in returned}
        if spec.outcome is not None and done:
            states = fetch_states(conn, schema, done)
            result.outcomes.update({u: spec.outcome(states[u]) for u in done})
    result.done.extend(done)
    return failed
