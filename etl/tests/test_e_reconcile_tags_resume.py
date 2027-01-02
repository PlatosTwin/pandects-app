"""Reconcile merges stored AI-repair output on resume, once, and only for the run's scope."""
# pyright: reportAny=false, reportPrivateUsage=false

from __future__ import annotations

import json
import sqlite3
import unittest
from collections.abc import Callable
from types import SimpleNamespace
from typing import cast
from unittest.mock import patch

from dagster import AssetExecutionContext
from sqlalchemy import create_engine, event, text
from sqlalchemy.engine import Engine
from sqlalchemy.pool import StaticPool

from etl.defs.d_ai_repair_asset import (
    apply_source_text_bypasses_for_agreements,
    ingestion_cleanup_a_ai_repair_poll_asset,
    ingestion_cleanup_b_ai_repair_poll_asset,
    regular_ingest_ai_repair_poll_asset,
)
from etl.defs.d_ai_repair_candidates import AI_REPAIR_SOURCE_VERDICT_XML_REASON_CODES
from etl.defs.e_reconcile_tags import (
    ingestion_cleanup_a_reconcile_tags,
    ingestion_cleanup_b_reconcile_tags,
    reconcile_tags,
    regular_ingest_reconcile_tags,
)
from etl.defs.resources import DBResource, PipelineConfig
from etl.utils.logical_job_runs import (
    LOGICAL_RUN_STATUS_RUNNING,
    MANAGED_JOB_STAGE_SEQUENCE,
    mark_logical_run_stage_completed,
)

_DAGSTER_RUN_ID = "dagster-run-resume"
_LOGICAL_RUN_ID = "logical-run-1"
_XML_BUILT_AT = "2026-12-01 00:00:00"
_TAGS_BEFORE = "2026-11-30 00:00:00"
# Stands in for MariaDB's ON UPDATE CURRENT_TIMESTAMP on tagged_outputs.updated_date.
_TAGS_CHANGED_AT = "2026-12-14 12:00:00"
_REASON_CODE = AI_REPAIR_SOURCE_VERDICT_XML_REASON_CODES[0]

# Agreements in the logical run's scope.
REPAIRED = "agr-repaired"  # latest XML v2 invalid, two completed full-page requests and a source verdict
BYPASS = "agr-bypass"  # latest XML v3 invalid, only a source verdict that allows a bypass
VERIFIED = "agr-verified"  # latest XML already verified: stored output must not touch it
STALE = "agr-stale"  # tags already newer than its latest XML: a rebuild is pending
# Body tags exactly as old as its latest XML, and a newer non-body page: no rebuild is pending.
EDGE = "agr-edge"
REQUEUED = "agr-requeued"  # its source request was sent again and that retry failed to parse
# Not in scope.
OUTSIDE = "agr-outside"

SCOPE = [BYPASS, EDGE, REPAIRED, REQUEUED, STALE, VERIFIED]

FULL_P1 = "page-r1::full::2"
FULL_P2 = "page-r2::full::2"
SOURCE_REPAIRED = f"{REPAIRED}::source::2"
SOURCE_BYPASS = f"{BYPASS}::source::3"
SOURCE_STALE = f"{STALE}::source::4"
SOURCE_EDGE = f"{EDGE}::source::1"
SELECTED = {FULL_P1, FULL_P2, SOURCE_REPAIRED, SOURCE_BYPASS, SOURCE_STALE, SOURCE_EDGE}
# What a poll hands over in a normal run. Enqueue skips agreements with stale tags,
# so the stale agreement's verdict can only come from the stored rows.
POLL_OUTPUT = sorted(SELECTED - {SOURCE_STALE})

NOT_SELECTED = {
    "page-r1::full::1": "built for an older XML version",
    "page-r3::full::2": "request failed although an output row exists",
    "page-r1::excerpt::2": "excerpt mode",
    "page-v1::full::5": "latest XML already verified",
    "page-o1::full::1": "agreement outside the run's scope",
    f"{BYPASS}::source::2": "source verdict for an older XML version",
    f"{VERIFIED}::source::5": "source verdict for an XML that is already verified",
    f"{OUTSIDE}::source::1": "source verdict outside the run's scope",
    f"{REQUEUED}::source::1": "source request retried and not completed; its verdict row is from an earlier attempt",
}

_JOBS: tuple[tuple[str, object, object], ...] = (
    ("regular_ingest", regular_ingest_ai_repair_poll_asset, regular_ingest_reconcile_tags),
    ("ingestion_cleanup_a", ingestion_cleanup_a_ai_repair_poll_asset, ingestion_cleanup_a_reconcile_tags),
    ("ingestion_cleanup_b", ingestion_cleanup_b_ai_repair_poll_asset, ingestion_cleanup_b_reconcile_tags),
)


def _substring_index(value: str | None, delimiter: str, count: int) -> str | None:
    if value is None:
        return None
    parts = value.split(delimiter)
    if count >= 0:
        return delimiter.join(parts[:count])
    return delimiter.join(parts[count:])


def _mariadb_to_sqlite(
    _conn: object,
    _cursor: object,
    statement: str,
    parameters: object,
    _context: object,
    _executemany: bool,
) -> tuple[str, object]:
    return statement.replace("<=>", " IS "), parameters


def _register_functions(dbapi_connection: sqlite3.Connection, _record: object) -> None:
    dbapi_connection.create_function("SUBSTRING_INDEX", 3, _substring_index)


def _engine() -> Engine:
    engine = create_engine("sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool)
    event.listen(engine, "connect", _register_functions)
    event.listen(engine, "before_cursor_execute", _mariadb_to_sqlite, retval=True)
    with engine.begin() as conn:
        for statement in (
            "ATTACH DATABASE ':memory:' AS pdx",
            """CREATE TABLE pipeline_job_runs (
                logical_run_id TEXT PRIMARY KEY, job_name TEXT NOT NULL, status TEXT NOT NULL,
                current_stage TEXT NULL, completed_stages_json TEXT NULL, dagster_run_id TEXT NULL,
                config_json TEXT NULL, scope_size INTEGER NOT NULL,
                started_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP, finished_at TEXT NULL)""",
            """CREATE TABLE pipeline_job_run_agreements (
                logical_run_id TEXT NOT NULL, agreement_uuid TEXT NOT NULL, scope_position INTEGER NOT NULL,
                PRIMARY KEY (logical_run_id, agreement_uuid))""",
            """CREATE TABLE pdx.pages (
                page_uuid TEXT PRIMARY KEY, agreement_uuid TEXT, gold_label TEXT, source_page_type TEXT,
                processed_page_content TEXT)""",
            """CREATE TABLE pdx.xml (
                agreement_uuid TEXT, version INTEGER, latest INTEGER, status TEXT, status_source TEXT,
                status_reason_code TEXT, status_reason_detail TEXT, created_date TEXT,
                ai_repair_attempted INTEGER, PRIMARY KEY (agreement_uuid, version))""",
            """CREATE TABLE pdx.xml_status_reasons (
                id INTEGER PRIMARY KEY, agreement_uuid TEXT, xml_version INTEGER, reason_code TEXT,
                reason_detail TEXT, page_uuid TEXT)""",
            """CREATE TABLE pdx.tagged_outputs (
                page_uuid TEXT PRIMARY KEY, tagged_text TEXT, tagged_text_corrected TEXT,
                tagged_text_gold TEXT, updated_date TEXT)""",
            """CREATE TRIGGER pdx.tagged_outputs_on_update
                AFTER UPDATE OF tagged_text_corrected ON tagged_outputs
                WHEN OLD.tagged_text_corrected IS NOT NEW.tagged_text_corrected
                BEGIN
                    UPDATE tagged_outputs SET updated_date = '2026-12-14 12:00:00'
                    WHERE page_uuid = NEW.page_uuid;
                END""",
            """CREATE TABLE pdx.ai_repair_batches (
                batch_id TEXT PRIMARY KEY, status TEXT, created_at TEXT, output_file_id TEXT,
                error_file_id TEXT, request_total INTEGER, request_failed INTEGER)""",
            """CREATE TABLE pdx.ai_repair_requests (
                request_id TEXT PRIMARY KEY, batch_id TEXT, page_uuid TEXT, mode TEXT, status TEXT)""",
            """CREATE TABLE pdx.ai_repair_full_pages (
                request_id TEXT PRIMARY KEY, page_uuid TEXT, tagged_text TEXT, batch_id TEXT)""",
            """CREATE TABLE pdx.ai_repair_source_verdicts (
                request_id TEXT PRIMARY KEY, agreement_uuid TEXT, xml_version INTEGER, verdict TEXT,
                source_text_is_correct INTEGER, flagged_pages_are_causal INTEGER,
                saw_full_problem_text INTEGER, confidence REAL, problem_summary TEXT,
                target_page_uuids_json TEXT, created_at TEXT)""",
        ):
            _ = conn.execute(text(statement))
    return engine


def _insert(conn: object, table: str, row: dict[str, object]) -> None:
    columns = ", ".join(row)
    values = ", ".join(f":{column}" for column in row)
    _ = getattr(conn, "execute")(text(f"INSERT INTO {table} ({columns}) VALUES ({values})"), row)


def _seed(engine: Engine) -> None:
    """One logical run whose AI-repair output is stored but not merged yet."""
    with engine.begin() as conn:
        pages = (
            ("page-r1", REPAIRED, "body", _TAGS_BEFORE),
            ("page-r2", REPAIRED, "body", _TAGS_BEFORE),
            ("page-r3", REPAIRED, "body", _TAGS_BEFORE),
            ("page-b1", BYPASS, "body", _TAGS_BEFORE),
            ("page-v1", VERIFIED, "body", _TAGS_BEFORE),
            ("page-s1", STALE, "body", _TAGS_CHANGED_AT),
            ("page-e1", EDGE, "body", _XML_BUILT_AT),
            ("page-e2", EDGE, "sig", _TAGS_CHANGED_AT),
            ("page-q1", REQUEUED, "body", _TAGS_BEFORE),
            ("page-o1", OUTSIDE, "body", _TAGS_BEFORE),
        )
        for page_uuid, agreement_uuid, page_type, tags_updated_at in pages:
            _insert(conn, "pdx.pages", {
                "page_uuid": page_uuid, "agreement_uuid": agreement_uuid, "gold_label": None,
                "source_page_type": page_type, "processed_page_content": f"text of {page_uuid}",
            })
            _insert(conn, "pdx.tagged_outputs", {
                "page_uuid": page_uuid, "tagged_text": f"tags of {page_uuid}", "tagged_text_corrected": None,
                "tagged_text_gold": None,
                "updated_date": tags_updated_at,
            })
        xml_rows = (
            (REPAIRED, 1, 0, "invalid"),
            (REPAIRED, 2, 1, "invalid"),
            (BYPASS, 2, 0, "invalid"),
            (BYPASS, 3, 1, "invalid"),
            (VERIFIED, 5, 1, "verified"),
            (STALE, 4, 1, "invalid"),
            (EDGE, 1, 1, "invalid"),
            (REQUEUED, 1, 1, "invalid"),
            (OUTSIDE, 1, 1, "invalid"),
        )
        for agreement_uuid, version, latest, status in xml_rows:
            _insert(conn, "pdx.xml", {
                "agreement_uuid": agreement_uuid, "version": version, "latest": latest, "status": status,
                "status_source": "asset", "status_reason_code": None, "status_reason_detail": None,
                "created_date": _XML_BUILT_AT, "ai_repair_attempted": 1,
            })
        for agreement_uuid, version, page_uuid in (
            (REPAIRED, 2, "page-r1"),
            (BYPASS, 3, "page-b1"),
            (STALE, 4, "page-s1"),
            (EDGE, 1, "page-e1"),
            (REQUEUED, 1, "page-q1"),
            (OUTSIDE, 1, "page-o1"),
        ):
            _insert(conn, "pdx.xml_status_reasons", {
                "agreement_uuid": agreement_uuid, "xml_version": version, "reason_code": _REASON_CODE,
                "reason_detail": "numbering", "page_uuid": page_uuid,
            })
        _insert(conn, "pdx.ai_repair_batches", {
            "batch_id": "batch-good", "status": "completed", "created_at": _XML_BUILT_AT,
            "output_file_id": "file-out", "error_file_id": None, "request_total": 9, "request_failed": 0,
        })
        _insert(conn, "pdx.ai_repair_batches", {
            "batch_id": "batch-expired", "status": "expired", "created_at": _XML_BUILT_AT,
            "output_file_id": None, "error_file_id": None, "request_total": 1, "request_failed": 1,
        })
        requests = (
            (FULL_P1, "page-r1", "full", "completed", "batch-good"),
            (FULL_P2, "page-r2", "full", "completed", "batch-good"),
            ("page-r1::full::1", "page-r1", "full", "completed", "batch-good"),
            ("page-r3::full::2", "page-r3", "full", "failed", "batch-expired"),
            ("page-r1::excerpt::2", "page-r1", "excerpt", "completed", "batch-good"),
            ("page-v1::full::5", "page-v1", "full", "completed", "batch-good"),
            ("page-o1::full::1", "page-o1", "full", "completed", "batch-good"),
            (SOURCE_REPAIRED, "page-r1", "source", "completed", "batch-good"),
            (SOURCE_BYPASS, "page-b1", "source", "completed", "batch-good"),
            (f"{BYPASS}::source::2", "page-b1", "source", "completed", "batch-good"),
            (f"{VERIFIED}::source::5", "page-v1", "source", "completed", "batch-good"),
            (SOURCE_STALE, "page-s1", "source", "completed", "batch-good"),
            (SOURCE_EDGE, "page-e1", "source", "completed", "batch-good"),
            (f"{REQUEUED}::source::1", "page-q1", "source", "parse_error", "batch-good"),
            (f"{OUTSIDE}::source::1", "page-o1", "source", "completed", "batch-good"),
        )
        for request_id, page_uuid, mode, status, batch_id in requests:
            _insert(conn, "pdx.ai_repair_requests", {
                "request_id": request_id, "batch_id": batch_id, "page_uuid": page_uuid, "mode": mode,
                "status": status,
            })
            if mode == "full":
                _insert(conn, "pdx.ai_repair_full_pages", {
                    "request_id": request_id, "page_uuid": page_uuid,
                    "tagged_text": f"repaired tags from {request_id}", "batch_id": batch_id,
                })
            if mode == "source":
                agreement_uuid, _mode, version = request_id.split("::")
                _insert(conn, "pdx.ai_repair_source_verdicts", {
                    "request_id": request_id, "agreement_uuid": agreement_uuid, "xml_version": int(version),
                    "verdict": "source_text_hard_rule_exception", "source_text_is_correct": 1,
                    "flagged_pages_are_causal": 1, "saw_full_problem_text": 1, "confidence": 0.99,
                    "problem_summary": "the filing itself skips a number",
                    "target_page_uuids_json": json.dumps([page_uuid]), "created_at": _XML_BUILT_AT,
                })


def _start_logical_run(engine: Engine, job_name: str) -> None:
    with engine.begin() as conn:
        _insert(conn, "pipeline_job_runs", {
            "logical_run_id": _LOGICAL_RUN_ID, "job_name": job_name, "status": LOGICAL_RUN_STATUS_RUNNING,
            "current_stage": None, "completed_stages_json": "[]", "dagster_run_id": _DAGSTER_RUN_ID,
            "config_json": None, "scope_size": len(SCOPE),
        })
        for position, agreement_uuid in enumerate(SCOPE):
            _insert(conn, "pipeline_job_run_agreements", {
                "logical_run_id": _LOGICAL_RUN_ID, "agreement_uuid": agreement_uuid, "scope_position": position,
            })


class _Log:
    def __init__(self) -> None:
        self.lines: list[str] = []

    def info(self, message: str, *args: object, **_kwargs: object) -> None:
        self.lines.append(message % args if args else message)

    warning = info
    error = info


class _Harness:
    def __init__(self, job_name: str | None = None) -> None:
        self.engine = _engine()
        _seed(self.engine)
        self.db = cast(DBResource, cast(object, SimpleNamespace(database="pdx", get_engine=lambda: self.engine)))
        self.log = _Log()
        self.context = cast(
            AssetExecutionContext,
            cast(object, SimpleNamespace(log=self.log, run_id=_DAGSTER_RUN_ID)),
        )
        self.job_name = job_name
        if job_name is not None:
            _start_logical_run(self.engine, job_name)

    def complete_stages_through(self, last_stage: str) -> None:
        assert self.job_name is not None
        stages = MANAGED_JOB_STAGE_SEQUENCE[self.job_name]
        for stage_name in stages[: stages.index(last_stage) + 1]:
            mark_logical_run_stage_completed(
                db=self.db, job_name=self.job_name, stage_name=stage_name, context=self.context
            )

    def completed_stages(self) -> list[str]:
        with self.engine.begin() as conn:
            raw = conn.execute(
                text("SELECT completed_stages_json FROM pipeline_job_runs WHERE logical_run_id = :lid"),
                {"lid": _LOGICAL_RUN_ID},
            ).scalar_one()
        return cast(list[str], json.loads(str(raw)))

    def run(self, asset: object, upstream: list[str]) -> list[str]:
        decorated_fn = cast(Callable[..., list[str]], getattr(getattr(asset, "op").compute_fn, "decorated_fn"))
        return decorated_fn(self.context, self.db, PipelineConfig(), upstream)

    def run_poll(self, poll_asset: object) -> list[str]:
        # Every batch is terminal, so the poll never asks OpenAI about one.
        client = SimpleNamespace(batches=SimpleNamespace(retrieve=_fail_if_called))
        with patch("etl.defs.d_ai_repair_asset._oai_client", return_value=client):
            return self.run(poll_asset, SCOPE)

    def data_state(self) -> dict[str, list[tuple[object, ...]]]:
        with self.engine.begin() as conn:
            tables = conn.execute(
                text("SELECT name FROM pdx.sqlite_master WHERE type = 'table' ORDER BY name")
            ).scalars().all()
            return {
                str(table): [tuple(row) for row in conn.execute(text(f"SELECT * FROM pdx.{table} ORDER BY 1, 2"))]
                for table in tables
            }

    def rewrite_tags(self, page_uuid: str, tagged_text: str) -> None:
        """What a local backfill script does: rewrite the corrected tags, nothing else."""
        with self.engine.begin() as conn:
            _ = conn.execute(
                text("UPDATE pdx.tagged_outputs SET tagged_text_corrected = :txt WHERE page_uuid = :pid"),
                {"txt": tagged_text, "pid": page_uuid},
            )

    def run_body(self, polled: list[str], job_name: str | None) -> list[str]:
        from etl.defs.e_reconcile_tags import _reconcile_tags_for_requests

        return _reconcile_tags_for_requests(
            self.context, self.db, PipelineConfig(), polled, log_prefix="test", managed_job_name=job_name
        )

    def corrected(self, page_uuid: str) -> str | None:
        with self.engine.begin() as conn:
            value = conn.execute(
                text("SELECT tagged_text_corrected FROM pdx.tagged_outputs WHERE page_uuid = :pid"),
                {"pid": page_uuid},
            ).scalar_one()
        return None if value is None else str(value)

    def latest_status(self, agreement_uuid: str) -> str:
        with self.engine.begin() as conn:
            return str(
                conn.execute(
                    text("SELECT status FROM pdx.xml WHERE agreement_uuid = :aid AND latest = 1"),
                    {"aid": agreement_uuid},
                ).scalar_one()
            )


def _fail_if_called(*_args: object, **_kwargs: object) -> object:
    raise AssertionError("the poll must not retrieve a batch in these tests")


class ReconcileResumeTests(unittest.TestCase):
    def assert_scope_output_merged(self, harness: _Harness) -> None:
        self.assertEqual(harness.corrected("page-r1"), f"repaired tags from {FULL_P1}")
        self.assertEqual(harness.corrected("page-r2"), f"repaired tags from {FULL_P2}")
        # The agreement whose tags changed waits for its rebuild instead of a bypass.
        self.assertEqual(harness.latest_status(REPAIRED), "invalid")
        self.assertEqual(harness.latest_status(BYPASS), "verified")
        self.assertEqual(harness.latest_status(STALE), "invalid")
        self.assertEqual(harness.latest_status(EDGE), "verified")
        self.assert_rows_outside_the_rule_untouched(harness)

    def assert_rows_outside_the_rule_untouched(self, harness: _Harness) -> None:
        for page_uuid in ("page-r3", "page-v1", "page-o1", "page-s1", "page-b1", "page-e1", "page-e2", "page-q1"):
            self.assertIsNone(harness.corrected(page_uuid), page_uuid)
        self.assertEqual(harness.latest_status(VERIFIED), "verified")
        self.assertEqual(harness.latest_status(OUTSIDE), "invalid")
        self.assertEqual(harness.latest_status(REQUEUED), "invalid")

    def test_selection_rule_picks_exactly_the_scope_requests_at_the_latest_invalid_xml(self) -> None:
        from etl.defs.e_reconcile_tags import _stored_repair_request_ids_for_scope

        harness = _Harness()
        with harness.engine.begin() as conn:
            selected = _stored_repair_request_ids_for_scope(conn, "pdx", SCOPE)
        self.assertEqual(selected, SELECTED)
        for request_id, why_not in NOT_SELECTED.items():
            with self.subTest(request_id=request_id):
                self.assertNotIn(request_id, selected, why_not)

    def test_variant_1_reconcile_failed_after_poll_completed(self) -> None:
        # Resume: the poll stage is completed, so its wrapper returns [] without polling.
        for job_name, poll_asset, reconcile_asset in _JOBS:
            with self.subTest(job_name=job_name):
                harness = _Harness(job_name)
                harness.complete_stages_through(f"{job_name}_ai_repair_poll")
                polled = harness.run_poll(poll_asset)
                self.assertEqual(polled, [])

                reconciled = harness.run(reconcile_asset, polled)

                self.assertEqual(reconciled, [REPAIRED])
                self.assert_scope_output_merged(harness)
                self.assertIn(f"{job_name}_reconcile_tags", harness.completed_stages())

    def test_variant_2_poll_raised_after_applying_good_batches(self) -> None:
        # The poll applied batch-good, then raised on batch-expired; the stage stayed open.
        # On resume, or on Dagster "re-execute from failure", the poll finds no open batch.
        for job_name, poll_asset, reconcile_asset in _JOBS:
            with self.subTest(job_name=job_name):
                harness = _Harness(job_name)
                harness.complete_stages_through(f"{job_name}_ai_repair_enqueue")
                polled = harness.run_poll(poll_asset)
                self.assertEqual(polled, [])
                self.assertIn(f"{job_name}_ai_repair_poll", harness.completed_stages())

                reconciled = harness.run(reconcile_asset, polled)

                self.assertEqual(reconciled, [REPAIRED])
                self.assert_scope_output_merged(harness)

    def test_normal_run_with_poll_output_reaches_the_same_state_as_the_unmanaged_asset(self) -> None:
        for job_name, _poll_asset, reconcile_asset in _JOBS:
            with self.subTest(job_name=job_name):
                managed = _Harness(job_name)
                managed.complete_stages_through(f"{job_name}_ai_repair_poll")
                unmanaged = _Harness()

                managed_result = managed.run(reconcile_asset, POLL_OUTPUT)
                unmanaged_result = unmanaged.run(reconcile_tags, POLL_OUTPUT)

                self.assertEqual(managed_result, [REPAIRED])
                self.assertEqual(managed_result, unmanaged_result)
                self.assertEqual(managed.data_state(), unmanaged.data_state())
                self.assert_scope_output_merged(managed)

    def test_repeat_is_a_no_op(self) -> None:
        for job_name, _poll_asset, reconcile_asset in _JOBS:
            with self.subTest(job_name=job_name):
                harness = _Harness(job_name)
                harness.complete_stages_through(f"{job_name}_ai_repair_poll")
                first = harness.run(reconcile_asset, POLL_OUTPUT)
                after_first = harness.data_state()

                second = harness.run(reconcile_asset, [])
                after_second = harness.data_state()
                third = harness.run(reconcile_asset, POLL_OUTPUT)

                self.assertEqual(first, [REPAIRED])
                self.assertEqual(second, [])
                self.assertEqual(third, [])
                self.assertEqual(after_second, after_first)
                self.assertEqual(harness.data_state(), after_first)

    def test_repeat_of_the_stage_body_is_a_no_op(self) -> None:
        # Calls the body directly, so the proof holds whether or not the wrapper skips a completed stage.
        from etl.defs.e_reconcile_tags import _reconcile_tags_for_requests

        for job_name, _poll_asset, _reconcile_asset in _JOBS:
            with self.subTest(job_name=job_name):
                harness = _Harness(job_name)
                states: list[dict[str, list[tuple[object, ...]]]] = []
                results: list[list[str]] = []
                for polled in (POLL_OUTPUT, [], POLL_OUTPUT, []):
                    results.append(
                        _reconcile_tags_for_requests(
                            harness.context,
                            harness.db,
                            PipelineConfig(),
                            polled,
                            log_prefix="test",
                            managed_job_name=job_name,
                        )
                    )
                    states.append(harness.data_state())
                self.assertEqual(results, [[REPAIRED], [], [], []])
                self.assert_scope_output_merged(harness)
                for state in states[1:]:
                    self.assertEqual(state, states[0])

    def test_unmanaged_asset_still_merges_only_the_ids_it_is_given(self) -> None:
        # An active logical run with stored output in its scope: the manual asset must not read it.
        harness = _Harness("regular_ingest")
        harness.complete_stages_through("regular_ingest_ai_repair_poll")
        before = harness.data_state()
        self.assertEqual(harness.run(reconcile_tags, []), [])
        self.assertEqual(harness.data_state(), before)

        self.assertEqual(harness.run(reconcile_tags, [FULL_P1]), [REPAIRED])
        self.assertEqual(harness.corrected("page-r1"), f"repaired tags from {FULL_P1}")
        self.assertIsNone(harness.corrected("page-r2"))
        self.assertEqual(harness.latest_status(BYPASS), "invalid")

    def test_the_source_bypass_leaves_an_xml_that_a_person_set_invalid(self) -> None:
        for status_source, bypassed, status in (("asset", 1, "verified"), ("manual", 0, "invalid")):
            with self.subTest(status_source=status_source):
                engine = _engine()
                _seed(engine)
                with engine.begin() as conn:
                    _ = conn.execute(
                        text("UPDATE pdx.xml SET status_source = :s WHERE agreement_uuid = :u"),
                        {"s": status_source, "u": BYPASS},
                    )
                    self.assertEqual(apply_source_text_bypasses_for_agreements(conn, "pdx", [BYPASS]), bypassed)
                    latest = conn.execute(
                        text("SELECT status, status_source FROM pdx.xml WHERE agreement_uuid = :u AND latest = 1"),
                        {"u": BYPASS},
                    ).one()
                self.assertEqual(tuple(latest), (status, status_source))

    def test_unmanaged_repeat_does_not_verify_an_xml_that_waits_for_its_rebuild(self) -> None:
        # Re-materializing the manual asset with the same poll output: the agreement's tags
        # changed in the first pass, so its old XML must stay invalid until the rebuild.
        harness = _Harness()
        polled = [FULL_P1, FULL_P2, SOURCE_REPAIRED]
        self.assertEqual(harness.run(reconcile_tags, polled), [REPAIRED])
        after_first = harness.data_state()
        self.assertEqual(harness.run(reconcile_tags, polled), [])
        self.assertEqual(harness.latest_status(REPAIRED), "invalid")
        self.assertEqual(harness.data_state(), after_first)

    def test_stored_output_never_overwrites_tags_written_after_the_xml_build(self) -> None:
        for job_name, _poll_asset, _reconcile_asset in _JOBS:
            with self.subTest(job_name=job_name, case="rewritten before the first merge"):
                harness = _Harness(job_name)
                harness.rewrite_tags("page-r2", "whitespace backfill")
                self.assertEqual(harness.run_body([], job_name), [REPAIRED])
                self.assertEqual(harness.corrected("page-r1"), f"repaired tags from {FULL_P1}")
                self.assertEqual(harness.corrected("page-r2"), "whitespace backfill")
            with self.subTest(job_name=job_name, case="rewritten after one merge"):
                harness = _Harness(job_name)
                self.assertEqual(harness.run_body(POLL_OUTPUT, job_name), [REPAIRED])
                harness.rewrite_tags("page-r2", "whitespace backfill")
                self.assertEqual(harness.run_body([], job_name), [])
                self.assertEqual(harness.corrected("page-r1"), f"repaired tags from {FULL_P1}")
                self.assertEqual(harness.corrected("page-r2"), "whitespace backfill")

    def test_failed_pass_rolls_back_and_the_next_pass_merges_everything(self) -> None:
        # Reconcile writes in one transaction: a failure after the tag updates leaves nothing behind.
        for job_name, _poll_asset, _reconcile_asset in _JOBS:
            with self.subTest(job_name=job_name):
                harness = _Harness(job_name)
                before = harness.data_state()
                with (
                    patch(
                        "etl.defs.e_reconcile_tags.apply_source_text_bypasses_for_agreements",
                        side_effect=RuntimeError("lost connection"),
                    ),
                    self.assertRaises(RuntimeError),
                ):
                    _ = harness.run_body([], job_name)
                self.assertEqual(harness.data_state(), before)

                self.assertEqual(harness.run_body([], job_name), [REPAIRED])
                self.assert_scope_output_merged(harness)

    def test_pages_left_by_an_earlier_partial_merge_are_still_merged(self) -> None:
        # An earlier pass merged page-r1 only; page-r2's output is still stored.
        for job_name, _poll_asset, _reconcile_asset in _JOBS:
            with self.subTest(job_name=job_name):
                harness = _Harness(job_name)
                self.assertEqual(harness.run_body([FULL_P1], None), [REPAIRED])
                self.assertEqual(harness.run_body([], job_name), [REPAIRED])
                self.assert_scope_output_merged(harness)

    def test_managed_stage_without_an_active_logical_run_uses_only_the_poll_ids(self) -> None:
        harness = _Harness()
        self.assertEqual(harness.run(regular_ingest_reconcile_tags, []), [])
        self.assertIsNone(harness.corrected("page-r1"))
        self.assertEqual(harness.run(regular_ingest_reconcile_tags, [FULL_P2]), [REPAIRED])
        self.assertIsNone(harness.corrected("page-r1"))
        self.assertEqual(harness.corrected("page-r2"), f"repaired tags from {FULL_P2}")


if __name__ == "__main__":
    _ = unittest.main()
