"""Unit tests for persisted logical ingest job runs."""
# pyright: reportAny=false

from __future__ import annotations

import ast
import sqlite3
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import cast
from unittest.mock import Mock, patch

from dagster import AssetExecutionContext
from sqlalchemy import Connection, create_engine, event, text

from etl.defs.a_staging_asset import regular_ingest_staging_asset
from etl.defs.resources import DBResource, PipelineConfig
from etl.domain.a_staging import FilingMetadata, StagedFiling
from etl.utils.logical_job_runs import (
    LOGICAL_RUN_STATUS_ABANDONED,
    LOGICAL_RUN_STATUS_COMPLETED,
    LOGICAL_RUN_STATUS_FAILED,
    LOGICAL_RUN_STATUS_RUNNING,
    MANAGED_JOB_STAGE_SEQUENCE,
    _claim_logical_run_row,  # pyright: ignore[reportPrivateUsage]
    _insert_agreement_scope,  # pyright: ignore[reportPrivateUsage]
    checkpoint_staging_scope,
    load_active_logical_run,
    load_active_scope_for_job,
    mark_logical_run_failed,
    mark_logical_run_stage_completed,
    normalize_managed_stage_name,
    run_managed_stage,
    should_skip_managed_stage,
    start_or_resume_logical_run,
)
from fakes import FakeLog, LogLevel

# The old hand-written log had info and warning methods, and the tests read warnings.
_LOG_LEVELS: tuple[LogLevel, ...] = ("info", "warning")


class _FakeDB:
    def __init__(self) -> None:
        self.database = "pdx"
        self._engine = create_engine("sqlite:///:memory:", connect_args={"detect_types": sqlite3.PARSE_DECLTYPES})
        with self._engine.begin() as conn:
            _ = conn.execute(
                text(
                    """
                    CREATE TABLE pipeline_job_runs (
                        logical_run_id TEXT PRIMARY KEY,
                        job_name TEXT NOT NULL,
                        status TEXT NOT NULL,
                        current_stage TEXT NULL,
                        completed_stages_json TEXT NULL,
                        dagster_run_id TEXT NULL,
                        config_json TEXT NULL,
                        scope_size INTEGER NOT NULL,
                        started_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                        updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                        finished_at TEXT NULL
                    )
                    """
                )
            )
            _ = conn.execute(
                text(
                    """
                    CREATE TABLE pipeline_job_run_agreements (
                        logical_run_id TEXT NOT NULL,
                        agreement_uuid TEXT NOT NULL,
                        scope_position INTEGER NOT NULL,
                        PRIMARY KEY (logical_run_id, agreement_uuid)
                    )
                    """
                )
            )

    def get_engine(self):  # type: ignore[reportUnknownParameterType]
        return self._engine


def _pipeline_config(*, resume_logical_runs: bool = True, force_new_logical_run: bool = False) -> PipelineConfig:
    return cast(
        PipelineConfig,
        cast(
            object,
            SimpleNamespace(
                resume_logical_runs=resume_logical_runs,
                force_new_logical_run=force_new_logical_run,
            ),
        ),
    )


class _FakeDagsterRun:
    def __init__(self, *, is_finished: bool, run_id: str | None = None, root_run_id: str | None = None) -> None:
        self.is_finished = is_finished
        self.run_id = run_id
        self.root_run_id = root_run_id


class _FakeInstance:
    """Minimal stand-in for DagsterInstance liveness lookups."""

    def __init__(
        self,
        *,
        finished_run_ids: set[str],
        alive_run_ids: set[str],
        root_run_ids: dict[str, str] | None = None,
    ) -> None:
        self._finished_run_ids = finished_run_ids
        self._alive_run_ids = alive_run_ids
        self._root_run_ids = root_run_ids or {}

    def get_run_by_id(self, run_id: str):  # type: ignore[reportUnknownParameterType]
        root_run_id = self._root_run_ids.get(run_id)
        if run_id in self._finished_run_ids:
            return _FakeDagsterRun(is_finished=True, run_id=run_id, root_run_id=root_run_id)
        if run_id in self._alive_run_ids:
            return _FakeDagsterRun(is_finished=False, run_id=run_id, root_run_id=root_run_id)
        return None


def _reexecution_context(
    run_id: str,
    *,
    parent_run_id: str,
    root_run_id: str,
    instance: _FakeInstance | None = None,
    from_failure: bool = True,
) -> SimpleNamespace:
    tags = {"dagster/parent_run_id": parent_run_id, "dagster/root_run_id": root_run_id}
    if from_failure:
        tags["dagster/is_resume_retry"] = "true"
    return SimpleNamespace(
        run_id=run_id,
        run=SimpleNamespace(run_id=run_id, parent_run_id=parent_run_id, root_run_id=root_run_id, tags=tags),
        instance=instance,
        log=FakeLog(allow=_LOG_LEVELS),
    )


def _owner_for_run(db: "_FakeDB", logical_run_id: str) -> str:
    with db.get_engine().begin() as conn:
        row = conn.execute(
            text("SELECT dagster_run_id FROM pipeline_job_runs WHERE logical_run_id = :id"),
            {"id": logical_run_id},
        ).scalar()
    return str(row)


def _status_for_run(db: "_FakeDB", logical_run_id: str) -> str:
    with db.get_engine().begin() as conn:
        row = conn.execute(
            text("SELECT status FROM pipeline_job_runs WHERE logical_run_id = :id"),
            {"id": logical_run_id},
        ).scalar()
    return str(row)


class StagingCheckpointTests(unittest.TestCase):
    def setUp(self) -> None:
        self.db = _FakeDB()
        self.db.database = "main"
        with self.db.get_engine().begin() as conn:
            driver = cast(sqlite3.Connection, conn.connection.driver_connection)
            driver.create_function("UTC_TIMESTAMP", 0, lambda: "2026-03-13 00:00:00")
            _ = conn.execute(text("""
                CREATE TABLE pipeline_runs (
                    run_id INTEGER PRIMARY KEY, run_time TEXT, last_pulled_from TIMESTAMP,
                    last_pulled_to TIMESTAMP, rows_inserted INTEGER, status TEXT
                )
            """))
            _ = conn.execute(text("INSERT INTO pipeline_runs (last_pulled_to) VALUES ('2026-03-10 00:00:00')"))
            _ = conn.execute(text("CREATE TABLE agreements (agreement_uuid TEXT PRIMARY KEY)"))
            _ = conn.execute(text("INSERT INTO agreements VALUES ('old')"))

    @staticmethod
    def _filing(uid: str) -> StagedFiling:
        return StagedFiling(
            metadata=FilingMetadata(agreement_uuid=uid, url=f"https://example.invalid/{uid}"),
            signature=None, cover_identity=None,
        )

    def _stage(self, run_id: str, fetch: Mock, reconcile: Mock) -> list[str]:
        def insert(rows: list[FilingMetadata], _schema: str, conn: Connection) -> None:
            for row in rows:
                _ = conn.execute(text("INSERT OR IGNORE INTO agreements VALUES (:uid)"), {"uid": row.agreement_uuid})

        with (
            patch("etl.defs.a_staging_asset.sec_user_agent", return_value="test"),
            patch("etl.defs.a_staging_asset.assert_tables_exist"),
            patch("etl.defs.a_staging_asset.ExhibitClassifier.load"),
            patch("etl.defs.a_staging_asset.fetch_new_filings_sec_index", fetch),
            patch("etl.defs.a_staging_asset.upsert_agreements", side_effect=insert),
            patch("etl.defs.a_staging_asset._persist_staged_signatures"),
            patch("etl.defs.a_staging_asset._retry_pending_signatures"),
            patch("etl.defs.a_staging_asset._reconcile_corpus_duplicates", reconcile),
        ):
            stage = getattr(regular_ingest_staging_asset.op.compute_fn, "decorated_fn")
            return stage(
                SimpleNamespace(run_id=run_id, log=Mock()),
                self.db,
                PipelineConfig(staging_target_date="2026-03-12"),
            )

    def test_empty_scope_finishes_without_blocking_the_next_ingest(self) -> None:
        scope = self._stage("empty", Mock(return_value=[self._filing("old")]), Mock(return_value=(0, set())))
        self.assertEqual(scope, [])
        with self.db.get_engine().begin() as conn:
            self.assertEqual(conn.execute(text("SELECT status FROM pipeline_job_runs")).scalar(), LOGICAL_RUN_STATUS_COMPLETED)

    def test_resumes_committed_days_and_recounts_after_duplicate_removal(self) -> None:
        fetch = Mock(side_effect=[
            [self._filing(uid) for uid in ("a", "old", "b")], RuntimeError("day two"),
            [self._filing("c")],
        ])
        with self.assertRaisesRegex(RuntimeError, "day two"):
            _ = self._stage("first", fetch, Mock())
        with self.assertRaisesRegex(RuntimeError, "reconcile"):
            _ = self._stage("second", fetch, Mock(side_effect=RuntimeError("reconcile")))

        def remove_duplicate(_context: object, conn: Connection, _schema: str) -> tuple[int, set[str]]:
            # The deletion helper removes both the filing and its logical scope row.
            _ = conn.execute(text("DELETE FROM pipeline_job_run_agreements WHERE agreement_uuid = 'b'"))
            _ = conn.execute(text("DELETE FROM agreements WHERE agreement_uuid = 'b'"))
            return 1, {"b"}

        scope = self._stage("third", fetch, Mock(side_effect=remove_duplicate))
        self.assertEqual(scope, ["a", "c"])
        self.assertEqual(fetch.call_count, 3)
        with self.db.get_engine().begin() as conn:
            row = conn.execute(text("SELECT scope_size, dagster_run_id, completed_stages_json FROM pipeline_job_runs")).one()
            self.assertEqual(tuple(row), (2, "third", '["regular_ingest_staging"]'))

    def test_failed_cursor_write_rolls_back_both_filing_and_scope(self) -> None:
        with (
            patch("etl.defs.a_staging_asset._update_pipeline_run_progress", side_effect=RuntimeError("cursor")),
            self.assertRaisesRegex(RuntimeError, "cursor"),
        ):
            _ = self._stage("first", Mock(return_value=[self._filing("a")]), Mock())
        with self.db.get_engine().begin() as conn:
            self.assertEqual(conn.execute(text("SELECT agreement_uuid FROM agreements")).scalars().all(), ["old"])
            self.assertEqual(conn.execute(text("SELECT COUNT(*) FROM pipeline_job_run_agreements")).scalar(), 0)
            self.assertEqual(conn.execute(text("SELECT scope_size FROM pipeline_job_runs")).scalar(), 0)

    def test_previous_owner_cannot_append_to_reclaimed_run(self) -> None:
        with self.assertRaisesRegex(RuntimeError, "day two"):
            _ = self._stage("first", Mock(side_effect=[[self._filing("a")], RuntimeError("day two")]), Mock())
        with self.assertRaisesRegex(RuntimeError, "day two"):
            _ = self._stage("second", Mock(side_effect=RuntimeError("day two")), Mock())
        with self.assertRaisesRegex(RuntimeError, "Lost ownership"), self.db.get_engine().begin() as conn:
            run_id = conn.execute(text("SELECT logical_run_id FROM pipeline_job_runs")).scalar_one()
            checkpoint_staging_scope(
                conn, schema="main", logical_run_id=run_id, dagster_run_id="first", new_uuids=["late"]
            )
        with self.db.get_engine().begin() as conn:
            rows = conn.execute(text("SELECT agreement_uuid FROM pipeline_job_run_agreements")).scalars().all()
            self.assertEqual(rows, ["a"])


class LogicalJobRunTests(unittest.TestCase):
    def test_orphaned_running_run_reconciled_to_failed_when_worker_dead(self) -> None:
        db = _FakeDB()
        first_run = start_or_resume_logical_run(
            cast(AssetExecutionContext, cast(object, SimpleNamespace(run_id="dagster-1"))),
            db=cast(DBResource, cast(object, db)),
            pipeline_config=_pipeline_config(),
            job_name="ingestion_cleanup_a",
            initial_stage="ingestion_cleanup_a_tagging",
            selected_agreement_uuids=["agreement-1"],
        )
        assert first_run is not None

        # Worker for dagster-1 is dead; with resume disabled a fresh run is created,
        # and the orphaned RUNNING row must no longer look active.
        log = FakeLog(allow=_LOG_LEVELS)
        second_context = SimpleNamespace(
            run_id="dagster-2",
            instance=_FakeInstance(finished_run_ids={"dagster-1"}, alive_run_ids=set()),
            log=log,
        )
        second_run = start_or_resume_logical_run(
            cast(AssetExecutionContext, cast(object, second_context)),
            db=cast(DBResource, cast(object, db)),
            pipeline_config=_pipeline_config(resume_logical_runs=False),
            job_name="ingestion_cleanup_a",
            initial_stage="ingestion_cleanup_a_tagging",
            selected_agreement_uuids=["agreement-9"],
        )
        assert second_run is not None

        self.assertFalse(second_run.resumed_existing)
        self.assertNotEqual(second_run.logical_run_id, first_run.logical_run_id)
        self.assertEqual(_status_for_run(db, first_run.logical_run_id), LOGICAL_RUN_STATUS_FAILED)
        self.assertEqual(_status_for_run(db, second_run.logical_run_id), LOGICAL_RUN_STATUS_RUNNING)
        self.assertTrue(any("reconciled orphaned logical run" in line for line in log.warnings))

        # The reconciled (now active) run is the new one only.
        active_run = load_active_logical_run(
            db=cast(DBResource, cast(object, db)),
            job_name="ingestion_cleanup_a",
        )
        assert active_run is not None
        self.assertEqual(active_run["logical_run_id"], second_run.logical_run_id)

    def test_running_run_with_live_worker_is_not_reconciled(self) -> None:
        db = _FakeDB()
        first_run = start_or_resume_logical_run(
            cast(AssetExecutionContext, cast(object, SimpleNamespace(run_id="dagster-1"))),
            db=cast(DBResource, cast(object, db)),
            pipeline_config=_pipeline_config(),
            job_name="ingestion_cleanup_a",
            initial_stage="ingestion_cleanup_a_tagging",
            selected_agreement_uuids=["agreement-1"],
        )
        assert first_run is not None

        second_context = SimpleNamespace(
            run_id="dagster-2",
            instance=_FakeInstance(finished_run_ids=set(), alive_run_ids={"dagster-1"}),
            log=FakeLog(allow=_LOG_LEVELS),
        )
        _ = start_or_resume_logical_run(
            cast(AssetExecutionContext, cast(object, second_context)),
            db=cast(DBResource, cast(object, db)),
            pipeline_config=_pipeline_config(resume_logical_runs=False),
            job_name="ingestion_cleanup_a",
            initial_stage="ingestion_cleanup_a_tagging",
            selected_agreement_uuids=["agreement-9"],
        )

        # A live previous worker must never be demoted.
        self.assertEqual(_status_for_run(db, first_run.logical_run_id), LOGICAL_RUN_STATUS_RUNNING)

    def test_resume_with_dead_worker_still_resumes_and_logs_banner(self) -> None:
        db = _FakeDB()
        first_run = start_or_resume_logical_run(
            cast(AssetExecutionContext, cast(object, SimpleNamespace(run_id="dagster-1"))),
            db=cast(DBResource, cast(object, db)),
            pipeline_config=_pipeline_config(),
            job_name="ingestion_cleanup_a",
            initial_stage="ingestion_cleanup_a_tagging",
            selected_agreement_uuids=["agreement-1", "agreement-2"],
        )
        assert first_run is not None

        log = FakeLog(allow=_LOG_LEVELS)
        second_context = SimpleNamespace(
            run_id="dagster-2",
            instance=_FakeInstance(finished_run_ids={"dagster-1"}, alive_run_ids=set()),
            log=log,
        )
        resumed_run = start_or_resume_logical_run(
            cast(AssetExecutionContext, cast(object, second_context)),
            db=cast(DBResource, cast(object, db)),
            pipeline_config=_pipeline_config(),
            job_name="ingestion_cleanup_a",
            initial_stage="ingestion_cleanup_a_tagging",
            selected_agreement_uuids=["agreement-9"],
        )
        assert resumed_run is not None

        self.assertTrue(resumed_run.resumed_existing)
        self.assertEqual(resumed_run.logical_run_id, first_run.logical_run_id)
        self.assertEqual(resumed_run.agreement_uuids, ["agreement-1", "agreement-2"])
        self.assertEqual(_status_for_run(db, first_run.logical_run_id), LOGICAL_RUN_STATUS_RUNNING)
        self.assertTrue(any("RESUMING existing logical run" in line for line in log.warnings))
        self.assertTrue(any("no longer alive" in line for line in log.warnings))

    def test_resume_within_same_dagster_run_does_not_warn_about_concurrent_run(self) -> None:
        db = _FakeDB()
        first_run = start_or_resume_logical_run(
            cast(AssetExecutionContext, cast(object, SimpleNamespace(run_id="dagster-1"))),
            db=cast(DBResource, cast(object, db)),
            pipeline_config=_pipeline_config(),
            job_name="ingestion_cleanup_a",
            initial_stage="ingestion_cleanup_a_tagging",
            selected_agreement_uuids=["agreement-1", "agreement-2"],
        )
        assert first_run is not None

        # Step one of the new Dagster run resumes the failed logical run and
        # re-points it at "dagster-2".
        first_step_log = FakeLog(allow=_LOG_LEVELS)
        first_step_context = SimpleNamespace(
            run_id="dagster-2",
            instance=_FakeInstance(finished_run_ids={"dagster-1"}, alive_run_ids=set()),
            log=first_step_log,
        )
        resumed_run = start_or_resume_logical_run(
            cast(AssetExecutionContext, cast(object, first_step_context)),
            db=cast(DBResource, cast(object, db)),
            pipeline_config=_pipeline_config(),
            job_name="ingestion_cleanup_a",
            initial_stage="ingestion_cleanup_a_tagging",
            selected_agreement_uuids=["agreement-9"],
        )
        assert resumed_run is not None
        self.assertTrue(resumed_run.resumed_existing)
        self.assertTrue(any("RESUMING existing logical run" in line for line in first_step_log.warnings))

        # A later step of the same Dagster run sees its own run id as the
        # logical run's worker; that is not a concurrent run.
        second_step_log = FakeLog(allow=_LOG_LEVELS)
        second_step_context = SimpleNamespace(
            run_id="dagster-2",
            instance=_FakeInstance(finished_run_ids={"dagster-1"}, alive_run_ids={"dagster-2"}),
            log=second_step_log,
        )
        same_run = start_or_resume_logical_run(
            cast(AssetExecutionContext, cast(object, second_step_context)),
            db=cast(DBResource, cast(object, db)),
            pipeline_config=_pipeline_config(),
            job_name="ingestion_cleanup_a",
            initial_stage="ingestion_cleanup_a_tagging",
            selected_agreement_uuids=["agreement-9"],
        )
        assert same_run is not None
        self.assertEqual(same_run.logical_run_id, first_run.logical_run_id)
        self.assertEqual(same_run.agreement_uuids, ["agreement-1", "agreement-2"])
        self.assertEqual(second_step_log.warnings, [])
        self.assertTrue(
            any("already started or resumed earlier in this Dagster run" in line for line in second_step_log.infos)
        )
        self.assertFalse(any("concurrent" in line for line in second_step_log.infos))

    def test_later_step_of_fresh_dagster_run_does_not_warn(self) -> None:
        db = _FakeDB()
        first_step_context = SimpleNamespace(
            run_id="dagster-1",
            instance=_FakeInstance(finished_run_ids=set(), alive_run_ids={"dagster-1"}),
            log=FakeLog(allow=_LOG_LEVELS),
        )
        first_run = start_or_resume_logical_run(
            cast(AssetExecutionContext, cast(object, first_step_context)),
            db=cast(DBResource, cast(object, db)),
            pipeline_config=_pipeline_config(),
            job_name="ingestion_cleanup_a",
            initial_stage="ingestion_cleanup_a_tagging",
            selected_agreement_uuids=["agreement-1"],
        )
        assert first_run is not None
        self.assertFalse(first_run.resumed_existing)

        second_step_log = FakeLog(allow=_LOG_LEVELS)
        second_step_context = SimpleNamespace(
            run_id="dagster-1",
            instance=_FakeInstance(finished_run_ids=set(), alive_run_ids={"dagster-1"}),
            log=second_step_log,
        )
        same_run = start_or_resume_logical_run(
            cast(AssetExecutionContext, cast(object, second_step_context)),
            db=cast(DBResource, cast(object, db)),
            pipeline_config=_pipeline_config(),
            job_name="ingestion_cleanup_a",
            initial_stage="ingestion_cleanup_a_tagging",
            selected_agreement_uuids=["agreement-1"],
        )
        assert same_run is not None
        self.assertEqual(same_run.logical_run_id, first_run.logical_run_id)
        self.assertEqual(second_step_log.warnings, [])
        self.assertTrue(
            any("already started or resumed earlier in this Dagster run" in line for line in second_step_log.infos)
        )

    def test_failed_run_from_same_dagster_run_still_logs_full_banner(self) -> None:
        db = _FakeDB()
        first_run = start_or_resume_logical_run(
            cast(AssetExecutionContext, cast(object, SimpleNamespace(run_id="dagster-1"))),
            db=cast(DBResource, cast(object, db)),
            pipeline_config=_pipeline_config(),
            job_name="ingestion_cleanup_a",
            initial_stage="ingestion_cleanup_a_tagging",
            selected_agreement_uuids=["agreement-1"],
        )
        assert first_run is not None
        mark_logical_run_failed(
            db=cast(DBResource, cast(object, db)),
            job_name="ingestion_cleanup_a",
            stage_name="ingestion_cleanup_a_tagging",
            dagster_run_id="dagster-1",
        )
        self.assertEqual(_status_for_run(db, first_run.logical_run_id), LOGICAL_RUN_STATUS_FAILED)

        # A later step of the same Dagster run picks the FAILED row back up;
        # the operator should see the full banner, but not a concurrent-run warning.
        log = FakeLog(allow=_LOG_LEVELS)
        later_step_context = SimpleNamespace(
            run_id="dagster-1",
            instance=_FakeInstance(finished_run_ids=set(), alive_run_ids={"dagster-1"}),
            log=log,
        )
        resumed_run = start_or_resume_logical_run(
            cast(AssetExecutionContext, cast(object, later_step_context)),
            db=cast(DBResource, cast(object, db)),
            pipeline_config=_pipeline_config(),
            job_name="ingestion_cleanup_a",
            initial_stage="ingestion_cleanup_a_tagging",
            selected_agreement_uuids=["agreement-1"],
        )
        assert resumed_run is not None
        self.assertTrue(any("RESUMING existing logical run" in line for line in log.warnings))
        self.assertTrue(any("prior status: FAILED" in line for line in log.warnings))
        self.assertTrue(any("this same Dagster run" in line for line in log.warnings))
        self.assertFalse(any("concurrent" in line for line in log.warnings))


    def test_start_creates_new_logical_run_with_persisted_scope(self) -> None:
        db = _FakeDB()
        context = SimpleNamespace(run_id="dagster-1")

        logical_run = start_or_resume_logical_run(
            cast(AssetExecutionContext, cast(object, context)),
            db=cast(DBResource, cast(object, db)),
            pipeline_config=_pipeline_config(),
            job_name="ingestion_cleanup_a",
            initial_stage="ingestion_cleanup_a_tagging",
            selected_agreement_uuids=["agreement-2", "agreement-1", "agreement-1"],
        )

        self.assertIsNotNone(logical_run)
        assert logical_run is not None
        self.assertFalse(logical_run.resumed_existing)
        self.assertEqual(logical_run.agreement_uuids, ["agreement-1", "agreement-2"])

        active_run = load_active_logical_run(
            db=cast(DBResource, cast(object, db)),
            job_name="ingestion_cleanup_a",
        )
        self.assertIsNotNone(active_run)
        assert active_run is not None
        self.assertEqual(active_run["status"], LOGICAL_RUN_STATUS_RUNNING)
        self.assertEqual(active_run["completed_stages"], [])

        persisted_scope = load_active_scope_for_job(
            cast(AssetExecutionContext, cast(object, context)),
            db=cast(DBResource, cast(object, db)),
            job_name="ingestion_cleanup_a",
            fallback_agreement_uuids=["drifted-agreement"],
        )
        self.assertEqual(persisted_scope, ["agreement-1", "agreement-2"])

    def test_start_resumes_existing_run_instead_of_recomputing_scope(self) -> None:
        db = _FakeDB()
        first_context = SimpleNamespace(run_id="dagster-1")
        second_context = SimpleNamespace(run_id="dagster-2")

        first_run = start_or_resume_logical_run(
            cast(AssetExecutionContext, cast(object, first_context)),
            db=cast(DBResource, cast(object, db)),
            pipeline_config=_pipeline_config(),
            job_name="ingestion_cleanup_b",
            initial_stage="ingestion_cleanup_b_ai_repair_enqueue",
            selected_agreement_uuids=["agreement-1", "agreement-2"],
        )
        resumed_run = start_or_resume_logical_run(
            cast(AssetExecutionContext, cast(object, second_context)),
            db=cast(DBResource, cast(object, db)),
            pipeline_config=_pipeline_config(),
            job_name="ingestion_cleanup_b",
            initial_stage="ingestion_cleanup_b_ai_repair_enqueue",
            selected_agreement_uuids=["agreement-3"],
        )

        self.assertIsNotNone(first_run)
        self.assertIsNotNone(resumed_run)
        assert first_run is not None
        assert resumed_run is not None
        self.assertTrue(resumed_run.resumed_existing)
        self.assertEqual(resumed_run.logical_run_id, first_run.logical_run_id)
        self.assertEqual(resumed_run.agreement_uuids, ["agreement-1", "agreement-2"])

    def test_start_creates_new_cleanup_c_run_with_sections_stage(self) -> None:
        db = _FakeDB()
        context = SimpleNamespace(run_id="dagster-c-1")

        logical_run = start_or_resume_logical_run(
            cast(AssetExecutionContext, cast(object, context)),
            db=cast(DBResource, cast(object, db)),
            pipeline_config=_pipeline_config(),
            job_name="ingestion_cleanup_c",
            initial_stage="ingestion_cleanup_c_build_xml",
            selected_agreement_uuids=["agreement-2", "agreement-1"],
        )

        self.assertIsNotNone(logical_run)
        assert logical_run is not None
        self.assertEqual(logical_run.agreement_uuids, ["agreement-1", "agreement-2"])

        persisted_scope = load_active_scope_for_job(
            cast(AssetExecutionContext, cast(object, context)),
            db=cast(DBResource, cast(object, db)),
            job_name="ingestion_cleanup_c",
            fallback_agreement_uuids=[],
        )
        self.assertEqual(persisted_scope, ["agreement-1", "agreement-2"])

    def test_force_new_logical_run_abandons_old_run_and_creates_new_one(self) -> None:
        db = _FakeDB()
        first_context = SimpleNamespace(run_id="dagster-1")
        context = SimpleNamespace(run_id="dagster-2")

        first_run = start_or_resume_logical_run(
            cast(AssetExecutionContext, cast(object, first_context)),
            db=cast(DBResource, cast(object, db)),
            pipeline_config=_pipeline_config(),
            job_name="regular_ingest",
            initial_stage="regular_ingest_pre_processing",
            selected_agreement_uuids=["agreement-1"],
        )
        second_run = start_or_resume_logical_run(
            cast(AssetExecutionContext, cast(object, context)),
            db=cast(DBResource, cast(object, db)),
            pipeline_config=_pipeline_config(force_new_logical_run=True),
            job_name="regular_ingest",
            initial_stage="regular_ingest_pre_processing",
            selected_agreement_uuids=["agreement-2"],
        )

        self.assertIsNotNone(first_run)
        self.assertIsNotNone(second_run)
        assert first_run is not None
        assert second_run is not None
        self.assertNotEqual(first_run.logical_run_id, second_run.logical_run_id)
        self.assertEqual(second_run.agreement_uuids, ["agreement-2"])

        with db.get_engine().begin() as conn:
            statuses = conn.execute(
                text(
                    """
                    SELECT logical_run_id, status
                    FROM pipeline_job_runs
                    WHERE job_name = :job_name
                    ORDER BY logical_run_id ASC
                    """
                ),
                {"job_name": "regular_ingest"},
            ).mappings().all()

        status_by_run_id = {str(row["logical_run_id"]): str(row["status"]) for row in statuses}
        self.assertEqual(status_by_run_id[first_run.logical_run_id], LOGICAL_RUN_STATUS_ABANDONED)
        self.assertEqual(status_by_run_id[second_run.logical_run_id], LOGICAL_RUN_STATUS_RUNNING)

    def test_force_new_logical_run_reuses_run_started_earlier_in_same_dagster_run(self) -> None:
        db = _FakeDB()
        old_context = SimpleNamespace(run_id="dagster-old")
        context = SimpleNamespace(run_id="dagster-1")

        old_run = start_or_resume_logical_run(
            cast(AssetExecutionContext, cast(object, old_context)),
            db=cast(DBResource, cast(object, db)),
            pipeline_config=_pipeline_config(),
            job_name="regular_ingest",
            initial_stage="regular_ingest_staging",
            selected_agreement_uuids=["agreement-old"],
        )
        assert old_run is not None

        staging_run = start_or_resume_logical_run(
            cast(AssetExecutionContext, cast(object, context)),
            db=cast(DBResource, cast(object, db)),
            pipeline_config=_pipeline_config(force_new_logical_run=True),
            job_name="regular_ingest",
            initial_stage="regular_ingest_staging",
            selected_agreement_uuids=["agreement-1", "agreement-2"],
        )
        assert staging_run is not None
        mark_logical_run_stage_completed(
            db=cast(DBResource, cast(object, db)),
            job_name="regular_ingest",
            stage_name="regular_ingest_staging",
        )

        pre_processing_run = start_or_resume_logical_run(
            cast(AssetExecutionContext, cast(object, context)),
            db=cast(DBResource, cast(object, db)),
            pipeline_config=_pipeline_config(force_new_logical_run=True),
            job_name="regular_ingest",
            initial_stage="regular_ingest_pre_processing",
            selected_agreement_uuids=["agreement-1", "agreement-2", "agreement-3"],
        )

        assert pre_processing_run is not None
        self.assertNotEqual(staging_run.logical_run_id, old_run.logical_run_id)
        self.assertEqual(pre_processing_run.logical_run_id, staging_run.logical_run_id)
        self.assertEqual(pre_processing_run.agreement_uuids, ["agreement-1", "agreement-2"])
        self.assertEqual(pre_processing_run.completed_stages, ["regular_ingest_staging"])
        self.assertEqual(_status_for_run(db, old_run.logical_run_id), LOGICAL_RUN_STATUS_ABANDONED)
        self.assertEqual(_status_for_run(db, staging_run.logical_run_id), LOGICAL_RUN_STATUS_RUNNING)
        with db.get_engine().begin() as conn:
            run_count = conn.execute(text("SELECT COUNT(*) FROM pipeline_job_runs")).scalar()
        self.assertEqual(run_count, 2)

    def test_resume_disabled_still_continues_run_started_earlier_in_same_dagster_run(self) -> None:
        db = _FakeDB()
        context = SimpleNamespace(run_id="dagster-1")

        first_step_run = start_or_resume_logical_run(
            cast(AssetExecutionContext, cast(object, context)),
            db=cast(DBResource, cast(object, db)),
            pipeline_config=_pipeline_config(resume_logical_runs=False),
            job_name="regular_ingest",
            initial_stage="regular_ingest_staging",
            selected_agreement_uuids=["agreement-1"],
        )
        later_step_run = start_or_resume_logical_run(
            cast(AssetExecutionContext, cast(object, context)),
            db=cast(DBResource, cast(object, db)),
            pipeline_config=_pipeline_config(resume_logical_runs=False),
            job_name="regular_ingest",
            initial_stage="regular_ingest_pre_processing",
            selected_agreement_uuids=["agreement-1"],
        )

        assert first_step_run is not None
        assert later_step_run is not None
        self.assertEqual(later_step_run.logical_run_id, first_step_run.logical_run_id)
        with db.get_engine().begin() as conn:
            run_count = conn.execute(text("SELECT COUNT(*) FROM pipeline_job_runs")).scalar()
        self.assertEqual(run_count, 1)

    def test_force_new_reexecution_from_failure_continues_parent_logical_run(self) -> None:
        db = _FakeDB()
        original_context = SimpleNamespace(run_id="dagster-1")

        original_run = start_or_resume_logical_run(
            cast(AssetExecutionContext, cast(object, original_context)),
            db=cast(DBResource, cast(object, db)),
            pipeline_config=_pipeline_config(force_new_logical_run=True),
            job_name="regular_ingest",
            initial_stage="regular_ingest_staging",
            selected_agreement_uuids=["agreement-1", "agreement-2"],
        )
        assert original_run is not None
        mark_logical_run_stage_completed(
            db=cast(DBResource, cast(object, db)),
            job_name="regular_ingest",
            stage_name="regular_ingest_staging",
        )
        mark_logical_run_failed(
            db=cast(DBResource, cast(object, db)),
            job_name="regular_ingest",
            stage_name="regular_ingest_pre_processing",
            dagster_run_id="dagster-1",
        )

        retry_context = _reexecution_context(
            "dagster-2",
            parent_run_id="dagster-1",
            root_run_id="dagster-1",
            instance=_FakeInstance(finished_run_ids={"dagster-1"}, alive_run_ids={"dagster-2"}),
        )
        retried_run = start_or_resume_logical_run(
            cast(AssetExecutionContext, cast(object, retry_context)),
            db=cast(DBResource, cast(object, db)),
            pipeline_config=_pipeline_config(force_new_logical_run=True),
            job_name="regular_ingest",
            initial_stage="regular_ingest_pre_processing",
            selected_agreement_uuids=["agreement-3"],
        )

        assert retried_run is not None
        self.assertEqual(retried_run.logical_run_id, original_run.logical_run_id)
        self.assertEqual(retried_run.completed_stages, ["regular_ingest_staging"])
        self.assertEqual(retried_run.agreement_uuids, ["agreement-1", "agreement-2"])
        self.assertEqual(_status_for_run(db, original_run.logical_run_id), LOGICAL_RUN_STATUS_RUNNING)
        self.assertEqual(_owner_for_run(db, original_run.logical_run_id), "dagster-2")
        warnings = cast(FakeLog, retry_context.log).warnings
        self.assertEqual(len(warnings), 1)
        self.assertIn("re-executes the run that owned it", warnings[0])
        with db.get_engine().begin() as conn:
            run_count = conn.execute(text("SELECT COUNT(*) FROM pipeline_job_runs")).scalar()
        self.assertEqual(run_count, 1)

    def test_force_new_sibling_reexecution_continues_logical_run_by_root(self) -> None:
        db = _FakeDB()
        first_retry_context = _reexecution_context("dagster-2", parent_run_id="dagster-1", root_run_id="dagster-1")

        # The first retry left the logical run FAILED and owned by itself.
        logical_run = start_or_resume_logical_run(
            cast(AssetExecutionContext, cast(object, first_retry_context)),
            db=cast(DBResource, cast(object, db)),
            pipeline_config=_pipeline_config(force_new_logical_run=True),
            job_name="regular_ingest",
            initial_stage="regular_ingest_pre_processing",
            selected_agreement_uuids=["agreement-1"],
        )
        assert logical_run is not None
        mark_logical_run_failed(
            db=cast(DBResource, cast(object, db)),
            job_name="regular_ingest",
            stage_name="regular_ingest_tagging",
            dagster_run_id="dagster-2",
        )

        # A second retry launched from the original run shares only the root.
        second_retry_context = _reexecution_context(
            "dagster-3",
            parent_run_id="dagster-1",
            root_run_id="dagster-1",
            instance=_FakeInstance(
                finished_run_ids={"dagster-1", "dagster-2"},
                alive_run_ids={"dagster-3"},
                root_run_ids={"dagster-2": "dagster-1", "dagster-3": "dagster-1"},
            ),
        )
        retried_run = start_or_resume_logical_run(
            cast(AssetExecutionContext, cast(object, second_retry_context)),
            db=cast(DBResource, cast(object, db)),
            pipeline_config=_pipeline_config(force_new_logical_run=True),
            job_name="regular_ingest",
            initial_stage="regular_ingest_tagging",
            selected_agreement_uuids=["agreement-9"],
        )

        assert retried_run is not None
        self.assertEqual(retried_run.logical_run_id, logical_run.logical_run_id)
        self.assertEqual(_status_for_run(db, logical_run.logical_run_id), LOGICAL_RUN_STATUS_RUNNING)

    def test_force_new_reexecute_all_steps_starts_fresh(self) -> None:
        db = _FakeDB()
        original_run = start_or_resume_logical_run(
            cast(AssetExecutionContext, cast(object, SimpleNamespace(run_id="dagster-1"))),
            db=cast(DBResource, cast(object, db)),
            pipeline_config=_pipeline_config(force_new_logical_run=True),
            job_name="regular_ingest",
            initial_stage="regular_ingest_staging",
            selected_agreement_uuids=["agreement-1"],
        )
        assert original_run is not None
        mark_logical_run_stage_completed(
            db=cast(DBResource, cast(object, db)),
            job_name="regular_ingest",
            stage_name="regular_ingest_staging",
        )
        mark_logical_run_failed(
            db=cast(DBResource, cast(object, db)),
            job_name="regular_ingest",
            stage_name="regular_ingest_tagging",
            dagster_run_id="dagster-1",
        )

        rerun_context = _reexecution_context(
            "dagster-2",
            parent_run_id="dagster-1",
            root_run_id="dagster-1",
            instance=_FakeInstance(finished_run_ids={"dagster-1"}, alive_run_ids={"dagster-2"}),
            from_failure=False,
        )
        rerun = start_or_resume_logical_run(
            cast(AssetExecutionContext, cast(object, rerun_context)),
            db=cast(DBResource, cast(object, db)),
            pipeline_config=_pipeline_config(force_new_logical_run=True),
            job_name="regular_ingest",
            initial_stage="regular_ingest_staging",
            selected_agreement_uuids=["agreement-2"],
        )

        assert rerun is not None
        self.assertNotEqual(rerun.logical_run_id, original_run.logical_run_id)
        self.assertEqual(rerun.completed_stages, [])
        self.assertEqual(_status_for_run(db, original_run.logical_run_id), LOGICAL_RUN_STATUS_ABANDONED)
        should_skip, _ = should_skip_managed_stage(
            db=cast(DBResource, cast(object, db)),
            job_name="regular_ingest",
            stage_name="regular_ingest_staging",
        )
        self.assertFalse(should_skip)

    def test_reexecution_from_failure_does_not_take_over_live_sibling_retry(self) -> None:
        db = _FakeDB()
        sibling_context = _reexecution_context("dagster-2", parent_run_id="dagster-1", root_run_id="dagster-1")
        sibling_run = start_or_resume_logical_run(
            cast(AssetExecutionContext, cast(object, sibling_context)),
            db=cast(DBResource, cast(object, db)),
            pipeline_config=_pipeline_config(force_new_logical_run=True),
            job_name="regular_ingest",
            initial_stage="regular_ingest_pre_processing",
            selected_agreement_uuids=["agreement-1"],
        )
        assert sibling_run is not None

        retry_context = _reexecution_context(
            "dagster-3",
            parent_run_id="dagster-1",
            root_run_id="dagster-1",
            instance=_FakeInstance(
                finished_run_ids={"dagster-1"},
                alive_run_ids={"dagster-2", "dagster-3"},
                root_run_ids={"dagster-2": "dagster-1", "dagster-3": "dagster-1"},
            ),
        )
        retried_run = start_or_resume_logical_run(
            cast(AssetExecutionContext, cast(object, retry_context)),
            db=cast(DBResource, cast(object, db)),
            pipeline_config=_pipeline_config(resume_logical_runs=False),
            job_name="regular_ingest",
            initial_stage="regular_ingest_pre_processing",
            selected_agreement_uuids=["agreement-2"],
        )

        assert retried_run is not None
        self.assertNotEqual(retried_run.logical_run_id, sibling_run.logical_run_id)
        self.assertEqual(_owner_for_run(db, sibling_run.logical_run_id), "dagster-2")

    def test_active_scope_revives_failed_run_for_reexecution_from_failure(self) -> None:
        db = _FakeDB()
        original_run = start_or_resume_logical_run(
            cast(AssetExecutionContext, cast(object, SimpleNamespace(run_id="dagster-1"))),
            db=cast(DBResource, cast(object, db)),
            pipeline_config=_pipeline_config(force_new_logical_run=True),
            job_name="regular_ingest",
            initial_stage="regular_ingest_staging",
            selected_agreement_uuids=["agreement-1", "agreement-2"],
        )
        assert original_run is not None
        for stage_name in ("regular_ingest_staging", "regular_ingest_pre_processing"):
            mark_logical_run_stage_completed(
                db=cast(DBResource, cast(object, db)),
                job_name="regular_ingest",
                stage_name=stage_name,
            )
        mark_logical_run_failed(
            db=cast(DBResource, cast(object, db)),
            job_name="regular_ingest",
            stage_name="regular_ingest_tagging",
            dagster_run_id="dagster-1",
        )

        # The retry starts at tagging, past the steps that call start_or_resume.
        retry_context = _reexecution_context(
            "dagster-2",
            parent_run_id="dagster-1",
            root_run_id="dagster-1",
            instance=_FakeInstance(finished_run_ids={"dagster-1"}, alive_run_ids={"dagster-2"}),
        )
        scope = load_active_scope_for_job(
            cast(AssetExecutionContext, cast(object, retry_context)),
            db=cast(DBResource, cast(object, db)),
            job_name="regular_ingest",
            fallback_agreement_uuids=[],
        )

        self.assertEqual(scope, ["agreement-1", "agreement-2"])
        self.assertEqual(_status_for_run(db, original_run.logical_run_id), LOGICAL_RUN_STATUS_RUNNING)
        self.assertEqual(_owner_for_run(db, original_run.logical_run_id), "dagster-2")
        with db.get_engine().begin() as conn:
            finished_at = conn.execute(
                text("SELECT finished_at FROM pipeline_job_runs WHERE logical_run_id = :id"),
                {"id": original_run.logical_run_id},
            ).scalar()
        self.assertIsNone(finished_at)
        should_skip, _ = should_skip_managed_stage(
            db=cast(DBResource, cast(object, db)),
            job_name="regular_ingest",
            stage_name="regular_ingest_pre_processing",
        )
        self.assertTrue(should_skip)
        mark_logical_run_stage_completed(
            db=cast(DBResource, cast(object, db)),
            job_name="regular_ingest",
            stage_name="regular_ingest_tagging",
        )
        active_run = load_active_logical_run(db=cast(DBResource, cast(object, db)), job_name="regular_ingest")
        assert active_run is not None
        self.assertEqual(active_run["logical_run_id"], original_run.logical_run_id)
        self.assertIn("regular_ingest_tagging", active_run["completed_stages"])

    def test_inherited_asset_resume_retry_tag_does_not_count_as_resume(self) -> None:
        db = _FakeDB()
        original_run = start_or_resume_logical_run(
            cast(AssetExecutionContext, cast(object, SimpleNamespace(run_id="dagster-1"))),
            db=cast(DBResource, cast(object, db)),
            pipeline_config=_pipeline_config(force_new_logical_run=True),
            job_name="ingestion_cleanup_a",
            initial_stage="ingestion_cleanup_a_tagging",
            selected_agreement_uuids=["agreement-1"],
        )
        assert original_run is not None
        mark_logical_run_failed(
            db=cast(DBResource, cast(object, db)),
            job_name="ingestion_cleanup_a",
            stage_name="ingestion_cleanup_a_tagging",
            dagster_run_id="dagster-1",
        )

        # A re-execute-all of a from-asset-failure retry inherits that retry's tag.
        rerun_context = _reexecution_context(
            "dagster-3",
            parent_run_id="dagster-1",
            root_run_id="dagster-1",
            instance=_FakeInstance(finished_run_ids={"dagster-1"}, alive_run_ids={"dagster-3"}),
            from_failure=False,
        )
        rerun_context.run.tags["dagster/is_asset_resume_retry"] = "true"
        rerun = start_or_resume_logical_run(
            cast(AssetExecutionContext, cast(object, rerun_context)),
            db=cast(DBResource, cast(object, db)),
            pipeline_config=_pipeline_config(force_new_logical_run=True),
            job_name="ingestion_cleanup_a",
            initial_stage="ingestion_cleanup_a_tagging",
            selected_agreement_uuids=["agreement-2"],
        )

        assert rerun is not None
        self.assertNotEqual(rerun.logical_run_id, original_run.logical_run_id)
        self.assertEqual(_status_for_run(db, original_run.logical_run_id), LOGICAL_RUN_STATUS_ABANDONED)

    def test_mark_failed_does_not_touch_logical_run_owned_by_another_dagster_run(self) -> None:
        db = _FakeDB()
        owner_run = start_or_resume_logical_run(
            cast(AssetExecutionContext, cast(object, SimpleNamespace(run_id="dagster-1"))),
            db=cast(DBResource, cast(object, db)),
            pipeline_config=_pipeline_config(),
            job_name="ingestion_cleanup_c",
            initial_stage="ingestion_cleanup_c_sections",
            selected_agreement_uuids=["agreement-1"],
        )
        assert owner_run is not None

        mark_logical_run_failed(
            db=cast(DBResource, cast(object, db)),
            job_name="ingestion_cleanup_c",
            stage_name="ingestion_cleanup_c_sections",
            dagster_run_id="dagster-2",
        )

        self.assertEqual(_status_for_run(db, owner_run.logical_run_id), LOGICAL_RUN_STATUS_RUNNING)
        with db.get_engine().begin() as conn:
            current_stage = conn.execute(
                text("SELECT current_stage FROM pipeline_job_runs WHERE logical_run_id = :id"),
                {"id": owner_run.logical_run_id},
            ).scalar()
        self.assertEqual(current_stage, "ingestion_cleanup_c_sections")

    def test_force_new_reexecution_does_not_adopt_unrelated_failed_run(self) -> None:
        db = _FakeDB()
        unrelated_run = start_or_resume_logical_run(
            cast(AssetExecutionContext, cast(object, SimpleNamespace(run_id="dagster-other"))),
            db=cast(DBResource, cast(object, db)),
            pipeline_config=_pipeline_config(),
            job_name="regular_ingest",
            initial_stage="regular_ingest_staging",
            selected_agreement_uuids=["agreement-1"],
        )
        assert unrelated_run is not None
        mark_logical_run_failed(
            db=cast(DBResource, cast(object, db)),
            job_name="regular_ingest",
            stage_name="regular_ingest_staging",
            dagster_run_id="dagster-other",
        )

        retry_context = _reexecution_context(
            "dagster-2",
            parent_run_id="dagster-1",
            root_run_id="dagster-1",
            instance=_FakeInstance(
                finished_run_ids={"dagster-other", "dagster-1"},
                alive_run_ids={"dagster-2"},
                root_run_ids={"dagster-other": "dagster-other"},
            ),
        )
        retried_run = start_or_resume_logical_run(
            cast(AssetExecutionContext, cast(object, retry_context)),
            db=cast(DBResource, cast(object, db)),
            pipeline_config=_pipeline_config(force_new_logical_run=True),
            job_name="regular_ingest",
            initial_stage="regular_ingest_staging",
            selected_agreement_uuids=["agreement-2"],
        )

        assert retried_run is not None
        self.assertNotEqual(retried_run.logical_run_id, unrelated_run.logical_run_id)
        self.assertEqual(_status_for_run(db, unrelated_run.logical_run_id), LOGICAL_RUN_STATUS_ABANDONED)

    def test_active_scope_does_not_take_over_run_owned_by_live_dagster_run(self) -> None:
        db = _FakeDB()
        owner_run = start_or_resume_logical_run(
            cast(AssetExecutionContext, cast(object, SimpleNamespace(run_id="dagster-1"))),
            db=cast(DBResource, cast(object, db)),
            pipeline_config=_pipeline_config(),
            job_name="ingestion_cleanup_c",
            initial_stage="ingestion_cleanup_c_sections",
            selected_agreement_uuids=["agreement-1", "agreement-2"],
        )
        assert owner_run is not None

        log = FakeLog(allow=_LOG_LEVELS)
        other_context = SimpleNamespace(
            run_id="dagster-2",
            instance=_FakeInstance(finished_run_ids=set(), alive_run_ids={"dagster-1", "dagster-2"}),
            log=log,
        )
        scope = load_active_scope_for_job(
            cast(AssetExecutionContext, cast(object, other_context)),
            db=cast(DBResource, cast(object, db)),
            job_name="ingestion_cleanup_c",
            fallback_agreement_uuids=["agreement-9"],
        )

        self.assertEqual(scope, ["agreement-9"])
        self.assertEqual(_owner_for_run(db, owner_run.logical_run_id), "dagster-1")
        self.assertEqual(len(log.warnings), 1)

    def test_active_scope_adopts_run_whose_dagster_run_is_gone(self) -> None:
        db = _FakeDB()
        owner_run = start_or_resume_logical_run(
            cast(AssetExecutionContext, cast(object, SimpleNamespace(run_id="dagster-1"))),
            db=cast(DBResource, cast(object, db)),
            pipeline_config=_pipeline_config(),
            job_name="ingestion_cleanup_c",
            initial_stage="ingestion_cleanup_c_sections",
            selected_agreement_uuids=["agreement-1", "agreement-2"],
        )
        assert owner_run is not None

        other_context = SimpleNamespace(
            run_id="dagster-2",
            instance=_FakeInstance(finished_run_ids={"dagster-1"}, alive_run_ids={"dagster-2"}),
            log=FakeLog(allow=_LOG_LEVELS),
        )
        scope = load_active_scope_for_job(
            cast(AssetExecutionContext, cast(object, other_context)),
            db=cast(DBResource, cast(object, db)),
            job_name="ingestion_cleanup_c",
            fallback_agreement_uuids=["agreement-9"],
        )

        self.assertEqual(scope, ["agreement-1", "agreement-2"])
        self.assertEqual(_owner_for_run(db, owner_run.logical_run_id), "dagster-2")

    def test_every_asset_passes_context_to_stage_progress_helpers(self) -> None:
        helper_names = {
            "should_skip_managed_stage",
            "mark_logical_run_stage_completed",
            "load_active_logical_run",
            "run_managed_stage",
        }
        defs_dir = Path(__file__).resolve().parents[1] / "src" / "etl" / "defs"
        missing: list[str] = []
        call_count = 0
        for path in sorted(defs_dir.rglob("*.py")):
            for node in ast.walk(ast.parse(path.read_text())):
                if not isinstance(node, ast.Call):
                    continue
                func_name = (
                    node.func.id
                    if isinstance(node.func, ast.Name)
                    else node.func.attr
                    if isinstance(node.func, ast.Attribute)
                    else None
                )
                if func_name not in helper_names:
                    continue
                call_count += 1
                if not any(
                    keyword.arg == "context" and isinstance(keyword.value, ast.Name) and keyword.value.id == "context"
                    for keyword in node.keywords
                ):
                    missing.append(f"{path.name}:{node.lineno}")
        self.assertGreater(call_count, 0)
        self.assertEqual(missing, [])

    def test_stage_progress_helpers_leave_live_run_logical_run_alone(self) -> None:
        db = _FakeDB()
        owner_run = start_or_resume_logical_run(
            cast(AssetExecutionContext, cast(object, SimpleNamespace(run_id="dagster-1"))),
            db=cast(DBResource, cast(object, db)),
            pipeline_config=_pipeline_config(),
            job_name="ingestion_cleanup_c",
            initial_stage="ingestion_cleanup_c_sections",
            selected_agreement_uuids=["agreement-1"],
        )
        assert owner_run is not None
        mark_logical_run_stage_completed(
            context=cast(AssetExecutionContext, cast(object, SimpleNamespace(run_id="dagster-1"))),
            db=cast(DBResource, cast(object, db)),
            job_name="ingestion_cleanup_c",
            stage_name="ingestion_cleanup_c_sections",
        )

        other_context = cast(
            AssetExecutionContext,
            cast(
                object,
                SimpleNamespace(
                    run_id="dagster-2",
                    instance=_FakeInstance(finished_run_ids=set(), alive_run_ids={"dagster-1", "dagster-2"}),
                    log=FakeLog(allow=_LOG_LEVELS),
                ),
            ),
        )
        should_skip, _ = should_skip_managed_stage(
            context=other_context,
            db=cast(DBResource, cast(object, db)),
            job_name="ingestion_cleanup_c",
            stage_name="ingestion_cleanup_c_sections",
        )
        self.assertFalse(should_skip)
        self.assertIsNone(
            load_active_logical_run(
                context=other_context,
                db=cast(DBResource, cast(object, db)),
                job_name="ingestion_cleanup_c",
            )
        )
        mark_logical_run_stage_completed(
            context=other_context,
            db=cast(DBResource, cast(object, db)),
            job_name="ingestion_cleanup_c",
            stage_name="ingestion_cleanup_c_tax_module",
            complete_run=True,
        )

        owner_view = load_active_logical_run(db=cast(DBResource, cast(object, db)), job_name="ingestion_cleanup_c")
        assert owner_view is not None
        self.assertEqual(owner_view["logical_run_id"], owner_run.logical_run_id)
        self.assertEqual(owner_view["completed_stages"], ["ingestion_cleanup_c_sections"])
        self.assertEqual(_owner_for_run(db, owner_run.logical_run_id), "dagster-1")

    def test_retry_whose_first_step_only_records_completion_revives_logical_run(self) -> None:
        db = _FakeDB()
        original_run = start_or_resume_logical_run(
            cast(AssetExecutionContext, cast(object, SimpleNamespace(run_id="dagster-1"))),
            db=cast(DBResource, cast(object, db)),
            pipeline_config=_pipeline_config(),
            job_name="regular_ingest",
            initial_stage="regular_ingest_staging",
            selected_agreement_uuids=["agreement-1"],
        )
        assert original_run is not None
        mark_logical_run_failed(
            db=cast(DBResource, cast(object, db)),
            job_name="regular_ingest",
            stage_name="regular_ingest_reconcile_tags",
            dagster_run_id="dagster-1",
        )

        retry_context = _reexecution_context(
            "dagster-2",
            parent_run_id="dagster-1",
            root_run_id="dagster-1",
            instance=_FakeInstance(finished_run_ids={"dagster-1"}, alive_run_ids={"dagster-2"}),
        )
        mark_logical_run_stage_completed(
            context=cast(AssetExecutionContext, cast(object, retry_context)),
            db=cast(DBResource, cast(object, db)),
            job_name="regular_ingest",
            stage_name="regular_ingest_reconcile_tags",
        )

        active_run = load_active_logical_run(db=cast(DBResource, cast(object, db)), job_name="regular_ingest")
        assert active_run is not None
        self.assertEqual(active_run["logical_run_id"], original_run.logical_run_id)
        self.assertIn("regular_ingest_reconcile_tags", active_run["completed_stages"])
        self.assertEqual(_owner_for_run(db, original_run.logical_run_id), "dagster-2")

    def test_resume_prefers_retried_logical_run_over_one_further_along(self) -> None:
        db = _FakeDB()
        retried_run = start_or_resume_logical_run(
            cast(AssetExecutionContext, cast(object, SimpleNamespace(run_id="dagster-1"))),
            db=cast(DBResource, cast(object, db)),
            pipeline_config=_pipeline_config(),
            job_name="ingestion_cleanup_a",
            initial_stage="ingestion_cleanup_a_tagging",
            selected_agreement_uuids=["agreement-1"],
        )
        assert retried_run is not None
        mark_logical_run_failed(
            db=cast(DBResource, cast(object, db)),
            job_name="ingestion_cleanup_a",
            stage_name="ingestion_cleanup_a_tagging",
            dagster_run_id="dagster-1",
        )
        # A later, unrelated run of the job got further before failing.
        further_run = start_or_resume_logical_run(
            cast(AssetExecutionContext, cast(object, SimpleNamespace(run_id="dagster-other"))),
            db=cast(DBResource, cast(object, db)),
            pipeline_config=_pipeline_config(force_new_logical_run=True),
            job_name="ingestion_cleanup_a",
            initial_stage="ingestion_cleanup_a_tagging",
            selected_agreement_uuids=["agreement-2"],
        )
        assert further_run is not None
        # Re-mark the first run FAILED: force_new abandoned it above.
        with db.get_engine().begin() as conn:
            _ = conn.execute(
                text("UPDATE pipeline_job_runs SET status = :status WHERE logical_run_id = :id"),
                {"status": LOGICAL_RUN_STATUS_FAILED, "id": retried_run.logical_run_id},
            )
        mark_logical_run_stage_completed(
            context=cast(AssetExecutionContext, cast(object, SimpleNamespace(run_id="dagster-other"))),
            db=cast(DBResource, cast(object, db)),
            job_name="ingestion_cleanup_a",
            stage_name="ingestion_cleanup_a_post_repair_build_xml",
        )
        mark_logical_run_failed(
            db=cast(DBResource, cast(object, db)),
            job_name="ingestion_cleanup_a",
            stage_name="ingestion_cleanup_a_post_repair_verify_xml",
            dagster_run_id="dagster-other",
        )

        retry_context = _reexecution_context(
            "dagster-2",
            parent_run_id="dagster-1",
            root_run_id="dagster-1",
            instance=_FakeInstance(
                finished_run_ids={"dagster-1", "dagster-other"},
                alive_run_ids={"dagster-2"},
                root_run_ids={"dagster-other": "dagster-other"},
            ),
        )
        resumed_run = start_or_resume_logical_run(
            cast(AssetExecutionContext, cast(object, retry_context)),
            db=cast(DBResource, cast(object, db)),
            pipeline_config=_pipeline_config(),
            job_name="ingestion_cleanup_a",
            initial_stage="ingestion_cleanup_a_tagging",
            selected_agreement_uuids=["agreement-3"],
        )

        assert resumed_run is not None
        self.assertEqual(resumed_run.logical_run_id, retried_run.logical_run_id)

    def test_resume_refuses_to_start_beside_logical_run_of_live_dagster_run(self) -> None:
        db = _FakeDB()
        live_run = start_or_resume_logical_run(
            cast(AssetExecutionContext, cast(object, SimpleNamespace(run_id="dagster-1"))),
            db=cast(DBResource, cast(object, db)),
            pipeline_config=_pipeline_config(),
            job_name="ingestion_cleanup_b",
            initial_stage="ingestion_cleanup_b_ai_repair_enqueue",
            selected_agreement_uuids=["agreement-1"],
        )
        assert live_run is not None

        second_context = SimpleNamespace(
            run_id="dagster-2",
            instance=_FakeInstance(finished_run_ids=set(), alive_run_ids={"dagster-1", "dagster-2"}),
            log=FakeLog(allow=_LOG_LEVELS),
        )
        with self.assertRaisesRegex(RuntimeError, "terminate it in the Dagster UI"):
            _ = start_or_resume_logical_run(
                cast(AssetExecutionContext, cast(object, second_context)),
                db=cast(DBResource, cast(object, db)),
                pipeline_config=_pipeline_config(),
                job_name="ingestion_cleanup_b",
                initial_stage="ingestion_cleanup_b_ai_repair_enqueue",
                selected_agreement_uuids=["agreement-2"],
            )

        self.assertEqual(_owner_for_run(db, live_run.logical_run_id), "dagster-1")
        self.assertEqual(_status_for_run(db, live_run.logical_run_id), LOGICAL_RUN_STATUS_RUNNING)
        with db.get_engine().begin() as conn:
            run_count = conn.execute(text("SELECT COUNT(*) FROM pipeline_job_runs")).scalar()
        self.assertEqual(run_count, 1)

    def test_staging_scope_gets_own_logical_run_beside_concurrent_live_run(self) -> None:
        db = _FakeDB()
        instance = _FakeInstance(finished_run_ids=set(), alive_run_ids={"dagster-a", "dagster-b"})
        run_b_context = SimpleNamespace(run_id="dagster-b", instance=instance, log=FakeLog(allow=_LOG_LEVELS))
        # Run B's first staging call finds nothing to resume.
        self.assertIsNone(
            start_or_resume_logical_run(
                cast(AssetExecutionContext, cast(object, run_b_context)),
                db=cast(DBResource, cast(object, db)),
                pipeline_config=_pipeline_config(),
                job_name="regular_ingest",
                initial_stage="regular_ingest_staging",
                selected_agreement_uuids=[],
            )
        )
        # Meanwhile run A, also staging, records its logical run.
        run_a = start_or_resume_logical_run(
            cast(AssetExecutionContext, cast(object, SimpleNamespace(run_id="dagster-a", instance=instance))),
            db=cast(DBResource, cast(object, db)),
            pipeline_config=_pipeline_config(),
            job_name="regular_ingest",
            initial_stage="regular_ingest_staging",
            selected_agreement_uuids=["agreement-a"],
            start_beside_live_runs=True,
        )
        assert run_a is not None

        run_b = start_or_resume_logical_run(
            cast(AssetExecutionContext, cast(object, run_b_context)),
            db=cast(DBResource, cast(object, db)),
            pipeline_config=_pipeline_config(),
            job_name="regular_ingest",
            initial_stage="regular_ingest_staging",
            selected_agreement_uuids=["agreement-b"],
            start_beside_live_runs=True,
        )

        assert run_b is not None
        self.assertNotEqual(run_b.logical_run_id, run_a.logical_run_id)
        self.assertEqual(run_b.agreement_uuids, ["agreement-b"])
        self.assertEqual(_owner_for_run(db, run_a.logical_run_id), "dagster-a")

    def test_claim_does_not_overwrite_row_claimed_by_another_run_since_it_was_read(self) -> None:
        db = _FakeDB()
        orphan_run = start_or_resume_logical_run(
            cast(AssetExecutionContext, cast(object, SimpleNamespace(run_id="dagster-dead"))),
            db=cast(DBResource, cast(object, db)),
            pipeline_config=_pipeline_config(),
            job_name="ingestion_cleanup_c",
            initial_stage="ingestion_cleanup_c_sections",
            selected_agreement_uuids=["agreement-1"],
        )
        assert orphan_run is not None
        stale_read = {"logical_run_id": orphan_run.logical_run_id, "dagster_run_id": "dagster-dead"}
        with db.get_engine().begin() as conn:
            self.assertTrue(
                _claim_logical_run_row(conn, schema="pdx", logical_run=stale_read, dagster_run_id="dagster-2")
            )
            self.assertFalse(
                _claim_logical_run_row(conn, schema="pdx", logical_run=stale_read, dagster_run_id="dagster-3")
            )
        self.assertEqual(_owner_for_run(db, orphan_run.logical_run_id), "dagster-2")

    def test_start_resumes_failed_run_instead_of_starting_fresh(self) -> None:
        db = _FakeDB()
        first_context = SimpleNamespace(run_id="dagster-1")
        second_context = SimpleNamespace(run_id="dagster-2")

        first_run = start_or_resume_logical_run(
            cast(AssetExecutionContext, cast(object, first_context)),
            db=cast(DBResource, cast(object, db)),
            pipeline_config=_pipeline_config(),
            job_name="ingestion_cleanup_b",
            initial_stage="ingestion_cleanup_b_ai_repair_enqueue",
            selected_agreement_uuids=["agreement-1", "agreement-2"],
        )
        assert first_run is not None

        mark_logical_run_failed(
            db=cast(DBResource, cast(object, db)),
            job_name="ingestion_cleanup_b",
            stage_name="ingestion_cleanup_b_post_repair_verify_xml",
            dagster_run_id="dagster-1",
        )

        resumed_run = start_or_resume_logical_run(
            cast(AssetExecutionContext, cast(object, second_context)),
            db=cast(DBResource, cast(object, db)),
            pipeline_config=_pipeline_config(),
            job_name="ingestion_cleanup_b",
            initial_stage="ingestion_cleanup_b_ai_repair_enqueue",
            selected_agreement_uuids=["agreement-3"],
        )

        self.assertIsNotNone(resumed_run)
        assert resumed_run is not None
        self.assertTrue(resumed_run.resumed_existing)
        self.assertEqual(resumed_run.logical_run_id, first_run.logical_run_id)
        self.assertEqual(resumed_run.agreement_uuids, ["agreement-1", "agreement-2"])
        self.assertEqual(resumed_run.status, LOGICAL_RUN_STATUS_RUNNING)

        active_run = load_active_logical_run(
            db=cast(DBResource, cast(object, db)),
            job_name="ingestion_cleanup_b",
        )
        self.assertIsNotNone(active_run)
        assert active_run is not None
        self.assertEqual(active_run["logical_run_id"], first_run.logical_run_id)
        self.assertEqual(active_run["status"], LOGICAL_RUN_STATUS_RUNNING)

    def test_regular_ingest_staging_is_tracked_as_completed_stage(self) -> None:
        db = _FakeDB()
        context = SimpleNamespace(run_id="dagster-staging-1")

        logical_run = start_or_resume_logical_run(
            cast(AssetExecutionContext, cast(object, context)),
            db=cast(DBResource, cast(object, db)),
            pipeline_config=_pipeline_config(),
            job_name="regular_ingest",
            initial_stage="regular_ingest_staging",
            selected_agreement_uuids=["agreement-1"],
        )

        self.assertIsNotNone(logical_run)
        assert logical_run is not None
        self.assertEqual(MANAGED_JOB_STAGE_SEQUENCE["regular_ingest"][0], "regular_ingest_staging")

        mark_logical_run_stage_completed(
            db=cast(DBResource, cast(object, db)),
            job_name="regular_ingest",
            stage_name="regular_ingest_staging",
        )

        should_skip, current_stage = should_skip_managed_stage(
            db=cast(DBResource, cast(object, db)),
            job_name="regular_ingest",
            stage_name="regular_ingest_staging",
        )
        self.assertTrue(should_skip)
        self.assertEqual(current_stage, "regular_ingest_staging")

    def test_force_new_logical_run_abandons_failed_run_and_creates_new_one(self) -> None:
        db = _FakeDB()
        context = SimpleNamespace(run_id="dagster-1")

        first_run = start_or_resume_logical_run(
            cast(AssetExecutionContext, cast(object, context)),
            db=cast(DBResource, cast(object, db)),
            pipeline_config=_pipeline_config(),
            job_name="regular_ingest",
            initial_stage="regular_ingest_pre_processing",
            selected_agreement_uuids=["agreement-1"],
        )
        assert first_run is not None

        mark_logical_run_failed(
            db=cast(DBResource, cast(object, db)),
            job_name="regular_ingest",
            stage_name="regular_ingest_post_repair_verify_xml",
            dagster_run_id="dagster-1",
        )

        second_run = start_or_resume_logical_run(
            cast(AssetExecutionContext, cast(object, context)),
            db=cast(DBResource, cast(object, db)),
            pipeline_config=_pipeline_config(force_new_logical_run=True),
            job_name="regular_ingest",
            initial_stage="regular_ingest_pre_processing",
            selected_agreement_uuids=["agreement-2"],
        )

        self.assertIsNotNone(second_run)
        assert second_run is not None
        self.assertNotEqual(first_run.logical_run_id, second_run.logical_run_id)
        self.assertEqual(second_run.agreement_uuids, ["agreement-2"])

        with db.get_engine().begin() as conn:
            statuses = conn.execute(
                text(
                    """
                    SELECT logical_run_id, status
                    FROM pipeline_job_runs
                    WHERE job_name = :job_name
                    ORDER BY logical_run_id ASC
                    """
                ),
                {"job_name": "regular_ingest"},
            ).mappings().all()

        status_by_run_id = {str(row["logical_run_id"]): str(row["status"]) for row in statuses}
        self.assertEqual(status_by_run_id[first_run.logical_run_id], LOGICAL_RUN_STATUS_ABANDONED)
        self.assertEqual(status_by_run_id[second_run.logical_run_id], LOGICAL_RUN_STATUS_RUNNING)

    def test_mark_completed_updates_stage_and_final_status(self) -> None:
        db = _FakeDB()
        context = SimpleNamespace(run_id="dagster-1")

        logical_run = start_or_resume_logical_run(
            cast(AssetExecutionContext, cast(object, context)),
            db=cast(DBResource, cast(object, db)),
            pipeline_config=_pipeline_config(),
            job_name="ingestion_cleanup_a",
            initial_stage="ingestion_cleanup_a_tagging",
            selected_agreement_uuids=["agreement-1"],
        )
        self.assertIsNotNone(logical_run)

        mark_logical_run_stage_completed(
            db=cast(DBResource, cast(object, db)),
            job_name="ingestion_cleanup_a",
            stage_name="ingestion_cleanup_a_tx_metadata_web_search",
            complete_run=True,
        )

        active_run = load_active_logical_run(
            db=cast(DBResource, cast(object, db)),
            job_name="ingestion_cleanup_a",
        )
        self.assertIsNone(active_run)

        with db.get_engine().begin() as conn:
            final_row = conn.execute(
                text(
                    """
                    SELECT status, current_stage, finished_at, completed_stages_json
                    FROM pipeline_job_runs
                    WHERE job_name = :job_name
                    """
                ),
                {"job_name": "ingestion_cleanup_a"},
            ).mappings().first()

        self.assertIsNotNone(final_row)
        assert final_row is not None
        self.assertEqual(final_row["status"], LOGICAL_RUN_STATUS_COMPLETED)
        self.assertEqual(final_row["current_stage"], "ingestion_cleanup_a_tx_metadata_web_search")
        self.assertIsNotNone(final_row["finished_at"])
        self.assertEqual(final_row["completed_stages_json"], '["ingestion_cleanup_a_tx_metadata_web_search"]')

    def test_mark_failed_updates_status_and_stage_for_matching_dagster_run(self) -> None:
        db = _FakeDB()
        context = SimpleNamespace(run_id="dagster-1")

        logical_run = start_or_resume_logical_run(
            cast(AssetExecutionContext, cast(object, context)),
            db=cast(DBResource, cast(object, db)),
            pipeline_config=_pipeline_config(),
            job_name="ingestion_cleanup_b",
            initial_stage="ingestion_cleanup_b_ai_repair_enqueue",
            selected_agreement_uuids=["agreement-1"],
        )
        self.assertIsNotNone(logical_run)

        mark_logical_run_failed(
            db=cast(DBResource, cast(object, db)),
            job_name="ingestion_cleanup_b",
            stage_name="ingestion_cleanup_b_post_repair_verify_xml",
            dagster_run_id="dagster-1",
        )

        active_run = load_active_logical_run(
            db=cast(DBResource, cast(object, db)),
            job_name="ingestion_cleanup_b",
        )
        self.assertIsNone(active_run)

        with db.get_engine().begin() as conn:
            final_row = conn.execute(
                text(
                    """
                    SELECT status, current_stage, finished_at
                    , completed_stages_json
                    FROM pipeline_job_runs
                    WHERE job_name = :job_name
                    """
                ),
                {"job_name": "ingestion_cleanup_b"},
            ).mappings().first()

        self.assertIsNotNone(final_row)
        assert final_row is not None
        self.assertEqual(final_row["status"], LOGICAL_RUN_STATUS_FAILED)
        self.assertEqual(final_row["current_stage"], "ingestion_cleanup_b_post_repair_verify_xml")
        self.assertIsNotNone(final_row["finished_at"])
        self.assertEqual(final_row["completed_stages_json"], "[]")

    def test_normalize_managed_stage_name_handles_step_keys_and_asset_suffixes(self) -> None:
        self.assertEqual(
            normalize_managed_stage_name("05_14_ingestion_cleanup_b_post_repair_verify_xml"),
            "ingestion_cleanup_b_post_repair_verify_xml",
        )
        self.assertEqual(
            normalize_managed_stage_name("10_06_ingestion_cleanup_b_tx_metadata_web_search_asset"),
            "ingestion_cleanup_b_tx_metadata_web_search",
        )
        self.assertEqual(
            normalize_managed_stage_name("09_regular_ingest_taxonomy_gold_backfill_asset"),
            "regular_ingest_taxonomy_gold_backfill",
        )

    def test_managed_stage_sequences_include_xml_build_stages(self) -> None:
        self.assertIn("regular_ingest_build_xml", MANAGED_JOB_STAGE_SEQUENCE["regular_ingest"])
        self.assertIn("ingestion_cleanup_a_build_xml", MANAGED_JOB_STAGE_SEQUENCE["ingestion_cleanup_a"])
        self.assertIn("regular_ingest_verify_xml", MANAGED_JOB_STAGE_SEQUENCE["regular_ingest"])
        self.assertIn("ingestion_cleanup_a_verify_xml", MANAGED_JOB_STAGE_SEQUENCE["ingestion_cleanup_a"])
        self.assertEqual(MANAGED_JOB_STAGE_SEQUENCE["ingestion_cleanup_d"][0], "ingestion_cleanup_d_sections")

    def test_mark_completed_does_not_regress_managed_stage_progress(self) -> None:
        db = _FakeDB()
        context = SimpleNamespace(run_id="dagster-1")

        logical_run = start_or_resume_logical_run(
            cast(AssetExecutionContext, cast(object, context)),
            db=cast(DBResource, cast(object, db)),
            pipeline_config=_pipeline_config(),
            job_name="ingestion_cleanup_b",
            initial_stage="ingestion_cleanup_b_ai_repair_enqueue",
            selected_agreement_uuids=["agreement-1"],
        )
        self.assertIsNotNone(logical_run)

        mark_logical_run_stage_completed(
            db=cast(DBResource, cast(object, db)),
            job_name="ingestion_cleanup_b",
            stage_name="ingestion_cleanup_b_post_repair_verify_xml",
        )
        mark_logical_run_stage_completed(
            db=cast(DBResource, cast(object, db)),
            job_name="ingestion_cleanup_b",
            stage_name="ingestion_cleanup_b_ai_repair_enqueue",
        )

        active_run = load_active_logical_run(
            db=cast(DBResource, cast(object, db)),
            job_name="ingestion_cleanup_b",
        )
        self.assertIsNotNone(active_run)
        assert active_run is not None
        self.assertEqual(active_run["current_stage"], "ingestion_cleanup_b_post_repair_verify_xml")
        self.assertEqual(
            active_run["completed_stages"],
            ["ingestion_cleanup_b_ai_repair_enqueue", "ingestion_cleanup_b_post_repair_verify_xml"],
        )

    def test_should_skip_managed_stage_for_earlier_cleanup_b_stage_after_failure(self) -> None:
        db = _FakeDB()
        context = SimpleNamespace(run_id="dagster-1")

        logical_run = start_or_resume_logical_run(
            cast(AssetExecutionContext, cast(object, context)),
            db=cast(DBResource, cast(object, db)),
            pipeline_config=_pipeline_config(),
            job_name="ingestion_cleanup_b",
            initial_stage="ingestion_cleanup_b_ai_repair_enqueue",
            selected_agreement_uuids=["agreement-1"],
        )
        self.assertIsNotNone(logical_run)

        mark_logical_run_stage_completed(
            db=cast(DBResource, cast(object, db)),
            job_name="ingestion_cleanup_b",
            stage_name="ingestion_cleanup_b_ai_repair_enqueue",
        )
        mark_logical_run_failed(
            db=cast(DBResource, cast(object, db)),
            job_name="ingestion_cleanup_b",
            stage_name="ingestion_cleanup_b_post_repair_verify_xml",
            dagster_run_id="dagster-1",
        )
        _ = start_or_resume_logical_run(
            cast(AssetExecutionContext, cast(object, SimpleNamespace(run_id="dagster-2"))),
            db=cast(DBResource, cast(object, db)),
            pipeline_config=_pipeline_config(),
            job_name="ingestion_cleanup_b",
            initial_stage="ingestion_cleanup_b_ai_repair_enqueue",
            selected_agreement_uuids=["agreement-2"],
        )

        should_skip_enqueue, current_stage_enqueue = should_skip_managed_stage(
            db=cast(DBResource, cast(object, db)),
            job_name="ingestion_cleanup_b",
            stage_name="ingestion_cleanup_b_ai_repair_enqueue",
        )
        self.assertTrue(should_skip_enqueue)
        self.assertEqual(current_stage_enqueue, "ingestion_cleanup_b_post_repair_verify_xml")

        should_skip_verify, current_stage_verify = should_skip_managed_stage(
            db=cast(DBResource, cast(object, db)),
            job_name="ingestion_cleanup_b",
            stage_name="ingestion_cleanup_b_post_repair_verify_xml",
        )
        self.assertFalse(should_skip_verify)
        self.assertEqual(current_stage_verify, "ingestion_cleanup_b_post_repair_verify_xml")

    def test_should_not_skip_uncompleted_parallel_branch_stage(self) -> None:
        db = _FakeDB()
        context = SimpleNamespace(run_id="dagster-1")

        logical_run = start_or_resume_logical_run(
            cast(AssetExecutionContext, cast(object, context)),
            db=cast(DBResource, cast(object, db)),
            pipeline_config=_pipeline_config(),
            job_name="regular_ingest",
            initial_stage="regular_ingest_pre_processing",
            selected_agreement_uuids=["agreement-1"],
        )
        self.assertIsNotNone(logical_run)

        mark_logical_run_stage_completed(
            db=cast(DBResource, cast(object, db)),
            job_name="regular_ingest",
            stage_name="regular_ingest_sections_from_fresh_xml",
        )

        should_skip_fresh, current_stage_fresh = should_skip_managed_stage(
            db=cast(DBResource, cast(object, db)),
            job_name="regular_ingest",
            stage_name="regular_ingest_sections_from_fresh_xml",
        )
        self.assertTrue(should_skip_fresh)
        self.assertEqual(current_stage_fresh, "regular_ingest_sections_from_fresh_xml")

        should_skip_repair, current_stage_repair = should_skip_managed_stage(
            db=cast(DBResource, cast(object, db)),
            job_name="regular_ingest",
            stage_name="regular_ingest_sections_from_repair_xml",
        )
        self.assertFalse(should_skip_repair)
        self.assertEqual(current_stage_repair, "regular_ingest_sections_from_fresh_xml")

    def test_should_skip_earlier_stage_for_legacy_run_without_completed_stage_history(self) -> None:
        db = _FakeDB()
        context = SimpleNamespace(run_id="dagster-legacy-1")

        logical_run = start_or_resume_logical_run(
            cast(AssetExecutionContext, cast(object, context)),
            db=cast(DBResource, cast(object, db)),
            pipeline_config=_pipeline_config(),
            job_name="regular_ingest",
            initial_stage="regular_ingest_pre_processing",
            selected_agreement_uuids=["agreement-1"],
        )
        self.assertIsNotNone(logical_run)

        mark_logical_run_failed(
            db=cast(DBResource, cast(object, db)),
            job_name="regular_ingest",
            stage_name="regular_ingest_tx_metadata_offline",
            dagster_run_id="dagster-legacy-1",
        )
        _ = start_or_resume_logical_run(
            cast(AssetExecutionContext, cast(object, SimpleNamespace(run_id="dagster-legacy-2"))),
            db=cast(DBResource, cast(object, db)),
            pipeline_config=_pipeline_config(),
            job_name="regular_ingest",
            initial_stage="regular_ingest_staging",
            selected_agreement_uuids=[],
        )

        should_skip_staging, current_stage_staging = should_skip_managed_stage(
            db=cast(DBResource, cast(object, db)),
            job_name="regular_ingest",
            stage_name="regular_ingest_staging",
        )
        self.assertTrue(should_skip_staging)
        self.assertEqual(current_stage_staging, "regular_ingest_tx_metadata_offline")

        should_skip_current, current_stage_current = should_skip_managed_stage(
            db=cast(DBResource, cast(object, db)),
            job_name="regular_ingest",
            stage_name="regular_ingest_tx_metadata_offline",
        )
        self.assertFalse(should_skip_current)
        self.assertEqual(current_stage_current, "regular_ingest_tx_metadata_offline")


class RunManagedStageTests(unittest.TestCase):
    def _start_run(self, db: _FakeDB) -> SimpleNamespace:
        context = SimpleNamespace(run_id="dagster-1", log=FakeLog(allow=_LOG_LEVELS))
        _ = start_or_resume_logical_run(
            cast(AssetExecutionContext, cast(object, context)),
            db=cast(DBResource, cast(object, db)),
            pipeline_config=_pipeline_config(),
            job_name="regular_ingest",
            initial_stage="regular_ingest_tagging",
            selected_agreement_uuids=["agreement-1"],
        )
        return context

    def _completed_stages(self, db: _FakeDB) -> list[str]:
        active_run = load_active_logical_run(db=cast(DBResource, cast(object, db)), job_name="regular_ingest")
        assert active_run is not None
        return list(active_run["completed_stages"])

    def _run(
        self,
        db: _FakeDB,
        context: SimpleNamespace,
        *,
        skip_if_completed: bool,
        body_calls: list[str],
        fail: bool = False,
    ) -> list[str]:
        def _body() -> list[str]:
            body_calls.append("body")
            if fail:
                raise RuntimeError("body failed")
            return ["processed"]

        return run_managed_stage(
            context=cast(AssetExecutionContext, cast(object, context)),
            db=cast(DBResource, cast(object, db)),
            job_name="regular_ingest",
            stage_name="regular_ingest_tagging",
            log_prefix="tagging_test",
            skip_if_completed=skip_if_completed,
            skip_value=["skipped"],
            body=_body,
        )

    def test_runs_body_then_marks_stage_completed(self) -> None:
        db = _FakeDB()
        context = self._start_run(db)
        body_calls: list[str] = []

        result = self._run(db, context, skip_if_completed=True, body_calls=body_calls)

        self.assertEqual(result, ["processed"])
        self.assertEqual(body_calls, ["body"])
        self.assertIn("regular_ingest_tagging", self._completed_stages(db))

    def test_skips_completed_stage_and_returns_skip_value(self) -> None:
        db = _FakeDB()
        context = self._start_run(db)
        body_calls: list[str] = []
        _ = self._run(db, context, skip_if_completed=True, body_calls=body_calls)

        result = self._run(db, context, skip_if_completed=True, body_calls=body_calls)

        self.assertEqual(result, ["skipped"])
        self.assertEqual(body_calls, ["body"])
        self.assertEqual(
            cast(FakeLog, context.log).infos[-1],
            "tagging_test: skipping because logical run already reached regular_ingest_tagging.",
        )

    def test_failing_body_leaves_stage_open(self) -> None:
        db = _FakeDB()
        context = self._start_run(db)
        body_calls: list[str] = []

        with self.assertRaisesRegex(RuntimeError, "body failed"):
            _ = self._run(db, context, skip_if_completed=True, body_calls=body_calls, fail=True)

        self.assertNotIn("regular_ingest_tagging", self._completed_stages(db))

    def test_without_skip_guard_body_runs_for_completed_stage(self) -> None:
        db = _FakeDB()
        context = self._start_run(db)
        body_calls: list[str] = []
        _ = self._run(db, context, skip_if_completed=True, body_calls=body_calls)

        result = self._run(db, context, skip_if_completed=False, body_calls=body_calls)

        self.assertEqual(result, ["processed"])
        self.assertEqual(body_calls, ["body", "body"])

    def test_runs_body_when_no_logical_run_is_active(self) -> None:
        db = _FakeDB()
        context = SimpleNamespace(run_id="dagster-1", log=FakeLog(allow=_LOG_LEVELS))
        body_calls: list[str] = []

        result = self._run(db, context, skip_if_completed=True, body_calls=body_calls)

        self.assertEqual(result, ["processed"])
        self.assertEqual(body_calls, ["body"])


class InsertAgreementScopeTests(unittest.TestCase):
    def _insert(self, db: _FakeDB, agreement_uuids: list[str]) -> list[tuple[int, int]]:
        statements: list[tuple[int, int]] = []

        def _record(_conn: object, _cursor: object, statement: str, parameters: object, _context: object, executemany: bool) -> None:
            if "pipeline_job_run_agreements" in statement:
                statements.append((int(executemany), len(cast(list[object], parameters)) if executemany else 1))

        engine = db.get_engine()
        event.listen(engine, "before_cursor_execute", _record)
        try:
            with engine.begin() as conn:
                _insert_agreement_scope(conn, schema="pdx", logical_run_id="run-1", agreement_uuids=agreement_uuids)
        finally:
            event.remove(engine, "before_cursor_execute", _record)
        return statements

    def _rows(self, db: _FakeDB) -> list[tuple[str, int]]:
        with db.get_engine().begin() as conn:
            return [
                (str(row[0]), int(row[1]))
                for row in conn.execute(
                    text(
                        "SELECT agreement_uuid, scope_position FROM pipeline_job_run_agreements "
                        "WHERE logical_run_id = 'run-1' ORDER BY scope_position"
                    )
                ).all()
            ]

    def test_large_scope_is_inserted_in_chunks_of_one_thousand(self) -> None:
        db = _FakeDB()
        agreement_uuids = [f"agreement-{idx:05d}" for idx in range(2_501)]
        # A repeated uuid keeps its first position, as one INSERT per row did.
        agreement_uuids.insert(1_500, "agreement-00007")

        statements = self._insert(db, agreement_uuids)

        self.assertEqual(statements, [(1, 1_000), (1, 1_000), (1, 502)])
        rows = self._rows(db)
        self.assertEqual(len(rows), 2_501)
        self.assertEqual(rows[7], ("agreement-00007", 7))
        self.assertEqual(rows[-1], ("agreement-02500", 2_501))

    def test_empty_scope_runs_no_insert(self) -> None:
        db = _FakeDB()

        self.assertEqual(self._insert(db, []), [])
        self.assertEqual(self._rows(db), [])


class CompletedStagesColumnTests(unittest.TestCase):
    def test_every_entry_point_fails_fast_without_the_completed_stages_column(self) -> None:
        db = _FakeDB()
        with db.get_engine().begin() as conn:
            _ = conn.execute(text("ALTER TABLE pipeline_job_runs DROP COLUMN completed_stages_json"))
        typed_db = cast(DBResource, cast(object, db))
        context = cast(AssetExecutionContext, cast(object, SimpleNamespace(run_id="dagster-1")))
        calls = {
            "start": lambda: start_or_resume_logical_run(
                context,
                db=typed_db,
                pipeline_config=_pipeline_config(),
                job_name="ingestion_cleanup_a",
                initial_stage="ingestion_cleanup_a_tagging",
                selected_agreement_uuids=["agreement-1"],
            ),
            "load": lambda: load_active_logical_run(db=typed_db, job_name="ingestion_cleanup_a"),
            "scope": lambda: load_active_scope_for_job(
                context, db=typed_db, job_name="ingestion_cleanup_a", fallback_agreement_uuids=[]
            ),
            "mark": lambda: mark_logical_run_stage_completed(
                db=typed_db, job_name="ingestion_cleanup_a", stage_name="ingestion_cleanup_a_tagging"
            ),
            "fail": lambda: mark_logical_run_failed(
                db=typed_db, job_name="ingestion_cleanup_a", stage_name="ingestion_cleanup_a_tagging"
            ),
        }
        for name, call in calls.items():
            with self.subTest(name), self.assertRaisesRegex(
                RuntimeError,
                r"pipeline_job_runs has no completed_stages_json column\. "
                + r"Apply etl/sql/migrations/20260409_pipeline_job_run_completed_stages\.sql",
            ):
                _ = call()
        with db.get_engine().begin() as conn:
            self.assertEqual(conn.execute(text("SELECT COUNT(*) FROM pipeline_job_runs")).scalar(), 0)


if __name__ == "__main__":
    _ = unittest.main()
