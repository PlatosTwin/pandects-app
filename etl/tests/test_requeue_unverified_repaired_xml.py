"""ingestion_cleanup_b re-queues repaired XML left without a verify result, once per XML version."""
# pyright: reportAny=false, reportPrivateUsage=false, reportUnknownMemberType=false, reportUnknownArgumentType=false

from __future__ import annotations

import json
import sqlite3
import unittest
from contextlib import ExitStack
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import MagicMock, patch

from dagster import AssetExecutionContext
from sqlalchemy import create_engine, event, text
from sqlalchemy.engine import Engine
from sqlalchemy.pool import StaticPool

from etl.defs.d_ai_repair_asset import (
    _mark_unverified_repaired_xml_requeued,
    _select_unverified_repaired_xml_for_requeue,
    ingestion_cleanup_b_ai_repair_enqueue_asset,
)
from etl.defs.f_xml_asset import _set_xml_status_with_reasons
from etl.defs.f_xml_repair_cycle_asset import ingestion_cleanup_b_post_repair_verify_xml_asset
from etl.defs.resources import DBResource, PipelineConfig
from etl.utils.logical_job_runs import (
    LOGICAL_RUN_STATUS_ABANDONED,
    LOGICAL_RUN_STATUS_COMPLETED,
    LOGICAL_RUN_STATUS_FAILED,
    LOGICAL_RUN_STATUS_RUNNING,
)
from etl.utils.pipeline_state_sql import (
    XML_REASON_VERIFY_REQUEUED,
    canonical_components_cte_sql,
    canonical_unverified_repaired_xml_requeue_sql,
)

_XML_BUILT_AT = "2026-12-01 00:00:00"
_TAGS_BEFORE = "2026-11-30 00:00:00"
_TAGS_AFTER = "2026-12-02 00:00:00"

# Eligible: repaired, latest XML status NULL, never re-queued at this version.
STUCK = "agr-1-stuck"
DONE_RUNS = "agr-2-done-runs"  # also in a COMPLETED and an ABANDONED run, which hold nothing
OLD_MARK = "agr-3-old-mark"  # re-queued once at an older XML version: the new version gets its own try
ELIGIBLE = [(STUCK, 3), (DONE_RUNS, 3), (OLD_MARK, 3)]

# Not eligible.
MARKED = "agr-4-marked"  # already re-queued at its current version
FRESH_NULL = "agr-5-fresh-null"  # never repaired: the fresh build queue handles it
STALE = "agr-6-stale"  # body tags newer than the XML: the fresh build queue rebuilds it
INVALID = "agr-7-invalid"
VERIFIED = "agr-8-verified"
HELD_RUNNING = "agr-9-held-running"  # in a RUNNING logical run: its batch may be in flight
HELD_FAILED = "agr-10-held-failed"  # in a FAILED logical run, which can resume
REJECTED = "agr-11-rejected"  # agreements.status = 'invalid': out of the pipeline

_DAGSTER_RUN_ID = "dagster-run-1"


class _FakeLog:
    def __init__(self) -> None:
        self.messages: list[str] = []

    def info(self, msg: str, *args: object) -> None:
        self.messages.append(msg % args if args else msg)

    def warning(self, msg: str, *args: object) -> None:
        self.messages.append(msg % args if args else msg)


class _BatchSent(Exception):
    pass


def _year(value: object) -> int | None:
    return None if value is None else int(str(value)[:4])


def _mariadb_to_sqlite(
    _conn: object,
    _cursor: object,
    statement: str,
    parameters: object,
    _context: object,
    _executemany: bool,
) -> tuple[str, object]:
    return statement.replace("<=>", " IS "), parameters


def _engine() -> Engine:
    engine = create_engine("sqlite://", poolclass=StaticPool)

    @event.listens_for(engine, "connect")
    def _on_connect(dbapi_conn: sqlite3.Connection, _record: object) -> None:
        dbapi_conn.create_function("YEAR", 1, _year)
        dbapi_conn.create_function("UTC_TIMESTAMP", 0, lambda: "2026-12-14 00:00:00")
        _ = dbapi_conn.execute("ATTACH DATABASE ':memory:' AS pdx")

    event.listen(engine, "before_cursor_execute", _mariadb_to_sqlite, retval=True)
    with engine.begin() as conn:
        for statement in (
            """CREATE TABLE pipeline_job_runs (
                logical_run_id TEXT PRIMARY KEY, job_name TEXT NOT NULL, status TEXT NOT NULL,
                current_stage TEXT NULL, completed_stages_json TEXT NULL, dagster_run_id TEXT NULL,
                config_json TEXT NULL, scope_size INTEGER NOT NULL,
                started_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP, finished_at TEXT NULL)""",
            """CREATE TABLE pipeline_job_run_agreements (
                logical_run_id TEXT NOT NULL, agreement_uuid TEXT NOT NULL, scope_position INTEGER NOT NULL,
                PRIMARY KEY (logical_run_id, agreement_uuid))""",
            """CREATE TABLE pdx.agreements (
                agreement_uuid TEXT PRIMARY KEY, filing_date TEXT, source TEXT, status TEXT, paginated INTEGER)""",
            """CREATE TABLE pdx.pages (
                page_uuid TEXT PRIMARY KEY, agreement_uuid TEXT, gold_label TEXT, source_page_type TEXT,
                review_flag INTEGER)""",
            "CREATE TABLE pdx.tagged_outputs (page_uuid TEXT PRIMARY KEY, updated_date TEXT)",
            """CREATE TABLE pdx.xml (
                agreement_uuid TEXT, version INTEGER, created_date TEXT, status TEXT, status_source TEXT,
                status_reason_code TEXT, status_reason_detail TEXT, ai_repair_attempted INTEGER,
                latest INTEGER, xml TEXT, PRIMARY KEY (agreement_uuid, version))""",
            "CREATE TABLE pdx.sections (section_uuid TEXT PRIMARY KEY, agreement_uuid TEXT, xml_version INTEGER)",
            """CREATE TABLE pdx.xml_status_reasons (
                id INTEGER PRIMARY KEY, agreement_uuid TEXT, xml_version INTEGER, reason_code TEXT,
                reason_detail TEXT, page_uuid TEXT, created_at TEXT)""",
            """CREATE TABLE pdx.xml_verify_batches (
                batch_id TEXT PRIMARY KEY, status TEXT, input_file_id TEXT, output_file_id TEXT,
                error_file_id TEXT, completion_window TEXT, request_total INTEGER, batch_scope TEXT,
                batch_key TEXT, pulled INTEGER, created_at TEXT)""",
        ):
            _ = conn.execute(text(statement))
    _seed(engine)
    return engine


def _agreement(
    engine: Engine,
    uuid: str,
    *,
    version: int,
    status: str | None,
    attempted: int,
    tagged_at: str = _TAGS_BEFORE,
    agreement_status: str = "verified",
) -> None:
    with engine.begin() as conn:
        _ = conn.execute(
            text("INSERT INTO pdx.agreements VALUES (:u, '2026-01-01', 'edgar', :s, 1)"),
            {"u": uuid, "s": agreement_status},
        )
        _ = conn.execute(
            text("INSERT INTO pdx.pages VALUES (:p, :u, NULL, 'body', 0)"), {"p": f"{uuid}-page", "u": uuid}
        )
        _ = conn.execute(text("INSERT INTO pdx.tagged_outputs VALUES (:p, :t)"), {"p": f"{uuid}-page", "t": tagged_at})
        _ = conn.execute(
            text(
                "INSERT INTO pdx.xml (agreement_uuid, version, created_date, status, ai_repair_attempted, latest, xml) "
                + "VALUES (:u, :v, :c, :s, :a, 1, :x)"
            ),
            {
                "u": uuid,
                "v": version,
                "c": _XML_BUILT_AT,
                "s": status,
                "a": attempted,
                "x": f'<document id="{uuid}"><article title="ARTICLE I"/></document>',
            },
        )


def _marker(engine: Engine, uuid: str, version: int) -> None:
    with engine.begin() as conn:
        _ = conn.execute(
            text(
                "INSERT INTO pdx.xml_status_reasons (agreement_uuid, xml_version, reason_code, reason_detail, page_uuid) "
                + "VALUES (:u, :v, :c, 'earlier run', NULL)"
            ),
            {"u": uuid, "v": version, "c": XML_REASON_VERIFY_REQUEUED},
        )


def _logical_run(engine: Engine, run_id: str, *, job_name: str, status: str, scope: list[str]) -> None:
    with engine.begin() as conn:
        _ = conn.execute(
            text(
                "INSERT INTO pipeline_job_runs (logical_run_id, job_name, status, completed_stages_json, scope_size) "
                + "VALUES (:r, :j, :s, '[]', :n)"
            ),
            {"r": run_id, "j": job_name, "s": status, "n": len(scope)},
        )
        for position, uuid in enumerate(scope):
            _ = conn.execute(
                text("INSERT INTO pipeline_job_run_agreements VALUES (:r, :u, :p)"),
                {"r": run_id, "u": uuid, "p": position},
            )


def _seed(engine: Engine) -> None:
    for uuid, _version in ELIGIBLE:
        _agreement(engine, uuid, version=3, status=None, attempted=1)
    _marker(engine, OLD_MARK, 2)
    _agreement(engine, MARKED, version=2, status=None, attempted=1)
    _marker(engine, MARKED, 2)
    _agreement(engine, FRESH_NULL, version=1, status=None, attempted=0)
    _agreement(engine, STALE, version=2, status=None, attempted=1, tagged_at=_TAGS_AFTER)
    _agreement(engine, INVALID, version=2, status="invalid", attempted=1)
    _agreement(engine, VERIFIED, version=2, status="verified", attempted=1)
    _agreement(engine, HELD_RUNNING, version=2, status=None, attempted=1)
    _agreement(engine, HELD_FAILED, version=2, status=None, attempted=1)
    _agreement(engine, REJECTED, version=2, status=None, attempted=1, agreement_status="invalid")
    _logical_run(engine, "run-running", job_name="regular_ingest", status=LOGICAL_RUN_STATUS_RUNNING, scope=[HELD_RUNNING])
    _logical_run(engine, "run-failed", job_name="ingestion_cleanup_a", status=LOGICAL_RUN_STATUS_FAILED, scope=[HELD_FAILED])
    _logical_run(engine, "run-done", job_name="ingestion_cleanup_b", status=LOGICAL_RUN_STATUS_COMPLETED, scope=[DONE_RUNS])
    _logical_run(engine, "run-gone", job_name="ingestion_cleanup_b", status=LOGICAL_RUN_STATUS_ABANDONED, scope=[DONE_RUNS])


def _markers(engine: Engine) -> list[tuple[str, int]]:
    with engine.begin() as conn:
        rows = conn.execute(
            text(
                "SELECT agreement_uuid, xml_version FROM pdx.xml_status_reasons WHERE reason_code = :c "
                + "ORDER BY agreement_uuid, xml_version"
            ),
            {"c": XML_REASON_VERIFY_REQUEUED},
        ).fetchall()
    return [(str(row[0]), int(row[1])) for row in rows]


def _cleanup_b_runs(engine: Engine) -> list[tuple[str, list[str]]]:
    with engine.begin() as conn:
        runs = conn.execute(
            text(
                "SELECT logical_run_id, status FROM pipeline_job_runs WHERE job_name = 'ingestion_cleanup_b' "
                + "AND status IN ('RUNNING', 'FAILED') ORDER BY logical_run_id"
            )
        ).fetchall()
        out: list[tuple[str, list[str]]] = []
        for run in runs:
            scope = conn.execute(
                text(
                    "SELECT agreement_uuid FROM pipeline_job_run_agreements WHERE logical_run_id = :r "
                    + "ORDER BY scope_position"
                ),
                {"r": run[0]},
            ).scalars().all()
            out.append((str(run[1]), [str(u) for u in scope]))
    return out


class RequeueUnverifiedRepairedXmlTests(unittest.TestCase):
    def setUp(self) -> None:
        self.engine = _engine()
        engine = self.engine
        self.db = cast(DBResource, cast(object, SimpleNamespace(database="pdx", get_engine=lambda: engine)))
        self.log = _FakeLog()
        self.context = cast(
            AssetExecutionContext, cast(object, SimpleNamespace(log=self.log, run_id=_DAGSTER_RUN_ID))
        )

    def _select(self, batch_size: int = 10, **config: Any) -> list[tuple[str, int]]:
        with patch("etl.defs.d_ai_repair_asset.assert_tables_exist", return_value=None):
            return _select_unverified_repaired_xml_for_requeue(
                self.context, self.db, PipelineConfig(xml_agreement_batch_size=batch_size, **config)
            )

    def _enqueue(self, config: PipelineConfig) -> object:
        with ExitStack() as stack:
            _ = stack.enter_context(patch("etl.defs.d_ai_repair_asset.assert_tables_exist", return_value=None))
            _ = stack.enter_context(patch("etl.defs.d_ai_repair_asset._select_ai_repair_scope", return_value=[]))
            _ = stack.enter_context(
                patch("etl.defs.d_ai_repair_asset._enqueue_ai_repair_for_agreements", return_value=[])
            )
            enqueue_fn = getattr(ingestion_cleanup_b_ai_repair_enqueue_asset.op.compute_fn, "decorated_fn")
            return enqueue_fn(self.context, self.db, config)

    def test_selects_each_eligible_row_and_nothing_else(self) -> None:
        self.assertEqual(self._select(), ELIGIBLE)
        self.assertTrue(
            any("never re-queued=5, held by unfinished logical runs=2, re-queued now=3" in m for m in self.log.messages)
        )

    def test_selection_is_bounded_by_the_xml_batch_size(self) -> None:
        self.assertEqual(self._select(batch_size=2), ELIGIBLE[:2])

    def test_an_unpulled_repair_verify_batch_blocks_the_requeue(self) -> None:
        with self.engine.begin() as conn:
            _ = conn.execute(
                text(
                    "INSERT INTO pdx.xml_verify_batches (batch_id, status, batch_scope, batch_key, pulled, created_at, "
                    + "completion_window, request_total) VALUES "
                    + "('batch-default', 'in_progress', 'default', 'k1', 0, '2026-12-13 12:00:00', '24h', 1), "
                    + "('batch-pulled', 'completed', 'repair', 'k2', 1, '2026-12-13 12:00:00', '24h', 1), "
                    # Unpulled, but created 30h 1s before UTC_TIMESTAMP(): past the window and margin.
                    + "('batch-abandoned', 'in_progress', 'repair', 'k4', 0, '2026-12-12 17:59:59', '24h', 1)"
                )
            )
        self.assertEqual(self._select(), ELIGIBLE)

        with self.engine.begin() as conn:
            _ = conn.execute(
                text(
                    "INSERT INTO pdx.xml_verify_batches (batch_id, status, batch_scope, batch_key, pulled, created_at, "
                    + "completion_window, request_total) VALUES "
                    # Created exactly 30h before UTC_TIMESTAMP(): still counted as in flight.
                    + "('batch-in-flight', 'in_progress', 'repair', 'k3', 0, '2026-12-12 18:00:00', '24h', 1)"
                )
            )
        self.assertEqual(self._select(), [])
        self.assertTrue(
            any("repair verify batch batch-in-flight may still be in flight" in m for m in self.log.messages)
        )

    def test_a_new_cleanup_b_run_takes_each_row_once(self) -> None:
        config = PipelineConfig(xml_agreement_batch_size=10)
        _ = self._enqueue(config)

        runs = _cleanup_b_runs(self.engine)
        self.assertEqual(runs, [(LOGICAL_RUN_STATUS_RUNNING, [uuid for uuid, _ in ELIGIBLE])])
        self.assertEqual(_markers(self.engine), sorted([*ELIGIBLE, (MARKED, 2), (OLD_MARK, 2)]))

        # While that run is unfinished, its rows are held even without their marker.
        with self.engine.begin() as conn:
            _ = conn.execute(
                text("DELETE FROM pdx.xml_status_reasons WHERE xml_version = 3 AND reason_code = :c"),
                {"c": XML_REASON_VERIFY_REQUEUED},
            )
        self.assertEqual(self._select(resume_logical_runs=False), [])
        _marker(self.engine, STUCK, 3)
        _marker(self.engine, DONE_RUNS, 3)
        _marker(self.engine, OLD_MARK, 3)

        # Once the run is finished and the rows are still NULL, they are not taken again.
        with self.engine.begin() as conn:
            _ = conn.execute(text("UPDATE pipeline_job_runs SET status = 'COMPLETED' WHERE job_name = 'ingestion_cleanup_b'"))
        self.assertEqual(self._select(), [])
        markers_before = _markers(self.engine)
        _ = self._enqueue(config)
        self.assertEqual(_cleanup_b_runs(self.engine), [])
        self.assertEqual(_markers(self.engine), markers_before)

    def test_a_resumed_cleanup_b_run_keeps_its_scope_and_marks_nothing(self) -> None:
        _logical_run(
            self.engine, "run-resumable", job_name="ingestion_cleanup_b", status=LOGICAL_RUN_STATUS_FAILED, scope=[INVALID]
        )
        _ = self._enqueue(PipelineConfig(xml_agreement_batch_size=10))

        self.assertEqual(_cleanup_b_runs(self.engine), [(LOGICAL_RUN_STATUS_RUNNING, [INVALID])])
        self.assertEqual(_markers(self.engine), [(OLD_MARK, 2), (MARKED, 2)])

    def test_the_cleanup_b_verify_stage_sends_the_requeued_rows(self) -> None:
        config = PipelineConfig(xml_agreement_batch_size=10, xml_enable_llm_verification=True)
        _ = self._enqueue(config)

        uploaded: list[str] = []

        def _upload(*, purpose: str, file: object) -> None:
            del purpose
            uploaded.append(getattr(file, "getvalue")().decode("utf-8"))
            raise _BatchSent

        client = MagicMock()
        client.files.create.side_effect = _upload
        module = "etl.defs.f_xml_repair_cycle_asset"
        with ExitStack() as stack:
            _ = stack.enter_context(patch(f"{module}._oai_client", return_value=client))
            _ = stack.enter_context(patch(f"{module}.assert_tables_exist", return_value=None))
            _ = stack.enter_context(patch("etl.defs.xml_verify_flow.find_hard_rule_violations", return_value=[]))
            verify_fn = getattr(ingestion_cleanup_b_post_repair_verify_xml_asset.op.compute_fn, "decorated_fn")
            with self.assertRaises(_BatchSent):
                verify_fn(self.context, self.db, config, [])

        custom_ids = sorted(json.loads(line)["custom_id"] for line in uploaded[0].splitlines())
        self.assertEqual(custom_ids, [f"{uuid}|{version}" for uuid, version in ELIGIBLE])

    def test_the_marker_is_written_only_while_the_status_is_still_null(self) -> None:
        with self.engine.begin() as conn:
            _ = conn.execute(
                text(
                    "INSERT INTO pdx.xml (agreement_uuid, version, created_date, status, ai_repair_attempted, latest) "
                    + "VALUES (:u, 2, '2026-11-01 00:00:00', NULL, 1, 0)"
                ),
                {"u": DONE_RUNS},
            )
        marked = _mark_unverified_repaired_xml_requeued(
            self.context,
            self.db,
            rows=[(STUCK, 3), (VERIFIED, 2), (INVALID, 2), (DONE_RUNS, 2)],
            logical_run_id="run-x",
        )

        self.assertEqual(marked, 1)
        self.assertEqual(_markers(self.engine), [(STUCK, 3), (OLD_MARK, 2), (MARKED, 2)])

    def test_nothing_is_selected_while_resume_mode_will_continue_an_unfinished_cleanup_b_run(self) -> None:
        _logical_run(
            self.engine, "run-resumable", job_name="ingestion_cleanup_b", status=LOGICAL_RUN_STATUS_FAILED, scope=[INVALID]
        )
        self.assertEqual(self._select(), [])
        self.assertEqual(self._select(force_new_logical_run=True), ELIGIBLE)
        self.assertEqual(self._select(resume_logical_runs=False), ELIGIBLE)

    def test_the_direct_query_applies_the_gates_of_the_components_cte(self) -> None:
        cte_sql = (
            canonical_components_cte_sql("pdx")
            + """
            SELECT s.agreement_uuid, s.latest_xml_version
            FROM state_components s
            WHERE s.has_latest_xml = 1
              AND s.latest_xml_status IS NULL
              AND s.latest_xml_ai_repair_attempted = 1
              AND s.has_stale_body_tags = 0
              AND NOT EXISTS (
                SELECT 1 FROM pdx.xml_status_reasons r
                WHERE r.agreement_uuid = s.agreement_uuid
                  AND r.xml_version = s.latest_xml_version
                  AND r.reason_code = 'verify_requeued')
            ORDER BY s.agreement_uuid
            """
        )
        with self.engine.begin() as conn:
            direct = [tuple(row) for row in conn.execute(text(canonical_unverified_repaired_xml_requeue_sql("pdx")))]
            via_cte = [tuple(row) for row in conn.execute(text(cte_sql))]
        self.assertEqual(direct, via_cte)
        self.assertNotIn(REJECTED, [row[0] for row in direct])
        self.assertIn(HELD_RUNNING, [row[0] for row in direct])

    def test_setting_a_status_removes_the_marker(self) -> None:
        _ = self._enqueue(PipelineConfig(xml_agreement_batch_size=10))
        with self.engine.begin() as conn:
            _ = _set_xml_status_with_reasons(
                conn,
                "pdx.xml",
                "pdx.xml_status_reasons",
                agreement_uuid=STUCK,
                version=3,
                status="verified",
                reason_rows=[],
            )
        self.assertNotIn((STUCK, 3), _markers(self.engine))
        self.assertIn((DONE_RUNS, 3), _markers(self.engine))


if __name__ == "__main__":
    _ = unittest.main()
